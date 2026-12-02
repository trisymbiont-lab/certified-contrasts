"""Run the paper's *best* CPI variants on the Nie--Wager setups.

The first Nie--Wager sweep used ``cpi.factual.system.additive``, which
scores 0.462 on IHDP against the crossfit variants' 0.245 and 0.321. That
was the wrong model to carry an accuracy comparison: it put a mid-tier
member of the family against every other method's strongest form. The
single-model path was chosen because the contrast certificate extracts
from one circuit rather than an ensemble, which is a good reason for the
\\emph{recovery} numbers and no reason at all for the PEHE ones.

This runs the two crossfit variants, at the $k{=}3$ folds the paper adopts
throughout, on the identical bundles and splits, so Table~1's accuracy
column compares like with like.

Usage:  py paper/reproducibility/crossfit_on_nie_wager.py [seeds]
"""
import argparse
import sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
from pathlib import Path
import numpy as np
import pandas as pd
from causal_predicate_invention.benchmarks.cpi_models import _fit_factual_cpi
from causal_predicate_invention.benchmarks.types import DatasetBundle
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split

parser = argparse.ArgumentParser()
parser.add_argument("seeds", type=int, nargs="?", default=20)
parser.add_argument("--profile", choices=("small", "panel"), default="small")
parser.add_argument("--shard-count", type=int, default=1)
parser.add_argument("--shard-index", type=int, default=0)
args = parser.parse_args()
assert 0 <= args.shard_index < args.shard_count
SEEDS = args.seeds
OUT = Path("results/nie-wager/crossfit_panel.jsonl" if args.profile == "panel"
           else "results/nie-wager/crossfit.jsonl")
if args.shard_count > 1:
    OUT = OUT.with_stem(OUT.stem + f"_shard{args.shard_index}")
D, N_ROWS, SEED = 12, 1500, 42
NAMES = tuple(f"x{i+1}" for i in range(D))
MODELS = ("cpi.factual.t.crossfit.system.additive",
          "cpi.factual.s.crossfit.system.additive")
CFG = dict(device="cuda", clauses=8, predicates_per_clause=2, epochs=100, restarts=2,
           learning_rate=0.003, require_treatment_pathway=True,
           minimum_treatment_contrast_rms=1e-06, symbolic_folds=5,
           symbolic_max_features=D, max_symbolic_terms=4,
           crossfit_folds=3,
           minimum_marginal_term_improvement=0.005,
           symbolic_complexity_penalty=1e-05, minimum_discovery_improvement=0.05,
           minimum_acceptance_improvement=0.02, acceptance_complexity_penalty=1e-05)

# Use the exact recorded configuration, including all thresholds and feature
# limits. Screening itself clamps the feature count to the available dimension.
PANEL_CONFIG = json.loads(Path("results/ihdp-crossfit-k3-full/suite_config.json").read_text())["model_config"]


def setup(name, rng):
    if name == "A":
        x = rng.uniform(size=(N_ROWS, D))
        b = (np.sin(np.pi * x[:, 0] * x[:, 1]) + 2 * (x[:, 2] - 0.5) ** 2
             + x[:, 3] + 0.5 * x[:, 4])
        return x, np.clip(np.sin(np.pi * x[:, 0] * x[:, 1]), 0.1, 0.9), b, (x[:, 0] + x[:, 1]) / 2.0
    x = rng.normal(size=(N_ROWS, D))
    if name == "B":
        b = np.maximum(0, np.maximum(x[:, 0] + x[:, 1], x[:, 2])) + np.maximum(0, x[:, 3] + x[:, 4])
        return x, np.full(N_ROWS, 0.5), b, x[:, 0] + np.log1p(np.exp(x[:, 1]))
    if name == "C":
        b = 2 * np.log1p(np.exp(x[:, 0] + x[:, 1] + x[:, 2]))
        return x, 1.0 / (1.0 + np.exp(x[:, 1] + x[:, 2])), b, np.ones(N_ROWS)
    b = (np.maximum(0, x[:, 0] + x[:, 1] + x[:, 2]) + np.maximum(0, x[:, 3] + x[:, 4])) / 2.0
    e = 1.0 / (1.0 + np.exp(-x[:, 2]) + np.exp(-x[:, 3]))
    return x, e, b, np.maximum(0, x[:, 0] + x[:, 1] + x[:, 2]) - np.maximum(0, x[:, 3] + x[:, 4])


def bundle(name, seed):
    rng = np.random.default_rng(seed)
    x, e, b, tau = setup(name, rng)
    w = rng.binomial(1, e)
    y = b + (w - 0.5) * tau + rng.normal(size=N_ROWS)
    return DatasetBundle(
        "nie_wager", f"nw_{name}_s{seed}", pd.DataFrame(x, columns=NAMES),
        pd.Series(w.astype(int), name="treatment"), pd.Series(y, name="outcome"),
        true_tau=pd.Series(tau), mu0=pd.Series(b - 0.5 * tau), mu1=pd.Series(b + 0.5 * tau),
        metadata={"setup": name}).validate()


OUT.parent.mkdir(parents=True, exist_ok=True)
done = set()
resume_paths = list(OUT.parent.glob("crossfit_panel*.jsonl")) if args.profile == "panel" else [OUT]
for resume_path in resume_paths:
    for line in resume_path.read_text(encoding="utf-8").splitlines() if resume_path.exists() else []:
        if line.strip():
            r = json.loads(line)
            done.add((r["variant"], r["model"]))

print(f"{SEEDS} seeds x 4 setups x {len(MODELS)} crossfit variants; profile={args.profile}", flush=True)
for seed in range(SEEDS):
    if seed % args.shard_count != args.shard_index:
        continue
    for name in ("A", "B", "C", "D"):
        variant = f"nw_{name}_s{2000+seed}"
        b = bundle(name, 2000 + seed)
        sp = make_five_way_split(b.treatment.to_numpy(), SEED)
        prep = prepare_dataset(b, sp)
        ysd = float(b.outcome.to_numpy()[sp.train].std())
        true_tau = b.true_tau.to_numpy(dtype=float)[sp.test]
        for m in MODELS:
            if (variant, m) in done:
                continue
            t0 = time.time()
            try:
                config = PANEL_CONFIG[m] if args.profile == "panel" else CFG
                res = _fit_factual_cpi(m, prep, None, seed=SEED, config=config)
            except Exception as err:
                print(f"  {variant} {m} FAILED {err!r}", flush=True)
                continue
            pehe = float(np.sqrt(np.mean((res.tau - true_tau) ** 2))) / ysd
            with OUT.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(variant=variant, setup=name, seed=seed,
                                         model=m, pehe_norm=pehe,
                                         ate_error_norm=float(abs(np.mean(res.tau)-np.mean(true_tau)) / ysd),
                                         model_config=config, profile=args.profile,
                                         runtime_seconds=time.time()-t0)) + "\n")
            print(f"  {variant} {m.split('.')[2]}: pehe={pehe:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
records = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()] if OUT.exists() else []
completed = done | {(r["variant"], r["model"]) for r in records}
expected = {(f"nw_{name}_s{2000+seed}", model) for seed in range(SEEDS)
            if seed % args.shard_count == args.shard_index
            for name in ("A", "B", "C", "D") for model in MODELS}
assert expected <= completed, f"Missing {len(expected-completed)} fits; rerun to resume."
print("done", flush=True)
