"""Run the neural CATE estimators on setups nobody tuned them for.

The paper's benchmark ranks TARNet and DragonNet near the top of IHDP and
a penalized linear learner well below them. On the four published setups
of Nie and Wager, which neither we nor the neural literature designed, a
sparse linear CATE in R-learner form takes the lowest PEHE on three of
four. Those two facts only bear on each other if the neural estimators are
run on the same ground, and so far they have not been.

This runs TARNet, DragonNet and DragonNet+targeted regularization through
the same dispatcher the main panel uses, on the same bundles, splits and
normalization as every other Nie--Wager result, so the numbers drop into
the same table.

Usage:  py paper/reproducibility/neural_on_nie_wager.py [seeds]
"""
import sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
from pathlib import Path
import numpy as np
import pandas as pd
from causal_predicate_invention.benchmarks.baselines import fit_baseline
from causal_predicate_invention.benchmarks.types import DatasetBundle
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
OUT = Path("results/nie-wager/neural.jsonl")
D, N_ROWS, SEED = 12, 1500, 42
NAMES = tuple(f"x{i+1}" for i in range(D))
MODELS = ("torch.tarnet", "torch.dragonnet", "torch.dragonnet.tarreg")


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
if OUT.exists():
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            done.add((r["variant"], r["model"]))

print(f"{SEEDS} seeds x 4 setups x {len(MODELS)} neural models", flush=True)
for seed in range(SEEDS):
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
                res = fit_baseline(m, prep, None, seed=SEED, torch_device="cuda")
            except Exception as err:
                print(f"  {variant} {m} FAILED {err!r}", flush=True)
                continue
            pehe = float(np.sqrt(np.mean((res.tau - true_tau) ** 2))) / ysd
            with OUT.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(variant=variant, setup=name, seed=seed,
                                         model=m, pehe_norm=pehe)) + "\n")
            print(f"  {variant} {m}: pehe={pehe:.3f} ({time.time()-t0:.0f}s)", flush=True)
print("done", flush=True)
