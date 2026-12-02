"""Matched, resumable CRF + CT reconstruction baseline. Run from repo root."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

sys.path[:0] = ["src", "paper/reproducibility"]
import numpy as np
import pandas as pd
from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_ihdp, load_acic_2018
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split
from model_catalog import SCF

ROOT = Path("results/crf-ct-reconstruction-v2")
MODEL = "crf.ct.reconstruction.v2"
SELECTOR = Path("benchmark_assets/selectors/acic_2018_represented_under_10000_135.txt")
R_SOURCE = Path("paper/reproducibility/causal_rule_forest.R")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def cases():
    acic = [v.strip() for v in SELECTOR.read_text().splitlines() if v.strip() and not v.startswith("#")]
    assert len(acic) == len(set(acic)) == 135
    return ([('ihdp', f'ihdp_sim_{i:03d}') for i in range(1, 1001)]
            + [('acic_2018', v) for v in acic]
            + [('nie_wager', f'nw_{s}_s{i}') for s in 'ABCD' for i in range(2000, 2020)])


def initialize():
    for folder in ("records", "predictions", "models", "failures", "jobs", "logs"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), R_SOURCE, SELECTOR,
               Path("paper/reproducibility/CAUSAL_RULE_FOREST.md"),
               Path("paper/reproducibility/crossfit_on_nie_wager.py")]
    sources += [Path(f"src/causal_predicate_invention/benchmarks/{v}.py")
                for v in ("datasets", "preprocessing", "splits", "types")]
    protocol = {
        "schema": "crf-ct-reconstruction-v2", "model": MODEL,
        "label": "CRF + CT (reimplementation)", "cases": cases(),
        "fitting_seed": 42, "backend": "htetree 0.1.23; R 4.6.1",
        "method_source": "https://arxiv.org/abs/2408.15055",
        "author_implementation": False,
        "forest_layers": 1, "n_trees": 200, "covariates_per_tree": 1,
        "forest_minsize_per_arm": 1, "sample_fraction_per_tree": 0.1,
        "resampling": "without replacement; redraw if either arm has fewer than four rows",
        "honest_partition": "stratified half for growth, remainder for estimation",
        "bucket_splitting": True, "bucket_num": 5, "bucket_max": 100,
        "final_tree_minsize_per_arm": 2, "final_tree_pruning": "minimum 10-fold CT CV error",
        "tree_controls": {"cp": 0, "minsplit": 20, "minbucket": 7, "maxdepth": 30,
                          "maxsurrogate": 5, "usesurrogate": 2},
        "learned_features": "categorical leaf IDs; no ordinal encoding",
        "unknown_categories": "missing-value surrogate/majority routing in rpart",
        "constant_representation": "a constant numeric feature retains rows in an unsplittable root; honest estimation-half arm difference",
        "data_roles": "same fixed five-way split; pool all four development parts (90%); untouched test (10%)",
        "preprocessing_fit": "original 50% training partition, same as archived baselines",
        "normalization": "archived outcome SD: sample SD for IHDP/ACIC; population SD for Nie-Wager",
        "nuisance_models": False, "test_truth_used_in_training": False,
        "selection": "all fixed cases; no test-based tuning or exclusions",
        "source_sha256": {p.as_posix(): digest(p) for p in sources},
    }
    protocol = json.loads(json.dumps(protocol))
    target = ROOT / "protocol.json"
    if target.exists():
        assert read(target) == protocol, "Frozen protocol changed: use a new experiment version"
    else:
        write(target, protocol)
    return protocol


def reference_records(selected):
    refs = {}
    if any(d == "acic_2018" for d, _ in selected):
        from paper_results import load_panel
        panel, _, _ = load_panel()
        refs.update({("acic_2018", v): r for (v, seed), r in panel["acic_2018", SCF].items() if seed == 42})
    if any(d == "nie_wager" for d, _ in selected):
        source = Path("results/submission-baselines-nw-dev90-v1/runs.jsonl")
        for line in source.read_text().splitlines():
            r = json.loads(line)
            if r["model"] == "grf.causal_forest":
                refs["nie_wager", r["variant"]] = r
    for d, v in selected:
        if d == "ihdp":
            refs[d, v] = read(Path("results/ihdp1000-submission-v1/records") / f"{v}_{SCF}.json")
    return refs


def fit_case(case, archive, rscript):
    dataset, variant = case
    key = f"{dataset}__{variant}"
    record_path = ROOT / "records" / f"{key}.json"
    if record_path.exists():
        record = read(record_path)
        assert digest(record["prediction_path"]) == record["prediction_sha256"]
        assert digest(record["model_path"]) == record["model_sha256"]
        return f"CACHED {key}"
    started = time.perf_counter()
    job = ROOT / "jobs" / key
    job.mkdir(exist_ok=True)
    try:
        catalog = DatasetCatalog(Path("../nrn_testing/data").resolve())
        if dataset == "ihdp":
            bundle = load_ihdp(catalog, variant)
        elif dataset == "acic_2018":
            bundle = load_acic_2018(catalog, variant)
        else:
            from submission_nw import generator
            make = generator("paper/reproducibility/crossfit_on_nie_wager.py")
            bundle = make(variant.split("_")[1], int(variant.split("_s")[-1]))
            if isinstance(bundle, tuple):
                bundle = bundle[0]
        split = make_five_way_split(bundle.treatment.to_numpy(int), 42)
        prepared = prepare_dataset(bundle, split)
        development = np.concatenate([split.train, split.validation, split.discovery, split.acceptance])
        assert not np.intersect1d(development, split.test).size
        assert len(np.unique(np.r_[development, split.test])) == len(bundle.outcome)
        truth = bundle.true_tau.to_numpy(float)[split.test]
        with np.load(archive["prediction_path"]) as existing:
            np.testing.assert_array_equal(existing["test_index"], split.test)
            np.testing.assert_array_equal(existing["true_tau"], truth)
        scale = float(archive["outcome_std_train"])
        np.testing.assert_allclose(scale, bundle.outcome.to_numpy(float)[split.train].std(
            ddof=0 if dataset == "nie_wager" else 1), rtol=1e-12)
        names = [f"x{i+1}" for i in range(prepared.x_standard.shape[1])]
        frame = pd.DataFrame(prepared.x_standard[development], columns=names)
        frame["treatment"] = bundle.treatment.to_numpy(int)[development]
        frame["outcome"] = bundle.outcome.to_numpy(float)[development]
        frame.to_csv(job / "development.csv", index=False)
        pd.DataFrame(prepared.x_standard[split.test], columns=names).to_csv(job / "test_x.csv", index=False)
        write(job / "config.json", {"seed": 42, "n_trees": 200})
        env = dict(os.environ, LC_ALL="C")
        if "CRF_R_LIBRARY" not in env:
            env["CRF_R_LIBRARY"] = str(Path("tmp/crf_runtime/library").resolve())
        with (ROOT / "logs" / f"{key}.log").open("w") as log:
            subprocess.run([str(rscript), "--vanilla", str(R_SOURCE), str(job)],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        tau = pd.read_csv(job / "predictions.csv")["tau"].to_numpy(float)
        assert tau.shape == truth.shape and np.isfinite(tau).all()
        error = (tau - truth) / scale
        prediction_path = ROOT / "predictions" / f"{key}.npz"
        with prediction_path.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, tau=tau, true_tau=truth, test_index=split.test)
        prediction_path.with_suffix(".tmp").replace(prediction_path)
        model_path = ROOT / "models" / f"{key}.rds"
        (job / "model.rds").replace(model_path)
        audit = read(job / "audit.json")
        assert audit["htetree_version"] == "0.1.23"
        assert audit["all_honest_partitions_disjoint"]
        record = {
            "dataset": dataset, "variant": variant, "seed": 42, "model": MODEL,
            "n": len(bundle.outcome), "n_development": len(development), "n_test": len(split.test),
            "n_features": len(names), "feature_names": list(prepared.feature_names),
            "outcome_std_train": scale, "pehe_norm": float(np.sqrt(np.mean(error ** 2))),
            "ate_error_norm": float(abs(error.mean())), "predicted_ate": float(tau.mean()),
            "true_ate": float(truth.mean()), "runtime_seconds": time.perf_counter() - started,
            "test_index_sha256": hashlib.sha256(np.asarray(split.test, np.int64).tobytes()).hexdigest(),
            "development_index_sha256": hashlib.sha256(development.astype(np.int64).tobytes()).hexdigest(),
            "development_csv_sha256": digest(job / "development.csv"),
            "test_x_csv_sha256": digest(job / "test_x.csv"),
            "reference_prediction_path": archive["prediction_path"],
            "reference_prediction_sha256": digest(archive["prediction_path"]),
            "prediction_path": prediction_path.as_posix(), "prediction_sha256": digest(prediction_path),
            "model_path": model_path.as_posix(), "model_sha256": digest(model_path),
            "completed_utc": datetime.now(timezone.utc).isoformat(), "audit": audit,
        }
        write(record_path, record)
        return f"DONE {key} PEHE={record['pehe_norm']:.3f} seconds={record['runtime_seconds']:.1f}"
    except Exception:
        write(ROOT / "failures" / f"{key}.json", {"dataset": dataset, "variant": variant,
                                               "error": traceback.format_exc()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "run", "status"))
    parser.add_argument("--dataset", choices=("all", "ihdp", "acic_2018", "nie_wager"), default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rscript", default=os.getenv("RSCRIPT", "tmp/crf_runtime/R/bin/Rscript.exe"))
    args = parser.parse_args()
    if args.action == "status":
        for d in ("ihdp", "acic_2018", "nie_wager"):
            paths = list((ROOT / "records").glob(f"{d}__*.json"))
            failures = [p for p in (ROOT / "failures").glob(f"{d}__*.json") if not (ROOT / "records" / p.name).exists()]
            print(d, "complete", len(paths), "failed", len(failures), flush=True)
        return
    initialize()
    if args.action == "init":
        print("Frozen 1215-case CRF reconstruction protocol", flush=True)
        return
    selected = [v for v in cases() if args.dataset == "all" or v[0] == args.dataset]
    if args.limit:
        selected = selected[:args.limit]
    refs = reference_records(selected)
    executable = shutil.which(args.rscript) or str(Path(args.rscript).resolve())
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(fit_case, case, refs[case], executable): case for case in selected}
        for future in as_completed(futures):
            try:
                print(future.result(), flush=True)
            except Exception as exc:
                failed += 1
                print("FAILED", futures[future], repr(exc), flush=True)
    if failed:
        raise SystemExit(f"{failed} cases failed; inspect failure records and R logs")


if __name__ == "__main__":
    main()
