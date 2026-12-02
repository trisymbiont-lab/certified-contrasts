"""Matched full-cohort OOF restricted-SR and S-random-forest baselines."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "src")
sys.path.insert(0, "paper/reproducibility")

from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.types import FiveWaySplit
from restricted_sr_trial import restricted
from sandercock_logic_s_sweep import digest, load_prepared, write
from sandercock_oof_logic_s import CORRECTION_CONFIG, FOLDS, SEED, stage_metrics


OUTPUT = Path("results/sandercock-oof-baselines-v1")
PAPER_OUTPUT = Path("paper/sandercock_oof_baselines.json")


def hc3(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inverse = np.linalg.pinv(x.T @ x)
    beta = inverse @ x.T @ y
    residual = y - x @ beta
    leverage = np.sum((x @ inverse) * x, axis=1)
    adjusted = residual / np.maximum(1.0 - leverage, 1e-8)
    covariance = inverse @ (x.T @ ((adjusted * adjusted)[:, None] * x)) @ inverse
    return beta, np.sqrt(np.maximum(np.diag(covariance), 0.0))


def fold_rank_check(outcome, treatment, benefit, fold) -> dict:
    score = np.zeros_like(benefit, dtype=float)
    tertile = np.zeros(len(benefit), dtype=int)
    for value in range(FOLDS):
        indices = np.flatnonzero(fold == value)
        order = np.lexsort((indices, benefit[indices]))
        ordinal = np.empty(len(indices), dtype=int)
        ordinal[order] = np.arange(len(indices))
        percentile = (ordinal + 0.5) / len(indices)
        score[indices] = (percentile - 0.5) / np.sqrt(1.0 / 12.0)
        tertile[indices] = np.minimum((3.0 * percentile).astype(int), 2)
    fixed = np.column_stack([(fold == value).astype(float) for value in range(1, FOLDS)])
    x = np.column_stack((
        np.ones(len(outcome)), treatment, fixed, fixed * treatment[:, None],
        score, treatment * score,
    ))
    beta, standard_error = hc3(x, outcome)
    estimate, se = float(beta[-1]), float(standard_error[-1])
    strata = []
    for value in range(3):
        selected = tertile == value
        control = selected & (treatment == 0)
        treated = selected & (treatment == 1)
        strata.append({
            "tertile": value + 1,
            "n": int(selected.sum()),
            "control_n": int(control.sum()),
            "treated_n": int(treated.sum()),
            "observed_arr": float(outcome[control].mean() - outcome[treated].mean()),
        })
    return {
        "estimand": "within-outer-fold benefit-rank interaction per one SD rank",
        "estimate_on_adverse_outcome": estimate,
        "robust_hc3_standard_error": se,
        "ci95": [estimate - 1.96 * se, estimate + 1.96 * se],
        "p_value": float(2.0 * norm.sf(abs(estimate / se))),
        "tertiles": strata,
    }


def fit_sr(bundle, outer_train, outer_test, fold: int) -> dict:
    root = OUTPUT / "sr"
    prediction_path = root / f"fold_{fold}.npz"
    record_path = root / f"fold_{fold}.json"
    if prediction_path.exists() and record_path.exists():
        print(f"CACHE SR fold={fold}", flush=True)
        return json.loads(record_path.read_text(encoding="utf-8"))
    empty = np.asarray([], dtype=int)
    split = FiveWaySplit(
        train=outer_train,
        validation=empty,
        discovery=empty,
        acceptance=empty,
        test=outer_test,
    ).validate(len(bundle.outcome))
    prepared = prepare_dataset(bundle, split)
    config = {
        **CORRECTION_CONFIG,
        "minimum_acceptance_improvement": 0.0,
        "acceptance_complexity_penalty": 0.0,
    }
    started = time.perf_counter()
    po, info, _ = restricted(prepared, config, SEED + fold, pooled=True)
    mu0, mu1 = np.asarray(po[0], float), np.asarray(po[1], float)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prediction_path, index=outer_test, mu0=mu0, mu1=mu1)
    record = {
        "fold": fold,
        "train_n": len(outer_train),
        "test_n": len(outer_test),
        "accepted": bool(info["accepted"]),
        "selected_terms": [value["name"] for value in info["selected_terms"]],
        "cv_relative_gain": float(info["cv_relative_gain"]),
        "runtime_seconds": float(time.perf_counter() - started),
        "prediction_path": str(prediction_path),
        "prediction_sha256": digest(prediction_path),
    }
    write(record_path, record)
    print(f"DONE SR fold={fold} accepted={record['accepted']}", flush=True)
    return record


def fit_rf(bundle, x, outer_train, outer_test, fold: int) -> dict:
    root = OUTPUT / "rf"
    prediction_path = root / f"fold_{fold}.npz"
    record_path = root / f"fold_{fold}.json"
    if prediction_path.exists() and record_path.exists():
        print(f"CACHE RF fold={fold}", flush=True)
        return json.loads(record_path.read_text(encoding="utf-8"))
    treatment = bundle.treatment.to_numpy(dtype=float)
    outcome = bundle.outcome.to_numpy(dtype=float)
    design = np.column_stack((x, treatment, x * treatment[:, None]))
    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=10,
        max_features=0.8,
        random_state=SEED + fold,
        n_jobs=-1,
    )
    started = time.perf_counter()
    model.fit(design[outer_train], outcome[outer_train])

    def arm(value: int) -> np.ndarray:
        assignment = np.full(len(outer_test), float(value))
        values = x[outer_test]
        return model.predict(np.column_stack((values, assignment, values * assignment[:, None])))

    mu0, mu1 = arm(0), arm(1)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prediction_path, index=outer_test, mu0=mu0, mu1=mu1)
    record = {
        "fold": fold,
        "train_n": len(outer_train),
        "test_n": len(outer_test),
        "runtime_seconds": float(time.perf_counter() - started),
        "prediction_path": str(prediction_path),
        "prediction_sha256": digest(prediction_path),
    }
    write(record_path, record)
    print(f"DONE RF fold={fold}", flush=True)
    return record


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    bundle, _, prepared, _ = load_prepared()
    treatment = bundle.treatment.to_numpy(dtype=int)
    outcome = bundle.outcome.to_numpy(dtype=float)
    rows = np.arange(len(outcome))
    outer = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    fold_id = np.full(len(rows), -1, dtype=int)
    predictions = {
        "treatment_structured_sr": [np.full(len(rows), np.nan), np.full(len(rows), np.nan)],
        "s_random_forest": [np.full(len(rows), np.nan), np.full(len(rows), np.nan)],
    }
    records = {"treatment_structured_sr": [], "s_random_forest": []}
    for fold, (outer_train, outer_test) in enumerate(outer.split(rows, treatment)):
        fold_id[outer_test] = fold
        for name, record in (
            ("treatment_structured_sr", fit_sr(bundle, outer_train, outer_test, fold)),
            ("s_random_forest", fit_rf(bundle, prepared.x_logic, outer_train, outer_test, fold)),
        ):
            records[name].append(record)
            with np.load(record["prediction_path"]) as saved:
                np.testing.assert_array_equal(saved["index"], outer_test)
                predictions[name][0][outer_test] = saved["mu0"]
                predictions[name][1][outer_test] = saved["mu1"]
    randomized_arr = float(outcome[treatment == 0].mean() - outcome[treatment == 1].mean())
    metrics = {}
    for name, (mu0, mu1) in predictions.items():
        assert np.isfinite(mu0).all() and np.isfinite(mu1).all()
        metrics[name] = {
            **stage_metrics(outcome, treatment, mu0, mu1, randomized_arr),
            "fold_adjusted_rank_check": fold_rank_check(
                outcome, treatment, mu0 - mu1, fold_id
            ),
        }
    prediction_path = OUTPUT / "oof_predictions.npz"
    np.savez_compressed(
        prediction_path,
        fold=fold_id,
        outcome=outcome,
        treatment=treatment,
        **{f"{name}_mu0": value[0] for name, value in predictions.items()},
        **{f"{name}_mu1": value[1] for name, value in predictions.items()},
    )
    summary = {
        "schema": "sandercock-oof-baselines-v1",
        "cohort": bundle.metadata.get("cohort"),
        "n": len(rows),
        "outer_folds": FOLDS,
        "randomized_full_cohort_arr": randomized_arr,
        "models": {
            "treatment_structured_sr": "six-term pooled-development restricted SR",
            "s_random_forest": "S-learner RF with [x,t,t*x] design",
        },
        "records": records,
        "metrics": metrics,
        "prediction_path": str(prediction_path),
        "prediction_sha256": digest(prediction_path),
    }
    write(OUTPUT / "summary.json", summary)
    write(PAPER_OUTPUT, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
