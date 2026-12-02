"""Verify and summarize the completed exploratory IHDP-1000 panel.

This script is read-only with respect to the manuscript.  It verifies every
record and prediction archive, recomputes the reported errors, and writes a
machine-readable summary beside the experiment artifacts.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path("results/ihdp1000-submission-v1")
OUTPUT = ROOT / "summary.json"
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20260915

LABELS = {
    "grf.causal_forest": "Causal Forest",
    "torch.tarnet": "TARNet",
    "torch.dragonnet": "DragonNet",
    "torch.dragonnet.tarreg": "DragonNet + TARReg",
    "cpi.factual.logic": "Logic-S",
    "cpi.factual.system.additive": "Logic-S + correction",
    "cpi.factual.system.treatment_gated": "Logic-S + arm predicates",
    "cpi.factual.s.crossfit.system.additive": "Logic-S + correction (CF3)",
    "cpi.factual.t.crossfit.system.additive": "Logic-T + correction (CF3)",
    "restricted_sr.six_terms": "Treatment-structured SR",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap_median(values: np.ndarray, indices: np.ndarray) -> dict:
    samples = []
    for start in range(0, len(indices), 500):
        samples.append(np.median(values[indices[start : start + 500]], axis=1))
    samples = np.concatenate(samples)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "n": int(len(values)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "ci95": [float(lo), float(hi)],
    }


def main() -> None:
    protocol = read(ROOT / "protocol.json")
    variants = protocol["variants"]
    models = protocol["models"]
    assert len(variants) == 1000 and len(models) == 10

    records = {}
    truth_by_variant = {}
    test_by_variant = {}
    scale_by_variant = {}
    revisions = Counter()
    devices = Counter()
    derived = {}

    for variant_index, variant in enumerate(variants, 1):
        for model in models:
            path = ROOT / "records" / f"{variant}_{model}.json"
            assert path.exists(), path
            record = read(path)
            assert record["status"] == "succeeded"
            assert record["variant"] == variant and record["model"] == model
            expected_config = dict(protocol["model_config"][model])
            actual_config = dict(record["model_config"])
            if model.startswith("cpi."):
                # CPU assistance changed only the execution device.  The
                # record must declare that substitution consistently.
                expected_config["device"] = actual_config.get("device")
                if record.get("execution_device") is not None:
                    assert actual_config.get("device") == record["execution_device"]
            assert actual_config == expected_config
            prediction = Path(record["prediction_path"])
            assert prediction.exists(), prediction
            assert digest(prediction) == record["prediction_sha256"], prediction
            with np.load(prediction) as saved:
                tau = np.asarray(saved["tau"], dtype=float)
                truth = np.asarray(saved["true_tau"], dtype=float)
                test = np.asarray(saved["test_index"])
                base_tau = (
                    np.asarray(saved["tau_base_logic"], dtype=float)
                    if "tau_base_logic" in saved.files
                    else None
                )
            assert tau.shape == truth.shape and np.isfinite(tau).all()
            scale = float(record["outcome_std_train"])
            assert np.isfinite(scale) and scale > 0
            error = (tau - truth) / scale
            pehe = float(np.sqrt(np.mean(error**2)))
            ate = float(abs(np.mean(error)))
            entry = {
                "pehe_norm": pehe,
                "ate_error_norm": ate,
                "centered_rmse_norm": float(np.std(error)),
            }
            if base_tau is not None:
                base_error = (base_tau - truth) / scale
                entry.update(
                    {
                        "base_pehe_norm": float(np.sqrt(np.mean(base_error**2))),
                        "base_ate_error_norm": float(abs(np.mean(base_error))),
                        "base_centered_rmse_norm": float(np.std(base_error)),
                    }
                )
            derived[variant, model] = entry
            np.testing.assert_allclose(pehe, record["pehe_norm"], rtol=1e-10)
            np.testing.assert_allclose(ate, record["ate_error_norm"], rtol=1e-10)
            if variant in truth_by_variant:
                np.testing.assert_array_equal(truth, truth_by_variant[variant])
                np.testing.assert_array_equal(test, test_by_variant[variant])
                np.testing.assert_allclose(scale, scale_by_variant[variant], rtol=1e-12)
            else:
                truth_by_variant[variant] = truth
                test_by_variant[variant] = test
                scale_by_variant[variant] = scale
            records[variant, model] = record
            revisions[record.get("implementation_revision", "pre-speed-update")] += 1
            if model.startswith("cpi."):
                devices[record.get("execution_device", actual_config.get("device", "unknown"))] += 1
        if variant_index % 100 == 0:
            print(f"verified {variant_index}/1000 paired datasets", flush=True)

    assert len(records) == 10_000
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(variants), size=(BOOTSTRAPS, len(variants)))
    arrays = {
        metric: {
            model: np.asarray([records[variant, model][metric] for variant in variants])
            for model in models
        }
        for metric in ("pehe_norm", "ate_error_norm")
    }
    metrics = {
        metric: {model: bootstrap_median(values, indices) for model, values in by_model.items()}
        for metric, by_model in arrays.items()
    }

    comparisons = {}
    for logic in (
        "cpi.factual.s.crossfit.system.additive",
        "cpi.factual.t.crossfit.system.additive",
    ):
        for comparator in (
            "torch.dragonnet.tarreg",
            "torch.dragonnet",
            "restricted_sr.six_terms",
        ):
            for metric in arrays:
                delta = arrays[metric][logic] - arrays[metric][comparator]
                result = bootstrap_median(delta, indices)
                result.update(
                    {
                        "logic_wins": int(np.sum(delta < 0)),
                        "ties": int(np.sum(delta == 0)),
                        "direction": "negative favors Logic",
                    }
                )
                comparisons[f"{logic} minus {comparator} | {metric}"] = result

    correction_analysis = {}
    for model in (
        "cpi.factual.s.crossfit.system.additive",
        "cpi.factual.t.crossfit.system.additive",
    ):
        accepted = np.asarray(
            [bool(records[variant, model]["model_diagnostics"]["promotion_accepted"]) for variant in variants]
        )
        model_result = {
            "accepted": int(np.sum(accepted)),
            "rejected": int(np.sum(~accepted)),
            "acceptance_rate": float(np.mean(accepted)),
            "metrics": {},
        }
        for metric in ("pehe_norm", "ate_error_norm", "centered_rmse_norm"):
            deployed = np.asarray([derived[variant, model][metric] for variant in variants])
            base = np.asarray([derived[variant, model]["base_" + metric] for variant in variants])
            change = deployed - base
            model_result["metrics"][metric] = {
                "base": bootstrap_median(base, indices),
                "deployed": bootstrap_median(deployed, indices),
                "paired_change": bootstrap_median(change, indices),
                "improved": int(np.sum(change < 0)),
                "worsened": int(np.sum(change > 0)),
                "unchanged": int(np.sum(change == 0)),
            }
        correction_analysis[model] = model_result

    parameter_counts = {}
    for model in models:
        counts = [records[variant, model].get("n_parameters") for variant in variants]
        if all(value is not None for value in counts):
            parameter_counts[model] = {
                "min": int(min(counts)),
                "median": float(np.median(counts)),
                "max": int(max(counts)),
            }

    summary = {
        "experiment": protocol["experiment"],
        "status": "complete_exploratory_mixed_revision_panel",
        "submission_rerun_required": bool(protocol.get("submission_rerun_required")),
        "n_variants": len(variants),
        "n_models": len(models),
        "n_verified_records": len(records),
        "prediction_hashes_verified": len(records),
        "metric_values_recomputed": 2 * len(records),
        "failures": len(list((ROOT / "failures").glob("*.json"))),
        "bootstrap": {
            "replicates": BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
            "unit": "IHDP simulation identifier",
        },
        "implementation_revisions": dict(revisions),
        "logic_execution_devices": dict(devices),
        "source_sha256": {
            "protocol": digest(ROOT / "protocol.json"),
            "summarizer": digest(Path(__file__)),
        },
        "parameter_counts": parameter_counts,
        "metrics": metrics,
        "paired_comparisons": comparisons,
        "correction_analysis": correction_analysis,
    }
    OUTPUT.write_text(json.dumps(summary, indent=2) + "\n")

    print("\nFINAL IHDP-1000 RANKINGS")
    for metric in ("pehe_norm", "ate_error_norm"):
        print(f"\n{metric}")
        ranking = sorted((entry["median"], model, entry) for model, entry in metrics[metric].items())
        for rank, (median, model, entry) in enumerate(ranking, 1):
            lo, hi = entry["ci95"]
            print(f"{rank:2d}. {LABELS[model]:34s} {median:.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"\nwrote {OUTPUT}")


if __name__ == "__main__":
    main()
