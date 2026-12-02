from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import copy
import subprocess
import sys
import time
import traceback
import tracemalloc
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .aggregate import rebuild_metrics
from .baselines import BASELINE_PANEL, fit_baseline
from .compute import ComputeTracker
from .cpi_models import CPI_PANEL, fit_cpi
from .datasets import DatasetCatalog, list_variants, load_dataset
from .metrics import evaluate
from .nuisance import fit_nuisances
from .preprocessing import prepare_dataset
from .splits import make_five_way_split, make_five_way_split_with_fixed_test
from .types import DatasetBundle, FiveWaySplit, ModelResult, NuisancePredictions, PreparedSplit


RESULT_SCHEMA_VERSION = "cpi-benchmark-result-v3"
PARTITIONS = ("train", "validation", "discovery", "acceptance", "test")


@dataclass(frozen=True)
class SharedInputs:
    bundle: DatasetBundle
    split: FiveWaySplit
    prepared: PreparedSplit
    nuisance: NuisancePredictions
    split_hash: str
    split_policy: str
    nuisance_id: str
    nuisance_hash: str
    nuisance_artifact_path: Path
    nuisance_prediction_path: Path
    nuisance_fit_seconds: float
    cache_status: str


def _json_default(value):
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _stable_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=_json_default).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def _near_minimum_candidates(
    rows: list[dict[str, Any]], relative_tolerance: float
) -> tuple[float, list[dict[str, Any]]]:
    """Return candidates within a sign-safe relative band of the minimum score."""
    if relative_tolerance < 0:
        raise ValueError("probe_tune.selection_relative_tolerance must be nonnegative")
    if not rows:
        raise ValueError("cannot select a probe winner without successful candidates")
    best_score = min(float(row["score"]) for row in rows)
    upper_bound = best_score + relative_tolerance * abs(best_score)
    return best_score, [row for row in rows if float(row["score"]) <= upper_bound]


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _code_fingerprint() -> str:
    root = Path(__file__).resolve().parents[3]
    paths = sorted((root / "src" / "causal_predicate_invention").rglob("*.py"))
    paths.append(root / "pyproject.toml")
    digest = hashlib.sha256()
    for path in paths:
        if path.exists():
            digest.update(str(path.relative_to(root)).replace("\\", "/").encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _git_dirty() -> bool | None:
    try:
        return bool(
            subprocess.run(
                ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return None


def _environment() -> dict[str, Any]:
    packages = {}
    for name in (
        "econml", "numpy", "pandas", "psutil", "scipy", "scikit-learn", "torch", "xgboost"
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "packages": packages,
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _read_variants(dataset: dict[str, Any], catalog: DatasetCatalog, config_dir: Path) -> list[str]:
    if "variant_file" in dataset:
        path = (config_dir / dataset["variant_file"]).resolve()
        return [
            line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    variants = dataset.get("variants", ["all"])
    return list_variants(catalog, dataset["name"]) if variants == ["all"] else list(variants)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default), encoding="utf-8"
    )
    temporary.replace(path)


def _compute_fields(compute: dict[str, Any]) -> dict[str, Any]:
    """Keep query-friendly top-level fields in addition to the full telemetry block."""

    return {
        "compute": compute,
        "cpu_user_seconds": compute["cpu_user_seconds"],
        "cpu_system_seconds": compute["cpu_system_seconds"],
        "cpu_total_seconds": compute["cpu_total_seconds"],
        "cpu_equivalent_cores": compute["cpu_equivalent_cores"],
        "peak_rss_mb": compute["peak_rss_mb"],
        "gpu_peak_allocated_mb": compute["gpu_peak_allocated_mb"],
        "gpu_peak_reserved_mb": compute["gpu_peak_reserved_mb"],
    }


def _outcome_scale_policy(model_name: str) -> str:
    if model_name.startswith("torch."):
        return (
            "train-only StandardScaler on observed outcome; inverse-transform both "
            "potential-outcome heads before differencing"
        )
    if model_name.startswith("cpi.factual."):
        return (
            "train-only min/max affine factual-outcome scaling; inverse-transform "
            "potential outcomes before differencing"
        )
    if model_name.startswith("cpi."):
        return (
            "train-only winsorized affine Robinson-target scaling; "
            "inverse-transform effect predictions to outcome units"
        )
    if model_name == "grf.causal_forest":
        return "raw outcome residuals in original units with shared nuisance residualization"
    if model_name in {"zero", "constant"}:
        return "no learned outcome scaling"
    return "native estimator fit in original outcome units"


def _nuisance_arrays(nuisance: NuisancePredictions) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for family in ("outcome", "propensity", "mu0", "mu1"):
        values = getattr(nuisance, family)
        for partition in PARTITIONS:
            arrays[f"{family}__{partition}"] = np.asarray(values[partition], dtype=np.float64)
    return arrays


def _nuisance_hash(nuisance: NuisancePredictions) -> str:
    digest = hashlib.sha256()
    for name, values in sorted(_nuisance_arrays(nuisance).items()):
        contiguous = np.ascontiguousarray(values)
        digest.update(name.encode("utf-8"))
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _save_nuisance_predictions(path: Path, nuisance: NuisancePredictions) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **_nuisance_arrays(nuisance))
    temporary.replace(path)


def _load_nuisance_predictions(
    path: Path,
    diagnostics: dict[str, Any],
) -> NuisancePredictions:
    with np.load(path, allow_pickle=False) as stored:
        families = {
            family: {
                partition: np.asarray(stored[f"{family}__{partition}"], dtype=float)
                for partition in PARTITIONS
            }
            for family in ("outcome", "propensity", "mu0", "mu1")
        }
    return NuisancePredictions(**families, diagnostics=diagnostics)


def _build_shared_inputs(
    *,
    catalog: DatasetCatalog,
    dataset_config: dict[str, Any],
    variant: str,
    seed: int,
    suite_config: dict[str, Any],
    output_dir: Path,
    force: bool,
) -> SharedInputs:
    """Create one split/preprocessing/nuisance object shared by every model."""

    identity = {
        "schema": "cpi-shared-nuisance-v1",
        "dataset": dataset_config["name"],
        "variant": variant,
        "seed": seed,
        "dataset_config": dataset_config,
        "split_fractions": suite_config.get("split_fractions"),
        "nuisance": suite_config.get("nuisance", {}),
        "code_fingerprint": _code_fingerprint(),
    }
    nuisance_id = _stable_id(identity)
    artifact_path = output_dir / "nuisance" / f"{nuisance_id}.json"
    prediction_path = output_dir / "nuisance" / f"{nuisance_id}.npz"
    label = f"shared/{dataset_config['name']}/{variant}/seed-{seed}"
    tracker = ComputeTracker(
        label,
        interval_seconds=suite_config.get("progress_interval_seconds", 30),
    )
    started = time.perf_counter()
    try:
        loader_options = dict(dataset_config.get("loader_options", {}))
        if dataset_config["name"] in {"criteo", "twins"}:
            loader_options.setdefault("seed", seed)
        bundle = load_dataset(catalog, dataset_config["name"], variant, **loader_options)
        if "prespecified_test_start" in bundle.metadata:
            test_start = int(bundle.metadata["prespecified_test_start"])
            test_size = int(bundle.metadata["prespecified_test_size"])
            fixed_test = np.arange(test_start, test_start + test_size)
            split = make_five_way_split_with_fixed_test(
                bundle.treatment.to_numpy(),
                fixed_test,
                seed,
                suite_config.get("split_fractions"),
            )
            split_policy = "treatment_stratified_development_fixed_archived_test"
        else:
            split = make_five_way_split(
                bundle.treatment.to_numpy(), seed, suite_config.get("split_fractions")
            )
            split_policy = "treatment_stratified_five_way_no_outcome"
        split_hash = _stable_id(
            {name: rows.tolist() for name, rows in split.as_dict().items()}
        )
        prepared = prepare_dataset(bundle, split)

        if artifact_path.exists() and prediction_path.exists() and not force:
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            if artifact.get("status") == "succeeded" and artifact.get("nuisance_id") == nuisance_id:
                nuisance = _load_nuisance_predictions(
                    prediction_path, artifact["nuisance_diagnostics"]
                )
                actual_hash = _nuisance_hash(nuisance)
                if actual_hash != artifact["nuisance_prediction_hash"]:
                    raise ValueError(f"shared nuisance artifact hash mismatch: {prediction_path}")
                tracker.stop()
                print(
                    f"[shared] dataset={dataset_config['name']} variant={variant} seed={seed} "
                    f"split={split_hash} nuisance={nuisance_id} cache=hit",
                    flush=True,
                )
                return SharedInputs(
                    bundle=bundle,
                    split=split,
                    prepared=prepared,
                    nuisance=nuisance,
                    split_hash=split_hash,
                    split_policy=split_policy,
                    nuisance_id=nuisance_id,
                    nuisance_hash=actual_hash,
                    nuisance_artifact_path=artifact_path,
                    nuisance_prediction_path=prediction_path,
                    nuisance_fit_seconds=float(artifact["nuisance_fit_seconds"]),
                    cache_status="hit",
                )

        nuisance_started = time.perf_counter()
        nuisance = fit_nuisances(
            prepared, seed=seed, **suite_config.get("nuisance", {})
        )
        nuisance_fit_seconds = time.perf_counter() - nuisance_started
        prediction_hash = _nuisance_hash(nuisance)
        _save_nuisance_predictions(prediction_path, nuisance)
        compute = tracker.stop()
        artifact = {
            **identity,
            "nuisance_id": nuisance_id,
            "status": "succeeded",
            "split_hash": split_hash,
            "split_policy": split_policy,
            "nuisance_prediction_hash": prediction_hash,
            "nuisance_prediction_path": str(prediction_path),
            "nuisance_diagnostics": nuisance.diagnostics,
            "nuisance_fit_seconds": nuisance_fit_seconds,
            "shared_preparation_runtime_seconds": time.perf_counter() - started,
            **_compute_fields(compute),
            "dataset_metadata": bundle.metadata,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json_atomic(artifact_path, artifact)
        print(
            f"[shared] dataset={dataset_config['name']} variant={variant} seed={seed} "
            f"split={split_hash} nuisance={nuisance_id} cache=miss fit={nuisance_fit_seconds:.2f}s",
            flush=True,
        )
        return SharedInputs(
            bundle=bundle,
            split=split,
            prepared=prepared,
            nuisance=nuisance,
            split_hash=split_hash,
            split_policy=split_policy,
            nuisance_id=nuisance_id,
            nuisance_hash=prediction_hash,
            nuisance_artifact_path=artifact_path,
            nuisance_prediction_path=prediction_path,
            nuisance_fit_seconds=nuisance_fit_seconds,
            cache_status="miss",
        )
    except BaseException as error:
        compute = tracker.stop()
        failure = {
            **identity,
            "nuisance_id": nuisance_id,
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
            **_compute_fields(compute),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json_atomic(artifact_path, failure)
        raise
    finally:
        tracker.stop()


def _acceptance_curve(
    *,
    result: ModelResult,
    bundle: DatasetBundle,
    split: FiveWaySplit,
    nuisance: NuisancePredictions,
    suite_config: dict[str, Any],
) -> list[dict[str, Any]]:
    specification = suite_config.get("acceptance_threshold_sweep", {})
    if not specification.get("enabled", False) or not result.alternative_tau:
        return []
    if "base_logic" not in result.alternative_tau or len(result.alternative_tau) != 2:
        raise ValueError("CPI-system acceptance sweep requires base and one candidate prediction")
    candidate_key = next(
        key for key in result.alternative_tau if key != "base_logic"
    )
    thresholds = specification.get(
        "thresholds", ["always", *[value / 100 for value in range(0, 11)]]
    )
    diagnostics = result.diagnostics
    primary_threshold = float(diagnostics["minimum_acceptance_improvement"])
    rows = []
    seen: set[str] = set()
    for order, raw_threshold in enumerate(thresholds):
        if isinstance(raw_threshold, str):
            if raw_threshold.lower() != "always":
                raise ValueError("acceptance sweep string threshold must be 'always'")
            label = "always"
            threshold = None
            promoted = True
            policy = "unconditional_promotion"
        else:
            threshold = float(raw_threshold)
            if not 0.0 <= threshold <= 1.0:
                raise ValueError("acceptance sweep thresholds must lie in [0, 1]")
            label = f"{100 * threshold:g}%"
            promoted = bool(
                diagnostics["learnability_gate"]
                and diagnostics["acceptance_complexity_gate_passed"]
                and diagnostics.get("predicate_use_gate_passed", True)
                and diagnostics.get("treatment_contrast_gate_passed", True)
                and diagnostics["acceptance_relative_improvement"] >= threshold
            )
            policy = (
                "discovery_complexity_and_predicate_use_gates_plus_"
                "relative_acceptance_threshold"
            )
        if label in seen:
            raise ValueError(f"duplicate acceptance sweep threshold {label!r}")
        seen.add(label)
        tau = result.alternative_tau[candidate_key if promoted else "base_logic"]
        metrics = evaluate(ModelResult(tau=tau), bundle, split.test, nuisance)
        rows.append(
            {
                "threshold_order": order,
                "threshold_label": label,
                "acceptance_threshold": threshold,
                "policy": policy,
                "promoted": promoted,
                "prediction_source": candidate_key if promoted else "base_logic",
                "is_primary_threshold": bool(
                    threshold is not None and np.isclose(threshold, primary_threshold)
                ),
                **metrics,
            }
        )
    return rows


def _probe_and_freeze(
    *,
    config: dict[str, Any],
    catalog: DatasetCatalog,
    config_dir: Path,
    output: Path,
    force: bool,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Select one CPI configuration per dataset and persist the frozen choice."""

    specification = config.get("probe_tune", {})
    pre_frozen = config.get("frozen_model_config_by_dataset", {})
    if pre_frozen and specification.get("enabled", False):
        raise ValueError(
            "frozen_model_config_by_dataset and enabled probe_tune are mutually exclusive"
        )
    if pre_frozen:
        dataset_names = {dataset["name"] for dataset in config["datasets"]}
        unknown = set(pre_frozen) - dataset_names
        if unknown:
            raise ValueError(f"frozen model configuration names unknown datasets: {sorted(unknown)}")
        frozen = copy.deepcopy(pre_frozen)
        for dataset_name, model_configs in frozen.items():
            if not isinstance(model_configs, dict):
                raise ValueError(
                    f"frozen model configuration for {dataset_name} must be an object"
                )
            unknown_models = set(model_configs) - set(CPI_PANEL)
            if unknown_models:
                raise ValueError(
                    f"frozen model configuration for {dataset_name} contains non-CPI "
                    f"models: {sorted(unknown_models)}"
                )
        print(
            "[probe] using preregistered frozen CPI configurations for "
            + ", ".join(sorted(frozen)),
            flush=True,
        )
        return frozen
    if not specification.get("enabled", False):
        return {}
    probe_model = specification.get("model", "cpi.logic")
    if probe_model not in CPI_PANEL:
        raise ValueError("probe_tune.model must be a registered CPI model")
    apply_to = list(specification.get("apply_to", CPI_PANEL))
    if any(model not in CPI_PANEL for model in apply_to):
        raise ValueError("probe_tune.apply_to may contain only CPI models")
    candidates = list(specification.get("candidates", []))
    if not candidates:
        raise ValueError("probe_tune requires at least one candidate configuration")
    probe_seed = int(specification.get("seed", 7))
    if probe_seed in {int(seed) for seed in config["seeds"]}:
        raise ValueError("probe_tune.seed must be distinct from all benchmark replication seeds")

    frozen: dict[str, dict[str, dict[str, Any]]] = {}
    for dataset in config["datasets"]:
        name = dataset["name"]
        variants = _read_variants(dataset, catalog, config_dir)
        probe_variant = dataset.get("probe_variant", variants[0])
        if probe_variant not in list_variants(catalog, name):
            raise ValueError(f"probe variant {probe_variant!r} does not exist for {name}")
        identity = {
            "schema": "cpi-probe-tune-v1",
            "suite_id": config["suite_id"],
            "dataset": dataset,
            "probe_variant": probe_variant,
            "probe_seed": probe_seed,
            "probe_model": probe_model,
            "apply_to": apply_to,
            "candidates": candidates,
            "code_fingerprint": _code_fingerprint(),
        }
        tuning_path = output / "tuning" / f"{name}.json"
        if tuning_path.exists() and not force:
            existing = json.loads(tuning_path.read_text(encoding="utf-8"))
            if existing.get("tuning_id") == _stable_id(identity):
                frozen[name] = existing["frozen_model_config"]
                print(f"[probe] dataset={name} reused frozen tuning={tuning_path}", flush=True)
                continue

        candidate_results = []
        print(
            f"[probe] dataset={name} variant={probe_variant} model={probe_model} "
            f"candidates={len(candidates)} seed={probe_seed}",
            flush=True,
        )
        probe_output = output / "probe_runs" / name
        shared = _build_shared_inputs(
            catalog=catalog,
            dataset_config=dataset,
            variant=probe_variant,
            seed=probe_seed,
            suite_config=config,
            output_dir=probe_output,
            force=force,
        )
        for candidate_index, overrides in enumerate(candidates, start=1):
            probe_config = copy.deepcopy(config)
            probe_config["suite_id"] = (
                f"{config['suite_id']}-probe-{name}-{candidate_index}-{_stable_id(overrides)[:8]}"
            )
            base = probe_config.get("model_config", {}).get(probe_model, {})
            probe_config.setdefault("model_config", {})[probe_model] = {**base, **overrides}
            record = _run_one(
                dataset_config=dataset,
                variant=probe_variant,
                model_name=probe_model,
                seed=probe_seed,
                suite_config=probe_config,
                output_dir=probe_output,
                force=force,
                shared_inputs=shared,
            )
            metric = record.get("primary_metric")
            score = record.get(metric) if metric else None
            valid = record["status"] == "succeeded" and score is not None and np.isfinite(score)
            candidate_results.append(
                {
                    "candidate": candidate_index,
                    "overrides": overrides,
                    "run_id": record["run_id"],
                    "status": record["status"],
                    "metric": metric,
                    "score": float(score) if valid else None,
                    "runtime_seconds": record["runtime_seconds"],
                }
            )
            print(
                f"  [probe {candidate_index}/{len(candidates)}] status={record['status']} "
                f"{metric}={score}",
                flush=True,
            )
        successful = [row for row in candidate_results if row["score"] is not None]
        if not successful:
            raise RuntimeError(f"all probe candidates failed for dataset {name}")
        relative_tolerance = float(
            specification.get("selection_relative_tolerance", 0.0)
        )
        best_score, near_optimal = _near_minimum_candidates(
            successful, relative_tolerance
        )

        def capacity_key(
            row: dict[str, Any],
        ) -> tuple[float, float, float, float, float, float]:
            overrides = row["overrides"]
            clauses = float(overrides.get("clauses", np.inf))
            width = float(overrides.get("predicates_per_clause", np.inf))
            terms = float(overrides.get("max_symbolic_terms", 1))
            screened = float(overrides.get("symbolic_max_features", np.inf))
            return (
                clauses * width,
                clauses,
                width,
                terms,
                screened,
                float(row["score"]),
            )

        winner = min(near_optimal, key=capacity_key)
        winning_overrides = winner["overrides"]
        frozen_models = {
            target: {
                **config.get("model_config", {}).get(target, {}),
                **winning_overrides,
            }
            for target in apply_to
        }
        artifact = {
            **identity,
            "tuning_id": _stable_id(identity),
            "selection_rule": (
                "smallest clauses-times-predicates capacity within configured relative "
                "tolerance of the minimum probe primary metric"
            ),
            "best_score": best_score,
            "selection_relative_tolerance": relative_tolerance,
            "near_optimal_candidates": [row["candidate"] for row in near_optimal],
            "probe_seed_excluded_from_replications": True,
            "candidate_results": candidate_results,
            "winner": winner,
            "frozen_model_config": frozen_models,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json_atomic(tuning_path, artifact)
        frozen[name] = frozen_models
        print(
            f"  [probe] froze candidate={winner['candidate']} score={winner['score']} "
            f"for {', '.join(apply_to)}",
            flush=True,
        )
    return frozen


def _run_one(
    *,
    dataset_config: dict[str, Any],
    variant: str,
    model_name: str,
    seed: int,
    suite_config: dict[str, Any],
    output_dir: Path,
    force: bool,
    shared_inputs: SharedInputs,
) -> dict[str, Any]:
    identity = {
        "schema": RESULT_SCHEMA_VERSION,
        "suite_id": suite_config["suite_id"],
        "dataset": dataset_config["name"],
        "variant": variant,
        "protocol": dataset_config.get("protocol", "native_five_way"),
        "model": model_name,
        "seed": seed,
        "split_fractions": suite_config.get("split_fractions"),
        "nuisance": suite_config.get("nuisance", {}),
        "acceptance_threshold_sweep": suite_config.get("acceptance_threshold_sweep", {}),
        "torch_device": suite_config.get("torch_device", "cpu"),
        "split_hash": shared_inputs.split_hash,
        "nuisance_id": shared_inputs.nuisance_id,
        "nuisance_prediction_hash": shared_inputs.nuisance_hash,
        "model_config": suite_config.get("model_config", {}).get(model_name, {}),
        "dataset_config": dataset_config,
        "code_fingerprint": _code_fingerprint(),
    }
    run_id = _stable_id(identity)
    run_path = output_dir / "runs" / f"{run_id}.json"
    if run_path.exists() and not force:
        existing = json.loads(run_path.read_text(encoding="utf-8"))
        if existing.get("status") == "succeeded":
            return existing
    started_wall = datetime.now(timezone.utc)
    started = time.perf_counter()
    tracemalloc.start()
    base_record: dict[str, Any] = {
        **identity,
        "run_id": run_id,
        "status": "running",
        "started_at_utc": started_wall.isoformat(),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "result_schema_version": RESULT_SCHEMA_VERSION,
    }
    _write_json_atomic(run_path, base_record)
    tracker = ComputeTracker(
        f"{dataset_config['name']}/{variant}/{model_name}/seed-{seed}",
        interval_seconds=suite_config.get("progress_interval_seconds", 30),
    )
    try:
        bundle = shared_inputs.bundle
        split = shared_inputs.split
        prepared = shared_inputs.prepared
        nuisance = shared_inputs.nuisance
        model_started = time.perf_counter()
        if model_name in BASELINE_PANEL:
            result = fit_baseline(
                model_name,
                prepared,
                nuisance,
                seed=seed,
                torch_device=suite_config.get("torch_device", "cpu"),
            )
        elif model_name in CPI_PANEL:
            result = fit_cpi(
                model_name,
                prepared,
                nuisance,
                seed=seed,
                config=suite_config.get("model_config", {}).get(model_name, {}),
            )
        else:
            raise ValueError(f"model {model_name!r} is not registered")
        model_seconds = time.perf_counter() - model_started
        metrics = evaluate(result, bundle, split.test, nuisance)
        acceptance_curve = _acceptance_curve(
            result=result,
            bundle=bundle,
            split=split,
            nuisance=nuisance,
            suite_config=suite_config,
        )
        prediction_dir = output_dir / "predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        prediction_path = prediction_dir / f"{run_id}.npz"
        truth = (
            np.asarray([], dtype=float)
            if bundle.true_tau is None
            else bundle.true_tau.iloc[split.test].to_numpy(dtype=float)
        )
        np.savez_compressed(
            prediction_path,
            test_index=split.test,
            tau=result.tau,
            true_tau=truth,
            treatment=bundle.treatment.iloc[split.test].to_numpy(),
            outcome=bundle.outcome.iloc[split.test].to_numpy(),
            **{
                f"tau_{name}": values
                for name, values in result.alternative_tau.items()
            },
        )
        _, peak = tracemalloc.get_traced_memory()
        compute = tracker.stop()
        record = {
            **base_record,
            "status": "succeeded",
            **metrics,
            "primary_metric": "pehe" if bundle.true_tau is not None else "qhat_dr",
            "qhat_propensity_kind": (
                "known_constant_rct"
                if bundle.known_propensity is not None and nuisance.diagnostics["known_propensity_used"]
                else "estimated_conditional"
            ),
            "qhat_interpretation": (
                "not_reported_unit_level_truth_available"
                if bundle.true_tau is not None
                else (
                    "rct_evaluation"
                    if bundle.known_propensity is not None
                    and nuisance.diagnostics["known_propensity_used"]
                    else "observational_diagnostic"
                )
            ),
            "n_rows": len(bundle.x),
            "n_features_raw": bundle.x.shape[1],
            "n_features_encoded": prepared.x_standard.shape[1],
            "n_train": len(split.train),
            "n_validation": len(split.validation),
            "n_discovery": len(split.discovery),
            "n_acceptance": len(split.acceptance),
            "n_test": len(split.test),
            "treatment_rate_train": float(bundle.treatment.iloc[split.train].mean()),
            "treatment_rate_test": float(bundle.treatment.iloc[split.test].mean()),
            "outcome_mean_train": float(bundle.outcome.iloc[split.train].mean()),
            "outcome_std_train": float(bundle.outcome.iloc[split.train].std()),
            "true_tau_mean_train": (
                None
                if bundle.true_tau is None
                else float(bundle.true_tau.iloc[split.train].mean())
            ),
            "true_tau_std_train": (
                None
                if bundle.true_tau is None
                else float(bundle.true_tau.iloc[split.train].std())
            ),
            "outcome_sd_to_abs_ate_train": (
                None
                if bundle.true_tau is None
                else float(bundle.outcome.iloc[split.train].std())
                / max(abs(float(bundle.true_tau.iloc[split.train].mean())), 1e-12)
            ),
            "outcome_sd_to_cate_sd_train": (
                None
                if bundle.true_tau is None
                else float(bundle.outcome.iloc[split.train].std())
                / max(float(bundle.true_tau.iloc[split.train].std()), 1e-12)
            ),
            "outcome_scale_policy": result.diagnostics.get(
                "outcome_scale_policy", _outcome_scale_policy(model_name)
            ),
            "dataset_metadata": bundle.metadata,
            "dataset_source_path": bundle.source_path,
            "split_hash": shared_inputs.split_hash,
            "split_policy": shared_inputs.split_policy,
            "preprocessing": prepared.preprocessing_info,
            "nuisance_diagnostics": nuisance.diagnostics,
            "nuisance_id": shared_inputs.nuisance_id,
            "nuisance_prediction_hash": shared_inputs.nuisance_hash,
            "nuisance_artifact_path": str(shared_inputs.nuisance_artifact_path),
            "nuisance_prediction_path": str(shared_inputs.nuisance_prediction_path),
            "nuisance_cache_status": shared_inputs.cache_status,
            "nuisance_cost_scope": "shared_once_per_dataset_variant_seed_not_additive_across_models",
            "model_diagnostics": result.diagnostics,
            "execution_device": result.diagnostics.get("device", "cpu"),
            "acceptance_curve": acceptance_curve,
            "n_parameters": result.n_parameters,
            "prediction_path": str(prediction_path),
            "nuisance_runtime_seconds": shared_inputs.nuisance_fit_seconds,
            "model_runtime_seconds": model_seconds,
            "runtime_seconds": compute["wall_seconds"],
            "python_peak_memory_mb": peak / (1024**2),
            **_compute_fields(compute),
            "environment": _environment(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    except KeyboardInterrupt:
        _, peak = tracemalloc.get_traced_memory()
        compute = tracker.stop()
        record = {
            **base_record,
            "status": "interrupted",
            "runtime_seconds": compute["wall_seconds"],
            "python_peak_memory_mb": peak / (1024**2),
            **_compute_fields(compute),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json_atomic(run_path, record)
        raise
    except Exception as error:
        _, peak = tracemalloc.get_traced_memory()
        compute = tracker.stop()
        record = {
            **base_record,
            "status": "failed",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
            "runtime_seconds": compute["wall_seconds"],
            "python_peak_memory_mb": peak / (1024**2),
            **_compute_fields(compute),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    finally:
        tracker.stop()
        tracemalloc.stop()
    _write_json_atomic(run_path, record)
    return record


def run_suite(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    force: bool = False,
    limit: int | None = None,
    progress_interval_seconds: float | None = None,
) -> list[dict[str, Any]]:
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "cpi-benchmark-suite-v1":
        raise ValueError("unsupported benchmark suite schema")
    if progress_interval_seconds is not None:
        config["progress_interval_seconds"] = max(float(progress_interval_seconds), 1.0)
    torch_device = str(config.get("torch_device", "cpu"))
    if torch_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"suite requests torch_device={torch_device!r}, but CUDA is unavailable")
    print(
        f"[hardware] torch_device={torch_device} cuda_available={torch.cuda.is_available()} "
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
        flush=True,
    )
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output / "suite_config.json", config)
    catalog = DatasetCatalog.from_config(config["data"], base_dir=config_path.parent)
    frozen = _probe_and_freeze(
        config=config,
        catalog=catalog,
        config_dir=config_path.parent,
        output=output,
        force=force,
    )
    jobs = []
    for dataset in config["datasets"]:
        for variant in _read_variants(dataset, catalog, config_path.parent):
            for seed in config["seeds"]:
                for model in config["models"]:
                    jobs.append((dataset, variant, model, int(seed)))
    if limit is not None:
        jobs = jobs[:limit]
    records = []
    suite_started = time.perf_counter()
    current_shared_key: tuple[str, str, int] | None = None
    current_shared: SharedInputs | None = None
    for index, (dataset, variant, model, seed) in enumerate(jobs, start=1):
        print(
            f"[{index}/{len(jobs)}] dataset={dataset['name']} variant={variant} "
            f"model={model} seed={seed}",
            flush=True,
        )
        try:
            shared_key = (dataset["name"], variant, seed)
            if shared_key != current_shared_key:
                current_shared = _build_shared_inputs(
                    catalog=catalog,
                    dataset_config=dataset,
                    variant=variant,
                    seed=seed,
                    suite_config=config,
                    output_dir=output,
                    force=force,
                )
                current_shared_key = shared_key
            assert current_shared is not None
            job_config = copy.deepcopy(config)
            if model in frozen.get(dataset["name"], {}):
                base_model_config = job_config.get("model_config", {}).get(model, {})
                job_config.setdefault("model_config", {})[model] = {
                    **base_model_config,
                    **frozen[dataset["name"]][model],
                }
            record = _run_one(
                dataset_config=dataset,
                variant=variant,
                model_name=model,
                seed=seed,
                suite_config=job_config,
                output_dir=output,
                force=force,
                shared_inputs=current_shared,
            )
        except KeyboardInterrupt:
            rebuild_metrics(records, output)
            print(
                f"interrupted after {len(records)}/{len(jobs)} completed jobs; "
                f"completed records are preserved in {output}",
                flush=True,
            )
            raise
        records.append(record)
        elapsed = time.perf_counter() - suite_started
        eta = (elapsed / index) * (len(jobs) - index) if index else 0.0
        promotion = ""
        if (
            model.startswith("cpi.system")
            or model.startswith("cpi.factual.system")
        ) and record["status"] == "succeeded":
            decision = record.get("model_diagnostics", {}).get("promotion_decision", "unknown")
            promotion = f" promotion={decision}"
        gpu_alloc = record.get("gpu_peak_allocated_mb")
        gpu_reserved = record.get("gpu_peak_reserved_mb")
        gpu_text = (
            " gpu_alloc_peak=unavailable gpu_reserved_peak=unavailable"
            if gpu_alloc is None
            else f" gpu_alloc_peak={gpu_alloc:.1f}MB gpu_reserved_peak={gpu_reserved:.1f}MB"
        )
        print(
            f"  status={record['status']} runtime={record['runtime_seconds']:.2f}s "
            f"suite_elapsed={elapsed:.1f}s eta={eta:.1f}s "
            f"device={record.get('execution_device', 'unknown')}{gpu_text}{promotion}",
            flush=True,
        )
    rebuild_metrics(records, output)
    return records
