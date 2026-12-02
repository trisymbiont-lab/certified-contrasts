from __future__ import annotations

import math
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


METRICS = (
    "pehe",
    "cate_mae",
    "ate_estimate",
    "ate_truth",
    "ate_bias_signed",
    "ate_error",
    "policy_regret",
    "qhat",
    "qhat_dr",
    "robinson_r_loss",
    "factual_rmse",
    "runtime_seconds",
    "nuisance_runtime_seconds",
    "model_runtime_seconds",
    "cpu_total_seconds",
    "cpu_equivalent_cores",
    "peak_rss_mb",
    "python_peak_memory_mb",
    "gpu_peak_allocated_mb",
    "gpu_peak_reserved_mb",
)

PAIRED_LOWER_IS_BETTER = (
    "pehe",
    "cate_mae",
    "ate_error",
    "policy_regret",
    "qhat",
    "qhat_dr",
    "robinson_r_loss",
    "factual_rmse",
)

ACCEPTANCE_CURVE_METRICS = (
    "pehe",
    "cate_mae",
    "ate_estimate",
    "ate_truth",
    "ate_bias_signed",
    "ate_error",
    "policy_regret",
    "qhat",
    "qhat_dr",
    "robinson_r_loss",
    "factual_rmse",
)


def _interval(values: pd.Series) -> tuple[float, float, float, float]:
    clean = values.dropna().astype(float).to_numpy()
    if len(clean) == 0:
        return math.nan, math.nan, math.nan, math.nan
    mean = float(clean.mean())
    std = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
    half = float(t.ppf(0.975, len(clean) - 1) * std / np.sqrt(len(clean))) if len(clean) > 1 else 0.0
    return mean, std, mean - half, mean + half


def write_aggregate_tables(metrics: pd.DataFrame, output_dir: Path) -> None:
    succeeded = metrics.loc[metrics.status == "succeeded"].copy()
    shared_rows = []
    for keys, current in succeeded.groupby(["dataset", "variant", "seed"], sort=False):
        split_count = int(current.split_hash.nunique(dropna=False))
        nuisance_id_count = int(current.nuisance_id.nunique(dropna=False))
        nuisance_hash_count = int(current.nuisance_prediction_hash.nunique(dropna=False))
        shared_rows.append(
            {
                "dataset": keys[0],
                "variant": keys[1],
                "seed": keys[2],
                "models": int(current.model.nunique()),
                "unique_split_hashes": split_count,
                "unique_nuisance_ids": nuisance_id_count,
                "unique_nuisance_prediction_hashes": nuisance_hash_count,
                "shared_inputs_consistent": bool(
                    split_count == nuisance_id_count == nuisance_hash_count == 1
                ),
            }
        )
    shared_audit = pd.DataFrame(
        shared_rows,
        columns=[
            "dataset", "variant", "seed", "models", "unique_split_hashes",
            "unique_nuisance_ids", "unique_nuisance_prediction_hashes",
            "shared_inputs_consistent",
        ],
    )
    shared_audit.to_csv(output_dir / "shared_inputs_audit.csv", index=False)
    if len(shared_audit) and not bool(shared_audit.shared_inputs_consistent.all()):
        raise RuntimeError("models within a dataset/variant/seed do not share split and nuisance inputs")

    scale_columns = [
        "dataset", "variant", "seed", "n_rows", "outcome_mean_train",
        "outcome_std_train", "true_tau_mean_train", "true_tau_std_train",
        "outcome_sd_to_abs_ate_train", "outcome_sd_to_cate_sd_train",
    ]
    for column in scale_columns:
        if column not in succeeded:
            succeeded[column] = None
    (
        succeeded[scale_columns]
        .drop_duplicates(subset=["dataset", "variant", "seed"])
        .to_csv(output_dir / "dataset_scale_audit.csv", index=False)
    )
    policy_columns = ["dataset", "model", "outcome_scale_policy"]
    for column in policy_columns:
        if column not in succeeded:
            succeeded[column] = None
    (
        succeeded[policy_columns]
        .drop_duplicates()
        .sort_values(["dataset", "model"])
        .to_csv(output_dir / "outcome_scale_policies.csv", index=False)
    )

    groups = ["dataset", "model"]
    rows = []
    for keys, current in succeeded.groupby(groups, sort=False):
        row = dict(zip(groups, keys))
        row.update(runs=int(len(current)), variants=int(current.variant.nunique()), seeds=int(current.seed.nunique()))
        for metric in METRICS:
            if metric not in current:
                continue
            mean, std, low, high = _interval(current[metric])
            row.update(
                {
                    f"{metric}_mean": mean,
                    f"{metric}_std": std,
                    f"{metric}_ci_low": low,
                    f"{metric}_ci_high": high,
                }
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "summary.csv", index=False)

    failures = metrics.loc[metrics.status != "succeeded"]
    failure_rows = (
        failures.groupby(["dataset", "model", "status"], dropna=False).size().rename("runs").reset_index()
        if len(failures)
        else pd.DataFrame(columns=["dataset", "model", "status", "runs"])
    )
    failure_rows.to_csv(output_dir / "failures.csv", index=False)

    paired_rows = []
    available_models = set(succeeded.model.astype(str))
    reference_names = [
        name
        for name in (
            "cpi.system",
            "cpi.system.locked",
            "cpi.system.unweighted",
            "cpi.factual.system",
            "cpi.factual.system.locked",
            "cpi.factual.system.additive",
            "cpi.factual.system.treatment_gated",
        )
        if name in available_models
    ]
    for reference_name in reference_names:
        keys = ["dataset", "variant", "seed"]
        reference = succeeded.loc[
            succeeded.model == reference_name, [*keys, *PAIRED_LOWER_IS_BETTER]
        ]
        for model_name, current in succeeded.loc[succeeded.model != reference_name].groupby("model"):
            joined = current[[*keys, *PAIRED_LOWER_IS_BETTER]].merge(
                reference, on=keys, suffixes=("_baseline", "_cpi"), validate="one_to_one"
            )
            for dataset, dataset_rows in joined.groupby("dataset"):
                for metric in PAIRED_LOWER_IS_BETTER:
                    difference = (
                        dataset_rows[f"{metric}_baseline"] - dataset_rows[f"{metric}_cpi"]
                    ).dropna()
                    mean, std, low, high = _interval(difference)
                    paired_rows.append(
                        {
                            "dataset": dataset,
                            "comparison": f"{reference_name} vs {model_name}",
                            "metric": metric,
                            "pairs": len(difference),
                            "improvement_mean": mean,
                            "improvement_std": std,
                            "improvement_ci_low": low,
                            "improvement_ci_high": high,
                            "wins": int((difference > 0).sum()),
                            "ties": int((difference == 0).sum()),
                        }
                    )
    pd.DataFrame(
        paired_rows,
        columns=[
            "dataset", "comparison", "metric", "pairs", "improvement_mean",
            "improvement_std", "improvement_ci_low", "improvement_ci_high", "wins", "ties",
        ],
    ).to_csv(output_dir / "paired.csv", index=False)

    promotion_columns = [
        "dataset", "variant", "seed", "model", "selected_expression",
        "selected_expression_intercept",
        "selected_expression_coefficient",
        "selected_expression_control_intercept",
        "selected_expression_control_coefficient",
        "selected_expression_treatment_intercept",
        "selected_expression_treatment_coefficient",
        "selected_expression_term_count", "selected_complexity", "symbolic_max_terms",
        "symbolic_feature_screen_method", "symbolic_feature_screen_limit",
        "symbolic_features_screened",
        "search_objective", "search_baseline_factual_mse",
        "search_candidate_factual_mse", "search_baseline_r_loss",
        "search_candidate_r_loss", "search_relative_improvement", "learnability_gate",
        "acceptance_objective", "base_acceptance_factual_mse",
        "promoted_acceptance_factual_mse", "base_acceptance_r_loss",
        "promoted_acceptance_r_loss",
        "acceptance_relative_improvement", "acceptance_gain_gate_passed",
        "acceptance_complexity_margin", "acceptance_complexity_gate_passed",
        "predicate_use_gate_passed",
        "treatment_contrast_rms", "minimum_treatment_contrast_rms",
        "treatment_contrast_gate_passed",
        "promotion_attempted", "promotion_accepted", "promotion_decision",
        "promotion_rejection_reasons", "system_prediction_source",
        "symbolic_input_representation", "predicate_injection_mode",
        "invented_predicate_selected", "invented_predicate_selected_clause_count",
        "invented_term_count", "invented_terms_selected",
        "invented_term_selection_rate",
        "invented_predicate_initial_clause_count",
        "invented_predicate_contribution_proxy",
        "invented_predicate_scaler_kind", "invented_predicate_scaler_data_min",
        "invented_predicate_scaler_data_max", "invented_predicate_scaler_data_range",
        "invented_predicate_scaler_clipped_low_rows",
        "invented_predicate_scaler_clipped_high_rows",
    ]
    system_mask = (
        succeeded.model.astype(str).str.startswith("cpi.system")
        | succeeded.model.astype(str).str.startswith("cpi.factual.system")
    )
    systems = succeeded.loc[system_mask].copy()
    for column in promotion_columns:
        if column not in systems:
            systems[column] = None
    systems[promotion_columns].to_csv(output_dir / "promotion_events.csv", index=False)

    promotion_rows = []
    for keys, current in systems.groupby(["dataset", "model"], sort=False):
        attempted = current.promotion_attempted.fillna(False).astype(bool)
        accepted = current.promotion_accepted.fillna(False).astype(bool)
        predicate_selected = current.invented_predicate_selected.fillna(False).astype(bool)
        terms_invented = pd.to_numeric(
            current.invented_term_count, errors="coerce"
        ).fillna(0)
        terms_selected = pd.to_numeric(
            current.invented_terms_selected, errors="coerce"
        ).fillna(0)
        rejection_counts = (
            current.loc[attempted & ~accepted, "promotion_rejection_reasons"]
            .fillna("unspecified")
            .value_counts()
            .to_dict()
        )
        expressions = current.selected_expression.dropna().astype(str)
        promotion_rows.append(
            {
                "dataset": keys[0],
                "model": keys[1],
                "cpi_system_runs": int(len(current)),
                "promotion_attempts": int(attempted.sum()),
                "promotion_acceptances": int(accepted.sum()),
                "promotion_rate": float(accepted.sum() / attempted.sum()) if attempted.any() else math.nan,
                "invented_predicate_selections": int(predicate_selected.sum()),
                "invented_predicate_selection_rate": float(predicate_selected.mean()),
                "invented_terms": int(terms_invented.sum()),
                "invented_terms_selected": int(terms_selected.sum()),
                "invented_term_selection_rate": (
                    float(terms_selected.sum() / terms_invented.sum())
                    if terms_invented.sum() > 0
                    else math.nan
                ),
                "learnability_gate_passes": int(
                    current.learnability_gate.fillna(False).astype(bool).sum()
                ),
                "acceptance_gain_gate_passes": int(
                    current.acceptance_gain_gate_passed.fillna(False).astype(bool).sum()
                ),
                "acceptance_complexity_gate_passes": int(
                    current.acceptance_complexity_gate_passed.fillna(False).astype(bool).sum()
                ),
                "predicate_use_gate_passes": int(
                    current.predicate_use_gate_passed.fillna(False).astype(bool).sum()
                ),
                "treatment_contrast_gate_passes": int(
                    current.treatment_contrast_gate_passed.fillna(True).astype(bool).sum()
                ),
                "most_selected_expression": (
                    expressions.value_counts().index[0] if len(expressions) else None
                ),
                "rejection_reason_counts": json.dumps(rejection_counts, sort_keys=True),
            }
        )
    pd.DataFrame(
        promotion_rows,
        columns=[
            "dataset", "model", "cpi_system_runs", "promotion_attempts",
            "promotion_acceptances", "promotion_rate", "learnability_gate_passes",
            "invented_predicate_selections", "invented_predicate_selection_rate",
            "invented_terms", "invented_terms_selected", "invented_term_selection_rate",
            "acceptance_gain_gate_passes", "acceptance_complexity_gate_passes",
            "predicate_use_gate_passes",
            "treatment_contrast_gate_passes",
            "most_selected_expression", "rejection_reason_counts",
        ],
    ).to_csv(output_dir / "promotion_summary.csv", index=False)


def write_acceptance_curve_tables(run_records: list[dict], output_dir: Path) -> None:
    event_rows = []
    for record in run_records:
        if (
            record.get("status") != "succeeded"
            or not (
                str(record.get("model", "")).startswith("cpi.system")
                or str(record.get("model", "")).startswith("cpi.factual.system")
            )
        ):
            continue
        diagnostics = record.get("model_diagnostics", {})
        for point in record.get("acceptance_curve", []):
            event_rows.append(
                {
                    "run_id": record["run_id"],
                    "dataset": record["dataset"],
                    "variant": record["variant"],
                    "seed": record["seed"],
                    "model": record["model"],
                    "primary_metric": record["primary_metric"],
                    "observed_acceptance_relative_improvement": diagnostics.get(
                        "acceptance_relative_improvement"
                    ),
                    "discovery_gate_passed": diagnostics.get("learnability_gate"),
                    "complexity_gate_passed": diagnostics.get(
                        "acceptance_complexity_gate_passed"
                    ),
                    "predicate_use_gate_passed": diagnostics.get(
                        "predicate_use_gate_passed"
                    ),
                    "treatment_contrast_gate_passed": diagnostics.get(
                        "treatment_contrast_gate_passed"
                    ),
                    **point,
                }
            )
    event_columns = [
        "run_id", "dataset", "variant", "seed", "model", "primary_metric",
        "threshold_order", "threshold_label", "acceptance_threshold", "policy",
        "promoted", "prediction_source", "is_primary_threshold",
        "observed_acceptance_relative_improvement", "discovery_gate_passed",
        "complexity_gate_passed", "predicate_use_gate_passed",
        "treatment_contrast_gate_passed",
        *ACCEPTANCE_CURVE_METRICS,
    ]
    events = pd.DataFrame(event_rows, columns=event_columns)
    events.to_csv(output_dir / "acceptance_curve_events.csv", index=False)

    summary_rows = []
    if len(events):
        groups = ["dataset", "model", "threshold_order", "threshold_label", "policy"]
        for keys, current in events.groupby(groups, sort=False, dropna=False):
            row = dict(zip(groups, keys))
            row.update(
                acceptance_threshold=current.acceptance_threshold.iloc[0],
                runs=int(len(current)),
                variants=int(current.variant.nunique()),
                seeds=int(current.seed.nunique()),
                promotions=int(current.promoted.astype(bool).sum()),
                promotion_rate=float(current.promoted.astype(bool).mean()),
                is_primary_threshold=bool(current.is_primary_threshold.astype(bool).all()),
            )
            for metric in ACCEPTANCE_CURVE_METRICS:
                mean, std, low, high = _interval(current[metric])
                row.update(
                    {
                        f"{metric}_mean": mean,
                        f"{metric}_std": std,
                        f"{metric}_ci_low": low,
                        f"{metric}_ci_high": high,
                    }
                )
            summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(
        output_dir / "acceptance_curve_summary.csv", index=False
    )


def write_promotion_stage_tables(run_records: list[dict], output_dir: Path) -> None:
    """Flatten CPI stage diagnostics into analysis-ready event and summary tables."""

    event_rows = []
    for record in run_records:
        if (
            record.get("status") != "succeeded"
            or not (
                str(record.get("model", "")).startswith("cpi.system")
                or str(record.get("model", "")).startswith("cpi.factual.system")
            )
        ):
            continue
        diagnostics = record.get("model_diagnostics", {})
        for stage in diagnostics.get("promotion_stage_diagnostics", []):
            event_rows.append(
                {
                    "run_id": record["run_id"],
                    "dataset": record["dataset"],
                    "variant": record["variant"],
                    "seed": record["seed"],
                    "model": record["model"],
                    "selected_expression": diagnostics.get("selected_expression"),
                    "promotion_accepted": diagnostics.get("promotion_accepted"),
                    **stage,
                }
            )
    columns = [
        "run_id", "dataset", "variant", "seed", "model", "selected_expression",
        "promotion_accepted", "partition", "evaluation_role", "stage", "n",
        "objective", "objective_loss", "objective_improvement_vs_base",
        "objective_relative_improvement_vs_base",
        "paired_improvement_standard_error", "paired_improvement_ci_low",
        "paired_improvement_ci_high", "pehe", "pehe_improvement_vs_base",
    ]
    events = pd.DataFrame(event_rows, columns=columns)
    events.to_csv(output_dir / "promotion_stage_events.csv", index=False)

    summary_rows = []
    numeric = [
        "objective_loss", "objective_improvement_vs_base",
        "objective_relative_improvement_vs_base", "pehe", "pehe_improvement_vs_base",
    ]
    if len(events):
        for keys, current in events.groupby(
            ["dataset", "model", "partition", "evaluation_role", "stage", "objective"],
            sort=False,
            dropna=False,
        ):
            row = dict(zip(
                ["dataset", "model", "partition", "evaluation_role", "stage", "objective"], keys
            ))
            row["runs"] = int(len(current))
            for metric in numeric:
                mean, std, low, high = _interval(current[metric])
                row.update(
                    {
                        f"{metric}_mean": mean,
                        f"{metric}_std": std,
                        f"{metric}_ci_low": low,
                        f"{metric}_ci_high": high,
                    }
                )
            row["positive_improvement_runs"] = int(
                (current.objective_improvement_vs_base.astype(float) > 0).sum()
            )
            row["paired_ci_excludes_zero_runs"] = int(
                (
                    (current.paired_improvement_ci_low.astype(float) > 0)
                    | (current.paired_improvement_ci_high.astype(float) < 0)
                ).sum()
            )
            summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(
        output_dir / "promotion_stage_summary.csv", index=False
    )


def write_predicate_invention_tables(metrics: pd.DataFrame, output_dir: Path) -> None:
    """Report every invention variant against CPI logic with a fixed sign.

    Gain is ``no_invention_value - invention_value`` for lower-is-better
    metrics, so positive values always favor predicate invention.
    """

    succeeded = metrics.loc[metrics.status == "succeeded"].copy()
    for metric in PAIRED_LOWER_IS_BETTER:
        if metric not in succeeded:
            succeeded[metric] = np.nan
    keys = ["dataset", "variant", "seed"]
    available = set(succeeded.model.astype(str)) if len(succeeded) else set()
    tracks = {
        "cpi.logic": (
            "cpi.symbolic_additive",
            "cpi.promoted",
            "cpi.promoted.locked",
            "cpi.system",
            "cpi.system.locked",
            "cpi.system.unweighted",
        ),
        "cpi.factual.logic": (
            "cpi.factual.symbolic_additive",
            "cpi.factual.promoted",
            "cpi.factual.promoted.locked",
            "cpi.factual.promoted.treatment_gated",
            "cpi.factual.system",
            "cpi.factual.system.additive",
            "cpi.factual.system.locked",
            "cpi.factual.system.treatment_gated",
        ),
        "cpi.factual.t.logic": (
            "cpi.factual.t.symbolic_additive",
            "cpi.factual.t.system.additive",
        ),
        "cpi.factual.t.ipw.logic": (
            "cpi.factual.t.ipw.symbolic_additive",
            "cpi.factual.t.ipw.system.additive",
        ),
        "cpi.factual.t.crossfit.system.additive": (),
        "cpi.factual.t.crossfit.ipw.system.additive": (),
    }
    event_rows = []
    for no_invention_model, candidates in tracks.items():
        if no_invention_model not in available:
            continue
        invention_models = [model for model in candidates if model in available]
        reference_columns = [*keys, "primary_metric", *PAIRED_LOWER_IS_BETTER]
        reference = succeeded.loc[
            succeeded.model == no_invention_model, reference_columns
        ]
        for model in invention_models:
            current = succeeded.loc[
                succeeded.model == model, [*keys, *PAIRED_LOWER_IS_BETTER]
            ]
            joined = reference.merge(
                current,
                on=keys,
                suffixes=("_no_invention", "_invention"),
                validate="one_to_one",
            )
            for _, row in joined.iterrows():
                for metric in PAIRED_LOWER_IS_BETTER:
                    no_invention = pd.to_numeric(
                        pd.Series([row[f"{metric}_no_invention"]]), errors="coerce"
                    ).iloc[0]
                    invention = pd.to_numeric(
                        pd.Series([row[f"{metric}_invention"]]), errors="coerce"
                    ).iloc[0]
                    if pd.isna(no_invention) or pd.isna(invention):
                        continue
                    gain = float(no_invention - invention)
                    event_rows.append(
                        {
                            **{key: row[key] for key in keys},
                            "no_invention_model": no_invention_model,
                            "invention_model": model,
                            "metric": metric,
                            "is_primary_metric": bool(metric == row["primary_metric"]),
                            "no_invention_value": float(no_invention),
                            "invention_value": float(invention),
                            "gain_vs_no_invention": gain,
                            "relative_gain_vs_no_invention": gain
                            / max(abs(float(no_invention)), 1e-12),
                            "invention_wins": bool(gain > 0),
                            "tie": bool(np.isclose(gain, 0.0, rtol=0.0, atol=1e-12)),
                        }
                    )
    event_columns = [
        *keys, "no_invention_model", "invention_model", "metric",
        "is_primary_metric", "no_invention_value", "invention_value",
        "gain_vs_no_invention", "relative_gain_vs_no_invention",
        "invention_wins", "tie",
    ]
    events = pd.DataFrame(event_rows, columns=event_columns)
    events.to_csv(output_dir / "predicate_invention_events.csv", index=False)

    summary_rows = []
    if len(events):
        groups = [
            "dataset", "no_invention_model", "invention_model", "metric",
            "is_primary_metric",
        ]
        for keys_value, current in events.groupby(groups, sort=False, dropna=False):
            row = dict(zip(groups, keys_value))
            row.update(
                runs=int(len(current)),
                variants=int(current.variant.nunique()),
                seeds=int(current.seed.nunique()),
                wins=int(current.invention_wins.astype(bool).sum()),
                ties=int(current.tie.astype(bool).sum()),
            )
            for metric in (
                "gain_vs_no_invention", "relative_gain_vs_no_invention"
            ):
                mean, std, low, high = _interval(current[metric])
                row.update(
                    {
                        f"{metric}_mean": mean,
                        f"{metric}_std": std,
                        f"{metric}_ci_low": low,
                        f"{metric}_ci_high": high,
                    }
                )
            summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(
        output_dir / "predicate_invention_summary.csv", index=False
    )


def rebuild_metrics(run_records: list[dict], output_dir: Path) -> pd.DataFrame:
    rows = []
    for record in run_records:
        row = {key: value for key, value in record.items() if not isinstance(value, (dict, list))}
        diagnostics = record.get("model_diagnostics", {})
        for key in (
            "selected_expression", "selected_expression_intercept",
            "selected_expression_coefficient",
            "selected_expression_control_intercept",
            "selected_expression_control_coefficient",
            "selected_expression_treatment_intercept",
            "selected_expression_treatment_coefficient",
            "selected_expression_term_count", "selected_complexity",
            "symbolic_max_terms", "symbolic_candidates",
            "symbolic_feature_screen_method", "symbolic_feature_screen_limit",
            "symbolic_features_screened",
            "search_objective", "search_baseline_factual_mse",
            "search_candidate_factual_mse", "search_baseline_r_loss",
            "search_candidate_r_loss", "search_relative_improvement",
            "learnability_gate", "minimum_discovery_improvement",
            "acceptance_objective", "base_acceptance_factual_mse",
            "promoted_acceptance_factual_mse", "base_acceptance_r_loss",
            "promoted_acceptance_r_loss", "acceptance_improvement",
            "acceptance_relative_improvement", "minimum_acceptance_improvement",
            "acceptance_gain_gate_passed", "acceptance_complexity_penalty",
            "acceptance_complexity_margin", "acceptance_complexity_gate_passed",
            "predicate_use_gate_passed",
            "treatment_contrast_rms", "minimum_treatment_contrast_rms",
            "treatment_contrast_gate_passed",
            "promotion_attempted", "promotion_accepted", "promotion_decision",
            "promotion_rejection_reasons", "system_promoted", "system_prediction_source",
            "symbolic_input_representation", "predicate_injection_mode",
            "invented_predicate_selected", "invented_predicate_selected_clause_count",
            "invented_term_count", "invented_terms_selected",
            "invented_term_selection_rate",
            "invented_predicate_initial_clause_count",
            "invented_predicate_contribution_proxy",
            "invented_predicate_scaler_kind", "invented_predicate_scaler_fit_partition",
            "invented_predicate_scaler_data_min", "invented_predicate_scaler_data_max",
            "invented_predicate_scaler_data_range",
            "invented_predicate_scaler_clipped_low_rows",
            "invented_predicate_scaler_clipped_high_rows",
            "compiled_nodes", "compile_max_error",
            "compiled_nodes_original", "compiled_nodes_simplified",
            "simplification_nodes_removed", "simplification_compression_ratio",
            "simplification_kind", "global_logic_program_schema",
        ):
            row[key] = diagnostics.get(key)
        rows.append(row)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    write_aggregate_tables(metrics, output_dir)
    write_acceptance_curve_tables(run_records, output_dir)
    write_promotion_stage_tables(run_records, output_dir)
    write_predicate_invention_tables(metrics, output_dir)
    return metrics
