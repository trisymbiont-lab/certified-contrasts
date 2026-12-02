from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .types import DatasetBundle


# Canonical ``select`` covariate order from vdorie/npci
# examples/ihdp_sim/data.R.  Keep the x-number aliases in raw data, but use
# these stable semantic labels in diagnostics and executable explanations.
IHDP_COVARIATE_DISPLAY_NAMES = (
    "birth_weight",
    "head_circumference",
    "weeks_preterm",
    "birth_order",
    "neonatal_health_index",
    "mother_age",
    "infant_sex_indicator",
    "twin_birth",
    "mother_married",
    "mother_less_than_high_school",
    "mother_high_school_graduate",
    "mother_some_college",
    "mother_smoked_during_pregnancy",
    "firstborn",
    "mother_drank_alcohol_during_pregnancy",
    "mother_used_drugs_during_pregnancy",
    "mother_worked_during_pregnancy",
    "received_prenatal_care",
    "site_arkansas",
    "site_einstein",
    "site_harvard",
    "site_miami",
    "site_pennsylvania",
    "site_texas",
    "site_washington",
)


SANDERCOCK_LEGACY_COLUMNS = (
    "RDELAY", "RCONSC", "SEX", "AGE", "RSLEEP", "RATRIAL", "RCT",
    "RVISINF", "RHEP24", "RASP3", "RSBP", "RDEF1", "RDEF2", "RDEF3",
    "RDEF4", "RDEF5", "RDEF6", "RDEF7", "RDEF8", "STYPE", "HOURLOCAL",
    "MINLOCAL", "DAYLOCAL", "RXHEP",
)

# Pretreatment clinical variables retained in the post-pilot, CT-imaged
# analysis cohort. RCT is constant by construction; local clock fields are
# administrative; RXHEP is a co-randomized intervention rather than a patient
# attribute and is handled by the factorial analysis instead.
SANDERCOCK_CLINICAL_COLUMNS = (
    "RDELAY", "RCONSC", "SEX", "AGE", "RSLEEP", "RATRIAL", "RVISINF",
    "RHEP24", "RASP3", "RSBP", "RDEF1", "RDEF2", "RDEF3", "RDEF4",
    "RDEF5", "RDEF6", "RDEF7", "RDEF8", "STYPE",
)

# Minimal factorial probe: retain the clean pretreatment profile and expose
# randomized heparin allocation as an ordinary model input. Aspirin remains
# the treatment column handled by the S-learner.
SANDERCOCK_CLINICAL_WITH_HEPARIN_COLUMNS = (
    *SANDERCOCK_CLINICAL_COLUMNS,
    "RXHEP",
)

# Aspirin-only demonstration cohort: prior and randomized heparin are excluded
# by the cohort rule, so the constant RHEP24 field is omitted from the model.
SANDERCOCK_ASPIRIN_ONLY_COLUMNS = tuple(
    column for column in SANDERCOCK_CLINICAL_COLUMNS if column != "RHEP24"
)


def display_feature_names(
    bundle: DatasetBundle,
    encoded_names: tuple[str, ...],
) -> tuple[str, ...]:
    """Return stable human-readable labels without changing matrix ordering."""
    expected = tuple(f"x{index}" for index in range(1, 26))
    if bundle.name == "ihdp" and encoded_names == expected:
        return IHDP_COVARIATE_DISPLAY_NAMES
    return encoded_names


@dataclass(frozen=True)
class DatasetCatalog:
    """Locations of external benchmark assets.

    Raw datasets are intentionally external to Git. ``simulation_root`` should
    contain ``ihdp_sims/`` and ``acic_2018/``; ``real_data_root`` should contain
    the canonical Yu--Sun CSV exports.
    """

    simulation_root: Path
    real_data_root: Path | None = None
    twins_root: Path | None = None

    @classmethod
    def from_config(cls, config: dict, *, base_dir: Path | None = None) -> "DatasetCatalog":
        base = Path.cwd() if base_dir is None else base_dir
        simulation_value = Path(os.path.expandvars(config["simulation_root"])).expanduser()
        simulation_root = (base / simulation_value).resolve() if not simulation_value.is_absolute() else simulation_value.resolve()
        real = config.get("real_data_root")
        if real is None:
            real_root = None
        else:
            real_value = Path(os.path.expandvars(real)).expanduser()
            real_root = (base / real_value).resolve() if not real_value.is_absolute() else real_value.resolve()
        twins = config.get("twins_root")
        if twins is None:
            twins_root = None
        else:
            twins_value = Path(os.path.expandvars(twins)).expanduser()
            twins_root = (base / twins_value).resolve() if not twins_value.is_absolute() else twins_value.resolve()
        return cls(simulation_root, real_root, twins_root)

    def require_real_root(self) -> Path:
        if self.real_data_root is None:
            raise ValueError("real_data_root is required for this dataset")
        return self.real_data_root

    def require_twins_root(self) -> Path:
        if self.twins_root is None:
            raise ValueError("twins_root is required for the TWINS dataset")
        return self.twins_root


@lru_cache(maxsize=128)
def file_sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _series(values, name: str) -> pd.Series:
    return pd.Series(values, name=name).reset_index(drop=True)


def load_ihdp(catalog: DatasetCatalog, variant: str) -> DatasetBundle:
    path = catalog.simulation_root / "ihdp_sims" / f"{variant.removesuffix('.csv')}.csv"
    frame = pd.read_csv(path)
    x_columns = [column for column in frame if column.startswith("x")]
    return DatasetBundle(
        "ihdp",
        path.stem,
        frame[x_columns].reset_index(drop=True),
        _series(frame["treatment"].astype(int), "treatment"),
        _series(frame["y_factual"].astype(float), "outcome"),
        true_tau=_series(frame["mu1"] - frame["mu0"], "true_tau"),
        mu0=_series(frame["mu0"], "mu0"),
        mu1=_series(frame["mu1"], "mu1"),
        source_path=path,
        metadata={"source_sha256": file_sha256(path), "protocol": "IHDP native simulation"},
    ).validate()


def load_acic_2018(catalog: DatasetCatalog, variant: str) -> DatasetBundle:
    root = catalog.simulation_root / "acic_2018"
    file_id = variant.removesuffix(".csv")
    factual_path = root / f"{file_id}.csv"
    counterfactual_path = root / f"{file_id}_cf.csv"
    covariate_path = root / "x.csv"
    observed = pd.read_csv(factual_path)
    counterfactual = pd.read_csv(counterfactual_path)
    covariates = pd.read_csv(covariate_path)
    frame = observed.merge(counterfactual, on="sample_id", validate="one_to_one").merge(
        covariates, on="sample_id", validate="one_to_one"
    )
    x_columns = [column for column in covariates if column != "sample_id"]
    required = ["z", "y", "y0", "y1", *x_columns]
    finite = np.isfinite(frame[required].to_numpy(dtype=float)).all(axis=1)
    dropped = int((~finite).sum())
    frame = frame.loc[finite].reset_index(drop=True)
    return DatasetBundle(
        "acic_2018",
        file_id,
        frame[x_columns],
        _series(frame["z"].astype(int), "treatment"),
        _series(frame["y"], "outcome"),
        true_tau=_series(frame["y1"] - frame["y0"], "true_tau"),
        mu0=_series(frame["y0"], "mu0"),
        mu1=_series(frame["y1"], "mu1"),
        source_path=factual_path,
        metadata={
            "factual_sha256": file_sha256(factual_path),
            "counterfactual_sha256": file_sha256(counterfactual_path),
            "dropped_nonfinite_rows": dropped,
            "protocol": "ACIC 2018 simulation",
        },
    ).validate()


def load_twins(catalog: DatasetCatalog, variant: str, *, seed: int = 0) -> DatasetBundle:
    """Load the CEVAE TWINS release as a pair-level semi-synthetic RCT.

    Each row is a same-sex twin pair for which both infant mortalities are
    observed. Following the canonical benchmark cohort definition, both birth
    weights must be below 2 kg. Assignment then randomly selects which twin is
    observed, so the two mortalities serve as known potential outcomes while
    the propensity is exactly one half.
    """

    if variant != "rct":
        raise ValueError("the TWINS adapter currently exposes the single variant 'rct'")
    root = catalog.require_twins_root()
    x_path = root / "twin_pairs_X_3years_samesex.csv"
    y_path = root / "twin_pairs_Y_3years_samesex.csv"
    treatment_path = root / "twin_pairs_T_3years_samesex.csv"
    x = pd.read_csv(x_path)
    potential = pd.read_csv(y_path)
    weights = pd.read_csv(treatment_path)
    finite_weight = np.isfinite(weights[["dbirwt_0", "dbirwt_1"]]).all(axis=1)
    eligible = finite_weight & (weights["dbirwt_0"] < 2000) & (weights["dbirwt_1"] < 2000)
    x = x.loc[eligible].reset_index(drop=True)
    potential = potential.loc[eligible].reset_index(drop=True)

    # IDs and within-pair birth-order fields identify a particular infant and
    # are not pretreatment pair-level covariates. CSV index artifacts are also
    # removed explicitly rather than being allowed into the model matrix.
    excluded = {"infant_id_0", "infant_id_1", "bord_0", "bord_1"}
    covariates = [
        column for column in x
        if not column.startswith("Unnamed:") and column not in excluded
    ]
    mu0 = potential["mort_0"].astype(float)
    mu1 = potential["mort_1"].astype(float)
    rng = np.random.default_rng(seed)
    treatment = pd.Series(rng.binomial(1, 0.5, len(x)), name="treatment")
    outcome = pd.Series(np.where(treatment == 1, mu1, mu0), name="outcome")
    return DatasetBundle(
        "twins",
        variant,
        x[covariates],
        treatment,
        outcome,
        true_tau=_series(mu1 - mu0, "true_tau"),
        mu0=_series(mu0, "mu0"),
        mu1=_series(mu1, "mu1"),
        known_propensity=0.5,
        source_path=x_path,
        metadata={
            "x_sha256": file_sha256(x_path),
            "y_sha256": file_sha256(y_path),
            "birth_weight_sha256": file_sha256(treatment_path),
            "source": "archived AMLab-Amsterdam/CEVAE TWINS release",
            "source_url": "https://github.com/AMLab-Amsterdam/CEVAE/tree/master/datasets/TWINS",
            "cohort": "same-sex pairs with both birth weights below 2000 g",
            "eligible_pairs": int(eligible.sum()),
            "excluded_pairs": int((~eligible).sum()),
            "assignment_seed": seed,
            "assignment": "Bernoulli(0.5), independently by twin pair",
            "true_population_ate": float((mu1 - mu0).mean()),
            "protocol": "pair-level semi-synthetic randomized trial",
        },
    ).validate()


def load_hillstrom(catalog: DatasetCatalog, outcome: str) -> DatasetBundle:
    path = catalog.require_real_root() / "hillstrom_2008.csv"
    frame = pd.read_csv(path)
    treatment = (frame["segment"] != "No E-Mail").astype(int)
    covariates = frame.drop(columns=["segment", "visit", "conversion", "spend"])
    return DatasetBundle(
        "hillstrom", outcome, covariates, _series(treatment, "treatment"),
        _series(frame[outcome].astype(float), "outcome"),
        known_propensity=float(treatment.mean()), source_path=path,
        metadata={"source_sha256": file_sha256(path), "randomized_source": True},
    ).validate()


def load_sandercock(
    catalog: DatasetCatalog,
    variant: str,
    *,
    cohort: str = "all",
    feature_profile: str = "legacy",
) -> DatasetBundle:
    path = catalog.require_real_root() / "edinburgh_IST_corrected.csv"
    frame = pd.read_csv(path, encoding="latin1", low_memory=False)
    if not variant.startswith("rxasp_"):
        raise ValueError("Sandercock variants must use RXASP treatment")
    outcome_name = variant.removeprefix("rxasp_")
    outcome_maps = {
        "dead_or_dependent_6mo": frame["OCCODE"].map({1: 1, 2: 1, 3: 0, 4: 0}),
        "fdead": frame["FDEAD"].map({"Y": 1, "N": 0}),
        "ddead": frame["DDEAD"].map({"Y": 1, "N": 0}),
        "frecover": frame["FRECOVER"].map({"Y": 1, "N": 0}),
    }
    if outcome_name not in outcome_maps:
        raise ValueError(f"unknown Sandercock outcome {outcome_name!r}")
    if cohort not in {"all", "postpilot_ct", "postpilot_ct_aspirin_only"}:
        raise ValueError(
            "Sandercock cohort must be 'all', 'postpilot_ct', or "
            "'postpilot_ct_aspirin_only'"
        )
    if feature_profile == "legacy":
        columns = SANDERCOCK_LEGACY_COLUMNS
    elif feature_profile == "clinical":
        columns = SANDERCOCK_CLINICAL_COLUMNS
    elif feature_profile == "clinical_with_heparin":
        columns = SANDERCOCK_CLINICAL_WITH_HEPARIN_COLUMNS
    elif feature_profile == "aspirin_only":
        columns = SANDERCOCK_ASPIRIN_ONLY_COLUMNS
    else:
        raise ValueError(
            "Sandercock feature_profile must be 'legacy', 'clinical', "
            "'clinical_with_heparin', or 'aspirin_only'"
        )
    outcome = outcome_maps[outcome_name]
    valid = frame["RXASP"].isin(["Y", "N"]) & outcome.notna()
    if cohort in {"postpilot_ct", "postpilot_ct_aspirin_only"}:
        # The public data dictionary identifies the first 984 records as the
        # pilot phase, in which RATRIAL and RASP3 were not collected. CT is a
        # pretreatment field, so this restriction preserves randomization.
        valid &= (np.arange(len(frame)) >= 984) & frame["RCT"].eq("Y")
    if cohort == "postpilot_ct_aspirin_only":
        # Isolate the randomized aspirin comparison from both antecedent and
        # trial-allocated heparin exposure. RASP3 remains a baseline aspirin
        # history variable and is not filtered.
        valid &= frame["RHEP24"].eq("N") & frame["RXHEP"].eq("N")
    treatment = (frame.loc[valid, "RXASP"] == "Y").astype(int).reset_index(drop=True)
    return DatasetBundle(
        "sandercock", variant, frame.loc[valid, list(columns)].reset_index(drop=True),
        _series(treatment, "treatment"), _series(outcome.loc[valid].astype(float), "outcome"),
        known_propensity=float(treatment.mean()), source_path=path,
        metadata={
            "source_sha256": file_sha256(path),
            "randomized_source": True,
            "cohort": cohort,
            "feature_profile": feature_profile,
            "cohort_rule": (
                "all randomized records with observed outcome"
                if cohort == "all"
                else (
                    "source row >= 984, CT before randomization, observed outcome"
                    if cohort == "postpilot_ct"
                    else (
                        "source row >= 984, CT before randomization, observed outcome, "
                        "no heparin in prior 24 hours, randomized to avoid heparin"
                    )
                )
            ),
        },
    ).validate()


def load_criteo(
    catalog: DatasetCatalog,
    outcome: str,
    *,
    sample_size: int = 200_000,
    seed: int = 0,
    chunksize: int = 250_000,
) -> DatasetBundle:
    if outcome not in {"visit", "conversion"}:
        raise ValueError("Criteo outcome must be visit or conversion")
    path = catalog.require_real_root() / "criteo_uplift_v2_1.csv"
    features = [f"f{i}" for i in range(12)]
    rng = np.random.default_rng(seed)
    reservoir = None
    rows_seen = 0
    for chunk in pd.read_csv(path, usecols=[*features, "treatment", outcome], chunksize=chunksize):
        rows_seen += len(chunk)
        chunk["_key"] = rng.random(len(chunk))
        reservoir = chunk if reservoir is None else pd.concat((reservoir, chunk), ignore_index=True)
        if len(reservoir) > sample_size:
            reservoir = reservoir.nsmallest(sample_size, "_key").reset_index(drop=True)
    if reservoir is None or reservoir.empty:
        raise ValueError("Criteo sample is empty")
    frame = reservoir.nsmallest(min(sample_size, len(reservoir)), "_key").drop(columns="_key")
    treatment = frame["treatment"].astype(int).reset_index(drop=True)
    return DatasetBundle(
        "criteo", outcome, frame[features].reset_index(drop=True), treatment,
        _series(frame[outcome].astype(float), "outcome"),
        known_propensity=float(treatment.mean()), source_path=path,
        metadata={"source_sha256": file_sha256(path), "rows_seen": rows_seen, "randomized_source": True},
    ).validate()


def load_dataset(catalog: DatasetCatalog, name: str, variant: str, **kwargs) -> DatasetBundle:
    loaders = {
        "ihdp": load_ihdp,
        "acic_2018": load_acic_2018,
        "twins": load_twins,
        "hillstrom": load_hillstrom,
        "sandercock": load_sandercock,
        "criteo": load_criteo,
    }
    if name not in loaders:
        raise ValueError(f"unknown dataset {name!r}")
    return loaders[name](catalog, variant, **kwargs)


def list_variants(catalog: DatasetCatalog, name: str) -> list[str]:
    if name == "ihdp":
        return sorted(path.stem for path in (catalog.simulation_root / "ihdp_sims").glob("ihdp_sim_*.csv"))
    if name == "acic_2018":
        root = catalog.simulation_root / "acic_2018"
        return sorted(
            path.stem
            for path in root.glob("*.csv")
            if path.name != "x.csv"
            and not path.stem.endswith("_cf")
            and (root / f"{path.stem}_cf.csv").exists()
        )
    if name == "twins":
        return ["rct"]
    if name == "hillstrom":
        return ["visit", "conversion", "spend"]
    if name == "sandercock":
        return ["rxasp_dead_or_dependent_6mo", "rxasp_fdead", "rxasp_ddead", "rxasp_frecover"]
    if name == "criteo":
        return ["visit", "conversion"]
    raise ValueError(f"unknown dataset {name!r}")
