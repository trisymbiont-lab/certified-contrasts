from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from .datasets import display_feature_names
from .types import DatasetBundle, FiveWaySplit, PreparedSplit


def _preprocessor(bundle: DatasetBundle, *, logic: bool) -> ColumnTransformer:
    categorical = bundle.x.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    numeric = [column for column in bundle.x if column not in categorical]
    scaler = MinMaxScaler(clip=True) if logic else StandardScaler()
    return ColumnTransformer(
        (
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), scaler), numeric),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                categorical,
            ),
        ),
        verbose_feature_names_out=False,
    )


def prepare_dataset(bundle: DatasetBundle, split: FiveWaySplit) -> PreparedSplit:
    """Fit preprocessing on the model-training partition only."""

    standard = _preprocessor(bundle, logic=False)
    logic = _preprocessor(bundle, logic=True)
    train = bundle.x.iloc[split.train]
    standard.fit(train)
    logic.fit(train)
    x_standard = np.asarray(standard.transform(bundle.x), dtype=np.float32)
    x_logic = np.asarray(logic.transform(bundle.x), dtype=np.float32)
    if not np.isfinite(x_standard).all() or not np.isfinite(x_logic).all():
        raise ValueError("preprocessing produced non-finite predictors")
    if np.any((x_logic < 0) | (x_logic > 1)):
        raise ValueError("logic preprocessing must lie in [0, 1]")
    encoded_names = tuple(str(value) for value in logic.get_feature_names_out())
    names = display_feature_names(bundle, encoded_names)
    return PreparedSplit(
        bundle=bundle,
        indices=split,
        x_standard=x_standard,
        x_logic=x_logic,
        feature_names=names,
        preprocessing_info={
            "fit_partition": "train",
            "numeric_scaler": "standard" ,
            "logic_scaler": "minmax_clip",
            "n_encoded_features": len(names),
            "encoded_feature_names": list(encoded_names),
            "display_feature_names": list(names),
        },
    )
