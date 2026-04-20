from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, ID_COL, TARGET


def load_data(data_dir: Path | str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train/test/sample submission files from the data directory."""
    base_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    train_df = pd.read_csv(base_dir / "train.csv")
    test_df = pd.read_csv(base_dir / "test.csv")
    sample_submission = pd.read_csv(base_dir / "sample_submission.csv")

    if TARGET in train_df.columns:
        train_df[TARGET] = train_df[TARGET].astype("int8")

    return train_df, test_df, sample_submission


def get_feature_lists(
    df: pd.DataFrame,
    target_col: str = TARGET,
    id_col: str = ID_COL,
) -> tuple[list[str], list[str], list[str]]:
    """Return feature, categorical, and numerical column names."""
    feature_cols = [col for col in df.columns if col not in {target_col, id_col}]
    categorical_cols = [
        col
        for col in feature_cols
        if pd.api.types.is_object_dtype(df[col])
        or pd.api.types.is_string_dtype(df[col])
        or isinstance(df[col].dtype, pd.CategoricalDtype)
    ]
    numeric_cols = [col for col in feature_cols if col not in categorical_cols]
    return feature_cols, categorical_cols, numeric_cols


def encode_categorical_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Encode categorical columns with shared integer codes across train and test."""
    train_encoded = train_df.copy()
    test_encoded = None if test_df is None else test_df.copy()

    for col in categorical_cols:
        series_list = [train_encoded[col]]
        if test_encoded is not None:
            series_list.append(test_encoded[col])
        combined = pd.concat(series_list, axis=0).astype("string")
        categories = pd.Index(combined.dropna().unique())
        dtype = pd.CategoricalDtype(categories=categories, ordered=False)

        train_encoded[col] = train_encoded[col].astype(dtype).cat.codes.astype("int32")
        if test_encoded is not None:
            test_encoded[col] = test_encoded[col].astype(dtype).cat.codes.astype("int32")

    return train_encoded, test_encoded
