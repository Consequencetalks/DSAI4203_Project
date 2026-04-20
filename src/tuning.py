from __future__ import annotations

from pathlib import Path

import optuna
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import LOG_DIR, SEED, TARGET
from src.data_utils import get_feature_lists
from src.feature_engineering import build_feature_set


def prepare_feature_bundle(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    feature_set: str = "raw",
) -> dict[str, object]:
    train_prepared, test_prepared, new_features = build_feature_set(
        train_df=train_df,
        test_df=test_df,
        feature_set=feature_set,
    )
    feature_cols, categorical_cols, numeric_cols = get_feature_lists(train_prepared)
    return {
        "train_df": train_prepared,
        "test_df": test_prepared,
        "feature_cols": feature_cols,
        "categorical_cols": categorical_cols,
        "numeric_cols": numeric_cols,
        "new_features": new_features,
    }


def stratified_sample_df(
    train_df: pd.DataFrame,
    target_col: str = TARGET,
    sample_size: int | None = None,
    seed: int = SEED,
) -> pd.DataFrame:
    if sample_size is None or sample_size >= len(train_df):
        return train_df.reset_index(drop=True).copy()

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=seed)
    sample_idx, _ = next(splitter.split(train_df, train_df[target_col]))
    return train_df.iloc[sample_idx].reset_index(drop=True)


def suggest_lgb_params(trial: optuna.trial.Trial, mode: str = "coarse") -> dict[str, float | int]:
    mode = mode.lower()

    if mode == "coarse":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.06, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 191, step=16),
            "min_child_samples": trial.suggest_int("min_child_samples", 50, 250, step=25),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0, step=0.05),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0, step=0.05),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0, step=0.5),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.2, step=0.02),
        }

    if mode == "fine":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.04, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 127, step=8),
            "min_child_samples": trial.suggest_int("min_child_samples", 50, 180, step=10),
            "subsample": trial.suggest_float("subsample", 0.75, 0.95, step=0.05),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.75, 0.95, step=0.05),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 3.0, step=0.25),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.1, step=0.01),
        }

    raise ValueError(f"Unsupported tuning mode: {mode}")


def create_optuna_study(
    study_name: str,
    storage_name: str,
    direction: str = "maximize",
    seed: int = SEED,
) -> optuna.study.Study:
    storage_path = Path(LOG_DIR) / storage_name
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0)
    return optuna.create_study(
        direction=direction,
        study_name=study_name,
        storage=f"sqlite:///{storage_path.as_posix()}",
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner,
    )


def study_trials_frame(study: optuna.study.Study) -> pd.DataFrame:
    if not study.trials:
        return pd.DataFrame()

    trials_df = study.trials_dataframe()
    useful_columns = [
        col
        for col in trials_df.columns
        if col in {"number", "value", "state", "datetime_start", "datetime_complete"}
        or col.startswith("params_")
    ]
    return trials_df[useful_columns].sort_values("value", ascending=False).reset_index(drop=True)

