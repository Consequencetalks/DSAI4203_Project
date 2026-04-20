from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.config import N_SPLITS, SEED, TARGET
from src.cv_utils import make_folds
from src.data_utils import encode_categorical_features
from src.metrics import auc_score


def _merge_params(defaults: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    merged = defaults.copy()
    if overrides:
        merged.update(overrides)
    return merged


def _print_fold_score(model_name: str, fold_id: int, score: float) -> None:
    print(f"[{model_name}] Fold {fold_id}: AUC = {score:.6f}")


def _prepare_xy(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    feature_cols: list[str],
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame | None, np.ndarray]:
    x_train = train_df[feature_cols].copy()
    x_test = None if test_df is None else test_df[feature_cols].copy()
    y = train_df[target_col].astype("int8").to_numpy()
    return x_train, x_test, y


def _prepare_catboost_inputs(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame | None,
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """CatBoost expects plain Python string/object values for categorical columns."""
    x_train_cb = x_train.copy()
    x_test_cb = None if x_test is None else x_test.copy()

    for col in categorical_cols:
        if col not in x_train_cb.columns:
            continue
        x_train_cb[col] = x_train_cb[col].astype("string").fillna("missing").astype(str)
        if x_test_cb is not None:
            x_test_cb[col] = x_test_cb[col].astype("string").fillna("missing").astype(str)

    return x_train_cb, x_test_cb


def run_catboost_cv(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    feature_cols: list[str],
    categorical_cols: list[str],
    target_col: str = TARGET,
    params: dict[str, Any] | None = None,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
    verbose_eval: int = 200,
    early_stopping_rounds: int = 200,
    model_name: str = "catboost",
) -> tuple[np.ndarray, np.ndarray, list[float], float]:
    x_train, x_test, y = _prepare_xy(train_df, test_df, feature_cols, target_col)
    x_train, x_test = _prepare_catboost_inputs(x_train, x_test, categorical_cols)
    splitter = make_folds(y=y, n_splits=n_splits, seed=seed)
    cat_feature_indices = [feature_cols.index(col) for col in categorical_cols if col in feature_cols]

    model_params = _merge_params(
        {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 5.0,
            "random_seed": seed,
            "thread_count": -1,
            "allow_writing_files": False,
        },
        params,
    )

    oof_pred = np.zeros(len(train_df), dtype=np.float32)
    test_pred = np.zeros(0 if test_df is None else len(test_df), dtype=np.float32)
    fold_scores: list[float] = []

    for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(x_train, y), start=1):
        x_fold_train = x_train.iloc[train_idx]
        x_fold_valid = x_train.iloc[valid_idx]
        y_fold_train = y[train_idx]
        y_fold_valid = y[valid_idx]

        model = CatBoostClassifier(**model_params)
        model.fit(
            x_fold_train,
            y_fold_train,
            eval_set=(x_fold_valid, y_fold_valid),
            cat_features=cat_feature_indices,
            use_best_model=True,
            verbose=verbose_eval,
            early_stopping_rounds=early_stopping_rounds,
        )

        valid_pred = model.predict_proba(x_fold_valid)[:, 1]
        oof_pred[valid_idx] = valid_pred
        if x_test is not None:
            test_pred += model.predict_proba(x_test)[:, 1] / n_splits

        score = auc_score(y_fold_valid, valid_pred)
        fold_scores.append(score)
        _print_fold_score(model_name, fold_id, score)

    mean_score = auc_score(y, oof_pred)
    print(f"[{model_name}] OOF AUC = {mean_score:.6f}")
    return oof_pred, test_pred, fold_scores, mean_score


def run_lgb_cv(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    feature_cols: list[str],
    categorical_cols: list[str],
    target_col: str = TARGET,
    params: dict[str, Any] | None = None,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
    verbose_eval: int = 200,
    early_stopping_rounds: int = 200,
    model_name: str = "lightgbm",
) -> tuple[np.ndarray, np.ndarray, list[float], float]:
    x_train_raw, x_test_raw, y = _prepare_xy(train_df, test_df, feature_cols, target_col)
    x_train, x_test = encode_categorical_features(x_train_raw, x_test_raw, categorical_cols)
    splitter = make_folds(y=y, n_splits=n_splits, seed=seed)

    model_params = _merge_params(
        {
            "objective": "binary",
            "metric": "auc",
            "n_estimators": 5000,
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_child_samples": 100,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "random_state": seed,
            "n_jobs": -1,
        },
        params,
    )

    oof_pred = np.zeros(len(train_df), dtype=np.float32)
    test_pred = np.zeros(0 if test_df is None else len(test_df), dtype=np.float32)
    fold_scores: list[float] = []

    for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(x_train, y), start=1):
        x_fold_train = x_train.iloc[train_idx]
        x_fold_valid = x_train.iloc[valid_idx]
        y_fold_train = y[train_idx]
        y_fold_valid = y[valid_idx]

        callbacks: list[Any] = [lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)]
        if verbose_eval:
            callbacks.append(lgb.log_evaluation(period=verbose_eval))

        model = LGBMClassifier(**model_params)
        model.fit(
            x_fold_train,
            y_fold_train,
            eval_set=[(x_fold_valid, y_fold_valid)],
            eval_metric="auc",
            categorical_feature=[col for col in categorical_cols if col in feature_cols],
            callbacks=callbacks,
        )

        valid_pred = model.predict_proba(x_fold_valid)[:, 1]
        oof_pred[valid_idx] = valid_pred
        if x_test is not None:
            test_pred += model.predict_proba(x_test)[:, 1] / n_splits

        score = auc_score(y_fold_valid, valid_pred)
        fold_scores.append(score)
        _print_fold_score(model_name, fold_id, score)

    mean_score = auc_score(y, oof_pred)
    print(f"[{model_name}] OOF AUC = {mean_score:.6f}")
    return oof_pred, test_pred, fold_scores, mean_score



def run_xgb_cv(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    feature_cols: list[str],
    categorical_cols: list[str],
    target_col: str = TARGET,
    params: dict[str, Any] | None = None,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
    verbose_eval: int = 200,
    early_stopping_rounds: int = 200,
    model_name: str = "xgboost",
) -> tuple[np.ndarray, np.ndarray, list[float], float]:
    x_train_raw, x_test_raw, y = _prepare_xy(train_df, test_df, feature_cols, target_col)
    x_train, x_test = encode_categorical_features(x_train_raw, x_test_raw, categorical_cols)
    splitter = make_folds(y=y, n_splits=n_splits, seed=seed)

    model_params = _merge_params(
        {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "n_estimators": 4000,
            "learning_rate": 0.03,
            "max_depth": 6,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": -1,
            "early_stopping_rounds": early_stopping_rounds,
        },
        params,
    )

    oof_pred = np.zeros(len(train_df), dtype=np.float32)
    test_pred = np.zeros(0 if test_df is None else len(test_df), dtype=np.float32)
    fold_scores: list[float] = []

    for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(x_train, y), start=1):
        x_fold_train = x_train.iloc[train_idx]
        x_fold_valid = x_train.iloc[valid_idx]
        y_fold_train = y[train_idx]
        y_fold_valid = y[valid_idx]

        model = XGBClassifier(**model_params)
        model.fit(
            x_fold_train,
            y_fold_train,
            eval_set=[(x_fold_valid, y_fold_valid)],
            verbose=verbose_eval,
        )

        valid_pred = model.predict_proba(x_fold_valid)[:, 1]
        oof_pred[valid_idx] = valid_pred
        if x_test is not None:
            test_pred += model.predict_proba(x_test)[:, 1] / n_splits

        score = auc_score(y_fold_valid, valid_pred)
        fold_scores.append(score)
        _print_fold_score(model_name, fold_id, score)

    mean_score = auc_score(y, oof_pred)
    print(f"[{model_name}] OOF AUC = {mean_score:.6f}")
    return oof_pred, test_pred, fold_scores, mean_score
