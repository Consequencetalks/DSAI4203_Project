from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ID_COL, LOG_DIR, OOF_DIR, SUBMISSION_DIR, TARGET, TEST_PRED_DIR


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def save_oof(model_name: str, ids, y_true, y_prob) -> Path:
    path = OOF_DIR / f"{model_name}.csv"
    pd.DataFrame({ID_COL: ids, "y_true": y_true, "y_prob": y_prob}).to_csv(path, index=False)
    return path


def save_test_pred(model_name: str, ids, y_prob) -> Path:
    path = TEST_PRED_DIR / f"{model_name}.csv"
    pd.DataFrame({ID_COL: ids, "y_prob": y_prob}).to_csv(path, index=False)
    return path


def save_submission(
    submission_name: str,
    sample_submission: pd.DataFrame,
    y_prob,
    target_col: str = TARGET,
) -> Path:
    path = SUBMISSION_DIR / f"{submission_name}.csv"
    submission = sample_submission.copy()
    submission[target_col] = y_prob
    submission.to_csv(path, index=False)
    return path


def append_experiment_log(
    stage: str,
    model_name: str,
    model_family: str,
    feature_set: str,
    fold_scores: list[float],
    mean_score: float,
    params: dict[str, Any],
) -> Path:
    path = LOG_DIR / "experiment_log.csv"
    row = pd.DataFrame(
        [
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "stage": stage,
                "model_name": model_name,
                "model_family": model_family,
                "feature_set": feature_set,
                "fold_scores": json.dumps(_to_jsonable(fold_scores)),
                "mean_score": mean_score,
                "params": json.dumps(_to_jsonable(params), sort_keys=True),
            }
        ]
    )

    if path.exists():
        existing = pd.read_csv(path)
        row = pd.concat([existing, row], ignore_index=True)

    row.to_csv(path, index=False)
    return path


def load_experiment_log() -> pd.DataFrame:
    path = LOG_DIR / "experiment_log.csv"
    if not path.exists():
        return pd.DataFrame(
            columns=[
                "timestamp_utc",
                "stage",
                "model_name",
                "model_family",
                "feature_set",
                "fold_scores",
                "mean_score",
                "params",
            ]
        )
    return pd.read_csv(path)


def parse_params_field(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return {}
    if isinstance(value, str):
        return json.loads(value)
    raise TypeError(f"Unsupported params field type: {type(value)!r}")


def deduplicate_experiment_log(log_df: pd.DataFrame) -> pd.DataFrame:
    if log_df.empty:
        return log_df.copy()

    dedup_cols = ["stage", "model_name", "model_family", "feature_set", "mean_score", "params"]
    return (
        log_df.drop_duplicates(subset=dedup_cols, keep="last")
        .sort_values(["mean_score", "timestamp_utc"], ascending=[False, False])
        .reset_index(drop=True)
    )


def get_best_experiment(
    model_family: str | None = None,
    feature_set: str | None = None,
    stage: str | None = None,
    model_name_prefix: str | None = None,
) -> pd.Series | None:
    log_df = deduplicate_experiment_log(load_experiment_log())

    if model_family is not None:
        log_df = log_df.loc[log_df["model_family"] == model_family]
    if feature_set is not None:
        log_df = log_df.loc[log_df["feature_set"] == feature_set]
    if stage is not None:
        log_df = log_df.loc[log_df["stage"] == stage]
    if model_name_prefix is not None:
        log_df = log_df.loc[log_df["model_name"].str.startswith(model_name_prefix)]

    if log_df.empty:
        return None

    best_row = log_df.iloc[0].copy()
    best_row["params_dict"] = parse_params_field(best_row["params"])
    return best_row


def load_oof_predictions(model_name: str) -> pd.DataFrame:
    return pd.read_csv(OOF_DIR / f"{model_name}.csv")


def load_test_predictions(model_name: str) -> pd.DataFrame:
    return pd.read_csv(TEST_PRED_DIR / f"{model_name}.csv")
