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


def load_oof_predictions(model_name: str) -> pd.DataFrame:
    return pd.read_csv(OOF_DIR / f"{model_name}.csv")


def load_test_predictions(model_name: str) -> pd.DataFrame:
    return pd.read_csv(TEST_PRED_DIR / f"{model_name}.csv")

