from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.io_utils import load_oof_predictions, load_test_predictions


def merge_prediction_frames(model_names: list[str], kind: str = "oof") -> pd.DataFrame:
    if not model_names:
        raise ValueError("model_names must not be empty")

    frames: list[pd.DataFrame] = []
    for model_name in model_names:
        source = load_oof_predictions(model_name) if kind == "oof" else load_test_predictions(model_name)
        renamed = source.rename(columns={"y_prob": model_name})
        if kind == "oof":
            frames.append(renamed[["id", "y_true", model_name]])
        else:
            frames.append(renamed[["id", model_name]])

    merged = frames[0].copy()
    merge_keys = ["id", "y_true"] if kind == "oof" else ["id"]
    for frame in frames[1:]:
        merged = merged.merge(frame, on=merge_keys, how="inner")
    return merged


def normalize_weights(weight_map: dict[str, float]) -> dict[str, float]:
    total_weight = sum(weight_map.values())
    if total_weight <= 0:
        raise ValueError("weight sum must be positive")
    return {model_name: weight / total_weight for model_name, weight in weight_map.items()}


def weighted_average(pred_df: pd.DataFrame, weight_map: dict[str, float]) -> np.ndarray:
    norm_weights = normalize_weights(weight_map)
    return sum(pred_df[col].to_numpy() * norm_weights[col] for col in pred_df.columns)


def evaluate_weighted_blend(
    y_true,
    pred_df: pd.DataFrame,
    weight_map: dict[str, float],
) -> float:
    return float(roc_auc_score(y_true, weighted_average(pred_df, weight_map)))


def _iter_weight_vectors(model_names: list[str], step: float) -> Iterator[dict[str, float]]:
    scaled_step = int(round(step * 100))
    total_units = 100

    def _recurse(index: int, remaining_units: int, current: list[int]) -> Iterator[dict[str, float]]:
        if index == len(model_names) - 1:
            if remaining_units % scaled_step == 0:
                yield {
                    model_names[i]: units / 100.0
                    for i, units in enumerate(current + [remaining_units])
                }
            return

        for units in range(0, remaining_units + 1, scaled_step):
            yield from _recurse(index + 1, remaining_units - units, current + [units])

    yield from _recurse(0, total_units, [])


def grid_search_weights(
    y_true,
    pred_df: pd.DataFrame,
    step: float = 0.05,
) -> tuple[dict[str, float], float]:
    if pred_df.shape[1] < 2:
        raise ValueError("Need at least two models for blending")

    model_names = list(pred_df.columns)
    best_weight_map: dict[str, float] | None = None
    best_score = -1.0

    for weight_map in _iter_weight_vectors(model_names, step=step):
        score = evaluate_weighted_blend(y_true, pred_df, weight_map)
        if score > best_score:
            best_score = score
            best_weight_map = weight_map

    if best_weight_map is None:
        raise RuntimeError("Weight search failed to produce any candidates")

    return best_weight_map, best_score
