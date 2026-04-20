from __future__ import annotations

import pandas as pd


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.clip(lower=1)


def _apply_feature_block(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output["pulse_pressure"] = output["systolic_bp"] - output["diastolic_bp"]
    output["non_hdl_cholesterol"] = output["cholesterol_total"] - output["hdl_cholesterol"]
    output["triglycerides_to_hdl_ratio"] = _safe_divide(output["triglycerides"], output["hdl_cholesterol"])
    output["ldl_to_hdl_ratio"] = _safe_divide(output["ldl_cholesterol"], output["hdl_cholesterol"])
    output["age_bmi_interaction"] = output["age"] * output["bmi"]
    output["bmi_family_history"] = output["bmi"] * output["family_history_diabetes"]

    output["age_bin"] = pd.cut(
        output["age"],
        bins=[0, 30, 40, 50, 60, 120],
        labels=["<=30", "31-40", "41-50", "51-60", "60+"],
        include_lowest=True,
    ).astype("string")
    output["bmi_bin"] = pd.cut(
        output["bmi"],
        bins=[0, 18.5, 25, 30, 35, 100],
        labels=["underweight", "normal", "overweight", "obese_i", "obese_ii_plus"],
        include_lowest=True,
    ).astype("string")
    output["systolic_bp_bin"] = pd.cut(
        output["systolic_bp"],
        bins=[0, 120, 130, 140, 160, 300],
        labels=["normal", "elevated", "stage_1", "stage_2", "crisis"],
        include_lowest=True,
    ).astype("string")
    output["pulse_pressure_bin"] = pd.cut(
        output["pulse_pressure"],
        bins=[float("-inf"), 0, 40, 50, 60, 80, float("inf")],
        labels=["non_positive", "low", "borderline", "moderate", "high", "very_high"],
        include_lowest=True,
    ).astype("string")

    categorical_feature_block = ["age_bin", "bmi_bin", "systolic_bp_bin", "pulse_pressure_bin"]
    for col in categorical_feature_block:
        output[col] = output[col].fillna("missing").astype("string")
    return output


def add_engineered_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Apply the curated feature set used in notebook 04."""
    train_fe = _apply_feature_block(train_df)
    test_fe = _apply_feature_block(test_df)

    new_cols = [col for col in train_fe.columns if col not in train_df.columns]
    return train_fe, test_fe, new_cols


def build_feature_set(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    feature_set: str = "raw",
) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str]]:
    """Build a named feature set while keeping the calling code compact."""
    feature_set = feature_set.lower()

    if feature_set == "raw":
        train_out = train_df.copy()
        test_out = None if test_df is None else test_df.copy()
        return train_out, test_out, []

    if feature_set == "feature_v1":
        train_out = _apply_feature_block(train_df)
        test_out = None if test_df is None else _apply_feature_block(test_df)
        new_cols = [col for col in train_out.columns if col not in train_df.columns]
        return train_out, test_out, new_cols

    raise ValueError(f"Unsupported feature_set: {feature_set}")
