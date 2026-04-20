from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)


def write_notebook(file_name: str, cells: list) -> None:
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = cells
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    }
    nbf.write(notebook, NOTEBOOK_DIR / file_name)


def md_cell(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code_cell(text: str):
    return nbf.v4.new_code_cell(text.strip())


COMMON_SETUP = """
from pathlib import Path
import sys

REPO_ROOT = Path.cwd()
if not (REPO_ROOT / "src").exists():
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

try:
    from IPython import get_ipython
    ip = get_ipython()
    if ip is not None:
        ip.run_line_magic("load_ext", "autoreload")
        ip.run_line_magic("autoreload", "2")
except Exception:
    pass
"""


def build_eda_notebook() -> None:
    cells = [
        md_cell(
            """
            # 01 EDA And CV Setup

            目标：
            - 读取比赛数据并确认字段类型。
            - 检查目标分布、类别基数和 train/test 漂移。
            - 固定后续所有实验使用的 `StratifiedKFold` 方案。

            预计总耗时：`3-8 分钟`
            """
        ),
        code_cell(
            COMMON_SETUP
            + """
import numpy as np
import pandas as pd

from src.config import ID_COL, N_SPLITS, TARGET
from src.cv_utils import make_folds
from src.data_utils import get_feature_lists, load_data
"""
        ),
        code_cell(
            """
train_df, test_df, sample_submission = load_data()
feature_cols, categorical_cols, numeric_cols = get_feature_lists(train_df)

print(f"train shape: {train_df.shape}")
print(f"test shape: {test_df.shape}")
print(f"sample_submission shape: {sample_submission.shape}")
print(f"feature count: {len(feature_cols)}")
print(f"categorical features: {categorical_cols}")
print(f"numeric feature count: {len(numeric_cols)}")
"""
        ),
        code_cell(
            """
target_summary = pd.DataFrame(
    {
        "positive_rate": [train_df[TARGET].mean()],
        "positive_count": [int(train_df[TARGET].sum())],
        "negative_count": [int((1 - train_df[TARGET]).sum())],
    }
)
display(target_summary)

cardinality_df = pd.DataFrame(
    {
        "column": categorical_cols,
        "n_unique": [train_df[col].nunique(dropna=False) for col in categorical_cols],
    }
).sort_values("n_unique", ascending=False)
display(cardinality_df)

display(train_df[feature_cols].head())
"""
        ),
        code_cell(
            """
numeric_drift = (
    pd.DataFrame(
        {
            "train_mean": train_df[numeric_cols].mean(),
            "test_mean": test_df[numeric_cols].mean(),
        }
    )
    .assign(abs_mean_gap=lambda df: (df["train_mean"] - df["test_mean"]).abs())
    .sort_values("abs_mean_gap", ascending=False)
)
display(numeric_drift.head(10))

categorical_drift_rows = []
for col in categorical_cols:
    train_dist = train_df[col].value_counts(normalize=True, dropna=False)
    test_dist = test_df[col].value_counts(normalize=True, dropna=False)
    all_levels = train_dist.index.union(test_dist.index)
    drift = (
        train_dist.reindex(all_levels, fill_value=0)
        .sub(test_dist.reindex(all_levels, fill_value=0))
        .abs()
        .sum()
        / 2
    )
    categorical_drift_rows.append({"column": col, "total_variation_distance": drift})

categorical_drift = pd.DataFrame(categorical_drift_rows).sort_values(
    "total_variation_distance", ascending=False
)
display(categorical_drift)
"""
        ),
        code_cell(
            """
y = train_df[TARGET].to_numpy()
splitter = make_folds(y)

fold_rows = []
for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(train_df[feature_cols], y), start=1):
    fold_rows.append(
        {
            "fold": fold_id,
            "train_rows": len(train_idx),
            "valid_rows": len(valid_idx),
            "train_positive_rate": y[train_idx].mean(),
            "valid_positive_rate": y[valid_idx].mean(),
        }
    )

fold_summary = pd.DataFrame(fold_rows)
display(fold_summary)
"""
        ),
    ]
    write_notebook("01_eda_and_cv_setup.ipynb", cells)


def build_catboost_notebook() -> None:
    cells = [
        md_cell(
            """
            # 02 CatBoost Baseline

            目标：
            - 用原始特征跑 5-fold CatBoost baseline。
            - 保存 OOF 概率、test 概率和实验日志。

            预计总耗时：`20-40 分钟`
            """
        ),
        code_cell(
            COMMON_SETUP
            + """
import pandas as pd

from src.config import ID_COL, TARGET
from src.data_utils import get_feature_lists, load_data
from src.io_utils import append_experiment_log, load_experiment_log, save_oof, save_test_pred
from src.trainers import run_catboost_cv
"""
        ),
        code_cell(
            """
train_df, test_df, _ = load_data()
feature_cols, categorical_cols, numeric_cols = get_feature_lists(train_df)

print(f"Using {len(feature_cols)} raw features.")
print(f"Categorical columns: {categorical_cols}")
"""
        ),
        code_cell(
            """
# Expected runtime: 20-40 minutes on 16 CPU threads.
CATBOOST_PARAMS = {
    "iterations": 3000,
    "learning_rate": 0.03,
    "depth": 6,
    "l2_leaf_reg": 5.0,
}

oof_pred, test_pred, fold_scores, mean_score = run_catboost_cv(
    train_df=train_df,
    test_df=test_df,
    feature_cols=feature_cols,
    categorical_cols=categorical_cols,
    target_col=TARGET,
    params=CATBOOST_PARAMS,
    model_name="catboost_baseline",
)

summary_df = pd.DataFrame(
    {"fold": list(range(1, len(fold_scores) + 1)), "fold_auc": fold_scores}
)
display(summary_df)
print(f"CatBoost OOF AUC: {mean_score:.6f}")

save_oof("catboost_baseline", train_df[ID_COL], train_df[TARGET], oof_pred)
save_test_pred("catboost_baseline", test_df[ID_COL], test_pred)
append_experiment_log(
    stage="baseline",
    model_name="catboost_baseline",
    model_family="catboost",
    feature_set="raw",
    fold_scores=fold_scores,
    mean_score=mean_score,
    params=CATBOOST_PARAMS,
)
"""
        ),
        code_cell(
            """
experiment_log = load_experiment_log().sort_values("mean_score", ascending=False)
display(experiment_log.tail(5))
"""
        ),
    ]
    write_notebook("02_catboost_baseline.ipynb", cells)


def build_lgb_xgb_notebook() -> None:
    cells = [
        md_cell(
            """
            # 03 LightGBM And XGBoost Baseline

            目标：
            - 在同一套 CV 下跑 `LightGBM` 和 `XGBoost` baseline。
            - 保存 OOF、test 概率和实验日志，方便后续直接做模型比较。

            预计总耗时：`25-50 分钟`
            """
        ),
        code_cell(
            COMMON_SETUP
            + """
import pandas as pd

from src.config import ID_COL, TARGET
from src.data_utils import get_feature_lists, load_data
from src.io_utils import append_experiment_log, load_experiment_log, save_oof, save_test_pred
from src.trainers import run_lgb_cv, run_xgb_cv
"""
        ),
        code_cell(
            """
train_df, test_df, _ = load_data()
feature_cols, categorical_cols, numeric_cols = get_feature_lists(train_df)

print(f"Using {len(feature_cols)} raw features.")
print(f"Categorical columns: {categorical_cols}")
"""
        ),
        code_cell(
            """
# Expected runtime: 8-20 minutes on 16 CPU threads.
LGB_PARAMS = {
    "n_estimators": 5000,
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_child_samples": 100,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
}

lgb_oof, lgb_test, lgb_fold_scores, lgb_mean_score = run_lgb_cv(
    train_df=train_df,
    test_df=test_df,
    feature_cols=feature_cols,
    categorical_cols=categorical_cols,
    target_col=TARGET,
    params=LGB_PARAMS,
    model_name="lightgbm_baseline",
)

save_oof("lightgbm_baseline", train_df[ID_COL], train_df[TARGET], lgb_oof)
save_test_pred("lightgbm_baseline", test_df[ID_COL], lgb_test)
append_experiment_log(
    stage="baseline",
    model_name="lightgbm_baseline",
    model_family="lightgbm",
    feature_set="raw",
    fold_scores=lgb_fold_scores,
    mean_score=lgb_mean_score,
    params=LGB_PARAMS,
)
"""
        ),
        code_cell(
            """
# Expected runtime: 15-35 minutes on 16 CPU threads.
XGB_PARAMS = {
    "n_estimators": 4000,
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
}

xgb_oof, xgb_test, xgb_fold_scores, xgb_mean_score = run_xgb_cv(
    train_df=train_df,
    test_df=test_df,
    feature_cols=feature_cols,
    categorical_cols=categorical_cols,
    target_col=TARGET,
    params=XGB_PARAMS,
    model_name="xgboost_baseline",
)

save_oof("xgboost_baseline", train_df[ID_COL], train_df[TARGET], xgb_oof)
save_test_pred("xgboost_baseline", test_df[ID_COL], xgb_test)
append_experiment_log(
    stage="baseline",
    model_name="xgboost_baseline",
    model_family="xgboost",
    feature_set="raw",
    fold_scores=xgb_fold_scores,
    mean_score=xgb_mean_score,
    params=XGB_PARAMS,
)
"""
        ),
        code_cell(
            """
comparison_df = pd.DataFrame(
    [
        {"model": "lightgbm_baseline", "oof_auc": lgb_mean_score},
        {"model": "xgboost_baseline", "oof_auc": xgb_mean_score},
    ]
).sort_values("oof_auc", ascending=False)
display(comparison_df)

display(load_experiment_log().sort_values("mean_score", ascending=False))
"""
        ),
    ]
    write_notebook("03_lgb_xgb_baseline.ipynb", cells)


def build_feature_notebook() -> None:
    cells = [
        md_cell(
            """
            # 04 Feature Engineering

            目标：
            - 增加一组少量但高价值的医学合理特征。
            - 分别独立运行 `CatBoost`、`LightGBM`、`XGBoost` 的 feature_v1 版本。
            - 支持只补跑某一个模型，不重复跑其他模型。

            预计总耗时：`30-60 分钟`
            """
        ),
        code_cell(
            COMMON_SETUP
            + """
import importlib
import inspect
import pandas as pd

import src.config as config
import src.data_utils as data_utils
import src.feature_engineering as feature_engineering
import src.io_utils as io_utils
import src.trainers as trainers

for module in [config, data_utils, feature_engineering, io_utils, trainers]:
    importlib.reload(module)

ID_COL = config.ID_COL
TARGET = config.TARGET

print("Using trainers from:", inspect.getsourcefile(trainers.run_catboost_cv))
print("run_catboost_cv starts at line:", inspect.getsourcelines(trainers.run_catboost_cv)[1])
print("Autoreload + explicit importlib.reload completed.")
"""
        ),
        code_cell(
            """
train_df, test_df, _ = data_utils.load_data()
train_fe, test_fe, new_features = feature_engineering.add_engineered_features(train_df, test_df)
feature_cols, categorical_cols, numeric_cols = data_utils.get_feature_lists(train_fe)

print(f"Added {len(new_features)} engineered features:")
print(new_features)
print(f"Feature count after engineering: {len(feature_cols)}")

for col in categorical_cols:
    train_na = int(train_fe[col].isna().sum())
    test_na = int(test_fe[col].isna().sum())
    print(f"{col}: train_na={train_na}, test_na={test_na}, dtype={train_fe[col].dtype}")
"""
        ),
        code_cell(
            """
TRAINING_PLAN = {
    "catboost": {
        "runner": trainers.run_catboost_cv,
        "params": {"iterations": 3000, "learning_rate": 0.03, "depth": 6, "l2_leaf_reg": 5.0},
        "estimated_runtime": "20-40 minutes",
    },
    "lightgbm": {
        "runner": trainers.run_lgb_cv,
        "params": {
            "n_estimators": 5000,
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_child_samples": 100,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        "estimated_runtime": "10-20 minutes",
    },
    "xgboost": {
        "runner": trainers.run_xgb_cv,
        "params": {
            "n_estimators": 4000,
            "learning_rate": 0.03,
            "max_depth": 6,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        "estimated_runtime": "15-35 minutes",
    },
}

experiment_log = io_utils.load_experiment_log().sort_values("mean_score", ascending=False)
display(experiment_log)

def run_feature_model(family: str, skip_if_exists: bool = True):
    model_name = f"{family}_feature_v1"
    runner = TRAINING_PLAN[family]["runner"]
    params = TRAINING_PLAN[family]["params"]
    oof_path = config.OOF_DIR / f"{model_name}.csv"
    test_path = config.TEST_PRED_DIR / f"{model_name}.csv"

    print(f"Running {model_name}. Expected runtime: {TRAINING_PLAN[family]['estimated_runtime']}")

    if skip_if_exists and oof_path.exists() and test_path.exists():
        print(f"Skipping {model_name}: existing prediction files found.")
        return {"model_name": model_name, "status": "skipped_existing"}

    oof_pred, test_pred, fold_scores, mean_score = runner(
        train_df=train_fe,
        test_df=test_fe,
        feature_cols=feature_cols,
        categorical_cols=categorical_cols,
        target_col=TARGET,
        params=params,
        model_name=model_name,
    )

    io_utils.save_oof(model_name, train_fe[ID_COL], train_fe[TARGET], oof_pred)
    io_utils.save_test_pred(model_name, test_fe[ID_COL], test_pred)
    io_utils.append_experiment_log(
        stage="feature_engineering",
        model_name=model_name,
        model_family=family,
        feature_set="feature_v1",
        fold_scores=fold_scores,
        mean_score=mean_score,
        params=params,
    )

    result = {"model_name": model_name, "oof_auc": mean_score, "fold_scores": fold_scores}
    display(pd.DataFrame([result]))
    return result

"""
        ),
        code_cell(
            """
# Expected runtime: 20-40 minutes on 16 CPU threads.
catboost_result = run_feature_model("catboost", skip_if_exists=False)
"""
        ),
        code_cell(
            """
# Expected runtime: 10-20 minutes on 16 CPU threads.
lightgbm_result = run_feature_model("lightgbm", skip_if_exists=True)
"""
        ),
        code_cell(
            """
# Expected runtime: 15-35 minutes on 16 CPU threads.
xgboost_result = run_feature_model("xgboost", skip_if_exists=True)
"""
        ),
        code_cell(
            """
comparison_log = io_utils.load_experiment_log().sort_values("mean_score", ascending=False)
display(comparison_log)
"""
        ),
    ]
    write_notebook("04_feature_engineering.ipynb", cells)


def build_ensemble_notebook() -> None:
    cells = [
        md_cell(
            """
            # 05 Ensemble And Submission

            目标：
            - 读取每个模型最好的 OOF/test 概率。
            - 先做相关性分析，再做加权平均和小范围权重扫描。
            - 只有 blend OOF 不低于最佳单模时才保存 submission。

            预计总耗时：`2-10 分钟`
            """
        ),
        code_cell(
            COMMON_SETUP
            + """
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import TARGET
from src.data_utils import load_data
from src.io_utils import (
    load_experiment_log,
    load_oof_predictions,
    load_test_predictions,
    save_submission,
)
"""
        ),
        code_cell(
            """
_, _, sample_submission = load_data()
experiment_log = load_experiment_log()

if experiment_log.empty:
    raise ValueError("No experiment log found. Run at least the baseline notebooks first.")

best_models = (
    experiment_log.sort_values("mean_score", ascending=False)
    .drop_duplicates("model_family")
    .head(3)
    .reset_index(drop=True)
)
display(best_models)
"""
        ),
        code_cell(
            """
oof_frames = []
test_frames = []

for _, row in best_models.iterrows():
    model_name = row["model_name"]
    family = row["model_family"]

    oof_frame = load_oof_predictions(model_name).rename(columns={"y_prob": family})
    test_frame = load_test_predictions(model_name).rename(columns={"y_prob": family})

    oof_frames.append(oof_frame[[\"id\", \"y_true\", family]])
    test_frames.append(test_frame[[\"id\", family]])

oof_blend = oof_frames[0].copy()
for frame in oof_frames[1:]:
    oof_blend = oof_blend.merge(frame, on=["id", "y_true"], how="inner")

test_blend = test_frames[0].copy()
for frame in test_frames[1:]:
    test_blend = test_blend.merge(frame, on=["id"], how="inner")

model_columns = [col for col in oof_blend.columns if col not in {"id", "y_true"}]
display(oof_blend[model_columns].corr())
"""
        ),
        code_cell(
            """
# Expected runtime: 2-10 minutes.
default_weight_map = {"catboost": 0.45, "lightgbm": 0.30, "xgboost": 0.25}

weights = np.array([default_weight_map.get(col, 1.0 / len(model_columns)) for col in model_columns], dtype=float)
weights = weights / weights.sum()

default_blend = (oof_blend[model_columns] * weights).sum(axis=1)
default_score = roc_auc_score(oof_blend["y_true"], default_blend)
best_single_score = float(best_models["mean_score"].max())

print("Default weight order:", dict(zip(model_columns, weights)))
print(f"Default blend AUC: {default_score:.6f}")
print(f"Best single-model AUC: {best_single_score:.6f}")

candidate_values = np.arange(0.0, 1.05, 0.05)
best_score = -1.0
best_weight_vector = None

if len(model_columns) == 2:
    for w0 in candidate_values:
        trial_weights = np.array([w0, 1.0 - w0])
        trial_pred = (oof_blend[model_columns] * trial_weights).sum(axis=1)
        trial_score = roc_auc_score(oof_blend["y_true"], trial_pred)
        if trial_score > best_score:
            best_score = trial_score
            best_weight_vector = trial_weights
elif len(model_columns) == 3:
    for w0 in candidate_values:
        for w1 in candidate_values:
            w2 = 1.0 - w0 - w1
            if w2 < 0 or w2 > 1:
                continue
            trial_weights = np.array([w0, w1, w2])
            trial_pred = (oof_blend[model_columns] * trial_weights).sum(axis=1)
            trial_score = roc_auc_score(oof_blend["y_true"], trial_pred)
            if trial_score > best_score:
                best_score = trial_score
                best_weight_vector = trial_weights
else:
    raise ValueError("This notebook expects 2 or 3 candidate model families.")

print("Best weight order:", dict(zip(model_columns, best_weight_vector)))
print(f"Best blend AUC: {best_score:.6f}")

if best_score < best_single_score:
    raise ValueError("Blend did not beat the best single model. Review candidate models before submitting.")
"""
        ),
        code_cell(
            """
final_test_pred = (test_blend[model_columns] * best_weight_vector).sum(axis=1)
submission_path = save_submission("blend_best_auc", sample_submission, final_test_pred)
print(f"Saved submission to: {submission_path}")
"""
        ),
    ]
    write_notebook("05_ensemble_and_submission.ipynb", cells)


def build_lgb_tuning_notebook() -> None:
    cells = [
        md_cell(
            """
            # 06 LightGBM Tuning

            Goals:
            - Tune the strongest single model first: `LightGBM`.
            - Run a resumable Optuna study on a stratified sample.
            - Refit the best params on the full training set and save OOF/test probabilities.

            Recommended order:
            1. Run a coarse search on `raw` features.
            2. Inspect the top trials.
            3. Refit the best trial on full 5-fold CV.

            Expected runtime:
            - Coarse search, 20 trials, 300k rows, 3-fold: `40-90 minutes`
            - Full refit, 5-fold: `10-25 minutes`
            """
        ),
        code_cell(
            COMMON_SETUP
            + """
import importlib
import inspect
import optuna
import pandas as pd

import src.config as config
import src.data_utils as data_utils
import src.io_utils as io_utils
import src.trainers as trainers
import src.tuning as tuning

for module in [config, data_utils, io_utils, trainers, tuning]:
    importlib.reload(module)

SEED = config.SEED
TARGET = config.TARGET

print("Using trainers from:", inspect.getsourcefile(trainers.run_lgb_cv))
print("Using tuning from:", inspect.getsourcefile(tuning.prepare_feature_bundle))
"""
        ),
        code_cell(
            """
FEATURE_SET_NAME = "raw"
SEARCH_MODE = "coarse"
TUNE_SAMPLE_SIZE = 300_000
TUNE_N_SPLITS = 3
FULL_N_SPLITS = 5
N_TRIALS = 20
EARLY_STOPPING_ROUNDS = 200
STUDY_NAME = f"lightgbm_{FEATURE_SET_NAME}_{SEARCH_MODE}"
STORAGE_NAME = f"{STUDY_NAME}.sqlite3"

train_df, test_df, _ = data_utils.load_data()

baseline_row = io_utils.get_best_experiment(model_family="lightgbm", feature_set=FEATURE_SET_NAME)
if baseline_row is not None:
    display(pd.DataFrame([baseline_row.drop(labels=["params_dict"])]))
    print("Baseline params:", baseline_row["params_dict"])
"""
        ),
        code_cell(
            """
tune_train_df = tuning.stratified_sample_df(
    train_df=train_df,
    target_col=TARGET,
    sample_size=TUNE_SAMPLE_SIZE,
    seed=SEED,
)

tune_bundle = tuning.prepare_feature_bundle(
    train_df=tune_train_df,
    test_df=None,
    feature_set=FEATURE_SET_NAME,
)
full_bundle = tuning.prepare_feature_bundle(
    train_df=train_df,
    test_df=test_df,
    feature_set=FEATURE_SET_NAME,
)

print("Tune rows:", len(tune_bundle["train_df"]))
print("Full rows:", len(full_bundle["train_df"]))
print("Feature count:", len(full_bundle["feature_cols"]))
print("Categorical columns:", full_bundle["categorical_cols"])
"""
        ),
        code_cell(
            """
# Expected runtime: 40-90 minutes for the default settings.
study = tuning.create_optuna_study(
    study_name=STUDY_NAME,
    storage_name=STORAGE_NAME,
    direction="maximize",
    seed=SEED,
)

def objective(trial: optuna.trial.Trial) -> float:
    trial_params = tuning.suggest_lgb_params(trial, mode=SEARCH_MODE)
    _, _, fold_scores, mean_score = trainers.run_lgb_cv(
        train_df=tune_bundle["train_df"],
        test_df=None,
        feature_cols=tune_bundle["feature_cols"],
        categorical_cols=tune_bundle["categorical_cols"],
        target_col=TARGET,
        params=trial_params,
        n_splits=TUNE_N_SPLITS,
        seed=SEED,
        verbose_eval=0,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        model_name=f"lightgbm_optuna_trial_{trial.number}",
    )
    trial.set_user_attr("fold_scores", fold_scores)
    return mean_score

study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

trials_df = tuning.study_trials_frame(study)
display(trials_df.head(10))
print("Best trial:", study.best_trial.number)
print("Best sample CV AUC:", round(study.best_value, 9))
print("Best params:", study.best_trial.params)
"""
        ),
        code_cell(
            """
# Expected runtime: 10-25 minutes on full 5-fold CV.
best_params = dict(study.best_trial.params)
model_name = f"lightgbm_tuned_{FEATURE_SET_NAME}_{SEARCH_MODE}"

oof_pred, test_pred, fold_scores, mean_score = trainers.run_lgb_cv(
    train_df=full_bundle["train_df"],
    test_df=full_bundle["test_df"],
    feature_cols=full_bundle["feature_cols"],
    categorical_cols=full_bundle["categorical_cols"],
    target_col=TARGET,
    params=best_params,
    n_splits=FULL_N_SPLITS,
    seed=SEED,
    verbose_eval=200,
    early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    model_name=model_name,
)

io_utils.save_oof(model_name, full_bundle["train_df"][config.ID_COL], full_bundle["train_df"][TARGET], oof_pred)
io_utils.save_test_pred(model_name, full_bundle["test_df"][config.ID_COL], test_pred)
io_utils.append_experiment_log(
    stage="tuning_full",
    model_name=model_name,
    model_family="lightgbm",
    feature_set=FEATURE_SET_NAME,
    fold_scores=fold_scores,
    mean_score=mean_score,
    params=best_params,
)

comparison_rows = []
if baseline_row is not None:
    comparison_rows.append(
        {"model_name": baseline_row["model_name"], "oof_auc": baseline_row["mean_score"]}
    )
comparison_rows.append({"model_name": model_name, "oof_auc": mean_score})
display(pd.DataFrame(comparison_rows).sort_values("oof_auc", ascending=False))
"""
        ),
    ]
    write_notebook("06_lgb_tuning.ipynb", cells)


def build_seed_blend_notebook() -> None:
    cells = [
        md_cell(
            """
            # 07 Seed Ensemble And Stronger Blend

            Goals:
            - Train multiple seeds for the strongest model family.
            - Keep every seed run as its own OOF/test file.
            - Blend the strongest LightGBM, CatBoost, and XGBoost variants with a small grid search.

            Recommended order:
            1. Run the LightGBM seed cell.
            2. Optionally run the CatBoost seed cell.
            3. Blend the best candidates and save a stronger submission.

            Expected runtime:
            - 3 LightGBM seeds: `25-60 minutes`
            - 2 CatBoost seeds: `40-90 minutes`
            - Blend search and submission: `3-8 minutes`
            """
        ),
        code_cell(
            COMMON_SETUP
            + """
import importlib
import pandas as pd

import src.blend_utils as blend_utils
import src.config as config
import src.data_utils as data_utils
import src.io_utils as io_utils
import src.trainers as trainers
import src.tuning as tuning

for module in [blend_utils, config, data_utils, io_utils, trainers, tuning]:
    importlib.reload(module)

TARGET = config.TARGET
"""
        ),
        code_cell(
            """
FEATURE_SET_NAME = "raw"
LIGHTGBM_SEEDS = [42, 2024, 3407]
CATBOOST_SEEDS = [42, 2024]
BLEND_GRID_STEP = 0.05

train_df, test_df, sample_submission = data_utils.load_data()
feature_bundle = tuning.prepare_feature_bundle(
    train_df=train_df,
    test_df=test_df,
    feature_set=FEATURE_SET_NAME,
)

best_lgb_row = io_utils.get_best_experiment(model_family="lightgbm", feature_set=FEATURE_SET_NAME)
best_cat_row = io_utils.get_best_experiment(model_family="catboost", feature_set=FEATURE_SET_NAME)
best_xgb_row = io_utils.get_best_experiment(model_family="xgboost", feature_set=FEATURE_SET_NAME)

if best_lgb_row is None or best_cat_row is None or best_xgb_row is None:
    raise ValueError("Need at least one saved experiment for each family before seed blending.")

display(
    pd.DataFrame(
        [
            best_lgb_row.drop(labels=["params_dict"]),
            best_cat_row.drop(labels=["params_dict"]),
            best_xgb_row.drop(labels=["params_dict"]),
        ]
    )
)
"""
        ),
        code_cell(
            """
TRAINER_MAP = {
    "lightgbm": trainers.run_lgb_cv,
    "catboost": trainers.run_catboost_cv,
    "xgboost": trainers.run_xgb_cv,
}

def run_seed_family(family: str, seeds: list[int], base_params: dict, force: bool = False) -> pd.DataFrame:
    runner = TRAINER_MAP[family]
    results = []

    for seed in seeds:
        model_name = f"{family}_{FEATURE_SET_NAME}_seed{seed}"
        oof_path = config.OOF_DIR / f"{model_name}.csv"
        test_path = config.TEST_PRED_DIR / f"{model_name}.csv"

        if not force and oof_path.exists() and test_path.exists():
            print(f"Skipping {model_name}: existing files found.")
            logged_row = io_utils.get_best_experiment(model_name_prefix=model_name)
            if logged_row is not None:
                results.append(
                    {
                        "model_name": model_name,
                        "seed": seed,
                        "oof_auc": logged_row["mean_score"],
                        "status": "existing",
                    }
                )
            continue

        params = dict(base_params)
        if family == "lightgbm":
            params["random_state"] = seed
        elif family == "catboost":
            params["random_seed"] = seed
        else:
            params["random_state"] = seed

        oof_pred, test_pred, fold_scores, mean_score = runner(
            train_df=feature_bundle["train_df"],
            test_df=feature_bundle["test_df"],
            feature_cols=feature_bundle["feature_cols"],
            categorical_cols=feature_bundle["categorical_cols"],
            target_col=TARGET,
            params=params,
            model_name=model_name,
        )

        io_utils.save_oof(model_name, feature_bundle["train_df"][config.ID_COL], feature_bundle["train_df"][TARGET], oof_pred)
        io_utils.save_test_pred(model_name, feature_bundle["test_df"][config.ID_COL], test_pred)
        io_utils.append_experiment_log(
            stage="seed_ensemble",
            model_name=model_name,
            model_family=family,
            feature_set=FEATURE_SET_NAME,
            fold_scores=fold_scores,
            mean_score=mean_score,
            params=params,
        )
        results.append({"model_name": model_name, "seed": seed, "oof_auc": mean_score, "status": "trained"})

    return pd.DataFrame(results).sort_values("oof_auc", ascending=False)
"""
        ),
        code_cell(
            """
# Expected runtime: 25-60 minutes for 3 LightGBM seeds.
lightgbm_seed_results = run_seed_family(
    family="lightgbm",
    seeds=LIGHTGBM_SEEDS,
    base_params=best_lgb_row["params_dict"],
    force=False,
)
display(lightgbm_seed_results)
"""
        ),
        code_cell(
            """
# Expected runtime: 40-90 minutes for 2 CatBoost seeds. Optional.
catboost_seed_results = run_seed_family(
    family="catboost",
    seeds=CATBOOST_SEEDS,
    base_params=best_cat_row["params_dict"],
    force=False,
)
display(catboost_seed_results)
"""
        ),
        code_cell(
            """
# Expected runtime: 3-8 minutes.
log_df = io_utils.deduplicate_experiment_log(io_utils.load_experiment_log())

candidate_models = [
    best_lgb_row["model_name"],
    best_cat_row["model_name"],
    best_xgb_row["model_name"],
]

extra_lightgbm = (
    log_df.loc[log_df["model_name"].str.startswith(f"lightgbm_{FEATURE_SET_NAME}_seed")]
    .sort_values("mean_score", ascending=False)
    .head(1)["model_name"]
    .tolist()
)
candidate_models.extend(extra_lightgbm)
candidate_models = list(dict.fromkeys(candidate_models))

print("Candidate models:", candidate_models)

oof_merged = blend_utils.merge_prediction_frames(candidate_models, kind="oof")
test_merged = blend_utils.merge_prediction_frames(candidate_models, kind="test")
pred_cols = [col for col in oof_merged.columns if col not in {"id", "y_true"}]

display(oof_merged[pred_cols].corr())

best_weight_map, best_score = blend_utils.grid_search_weights(
    y_true=oof_merged["y_true"],
    pred_df=oof_merged[pred_cols],
    step=BLEND_GRID_STEP,
)

best_single_score = max(
    io_utils.get_best_experiment(model_name_prefix=model_name)["mean_score"]
    for model_name in candidate_models
)

print("Best weights:", best_weight_map)
print("Blend OOF AUC:", round(best_score, 9))
print("Best single-model AUC:", round(best_single_score, 9))
"""
        ),
        code_cell(
            """
if best_score < best_single_score:
    raise ValueError("Blend did not beat the best single model. Adjust candidate models before submitting.")

final_test_pred = blend_utils.weighted_average(test_merged[pred_cols], best_weight_map)
submission_name = f"seed_blend_{FEATURE_SET_NAME}"
submission_path = io_utils.save_submission(submission_name, sample_submission, final_test_pred)
print("Saved submission to:", submission_path)
"""
        ),
    ]
    write_notebook("07_seed_ensemble_and_blend.ipynb", cells)


if __name__ == "__main__":
    build_eda_notebook()
    build_catboost_notebook()
    build_lgb_xgb_notebook()
    build_feature_notebook()
    build_ensemble_notebook()
    build_lgb_tuning_notebook()
    build_seed_blend_notebook()
    print(f"Notebook files written to: {NOTEBOOK_DIR}")
