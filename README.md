# Kaggle Diabetes Prediction Workflow

Notebook-first ROC-AUC pipeline for the diabetes prediction competition.

## Project Layout
- `data/`: raw competition files.
- `notebooks/`: staged notebooks for EDA, baselines, feature engineering, and blending.
- `src/`: reusable utilities and model trainers.
- `outputs/`: saved OOF predictions, test probabilities, submissions, and experiment logs.

## Run Order
1. Open `notebooks/01_eda_and_cv_setup.ipynb`
2. Run `notebooks/02_catboost_baseline.ipynb`
3. Run `notebooks/03_lgb_xgb_baseline.ipynb`
4. Run `notebooks/04_feature_engineering.ipynb`
5. Run `notebooks/05_ensemble_and_submission.ipynb`
6. Run `notebooks/06_lgb_tuning.ipynb`
7. Run `notebooks/07_seed_ensemble_and_blend.ipynb`

## Expected Runtime
- EDA: `3-8 minutes`
- CatBoost baseline: `20-40 minutes`
- LightGBM baseline: `8-20 minutes`
- XGBoost baseline: `15-35 minutes`
- Feature reruns: `30-60 minutes`
- Ensemble notebook: `2-10 minutes`
- LightGBM tuning search: `40-90 minutes` for a 20-trial coarse run on 300k rows
- LightGBM full refit after tuning: `10-25 minutes`
- Seed ensemble and stronger blend: `30-90 minutes`, depending on how many seeds you run

## Install
```bash
python -m pip install -r requirements.txt
```

## Notes
- All experiments use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- The target metric is `ROC-AUC`, so every model writes probabilities rather than class labels.
- Long-running notebook cells include expected runtime comments at the top of the cell.
- The optimization path is: strongest single model -> LightGBM tuning -> seed ensemble -> stronger blend.
