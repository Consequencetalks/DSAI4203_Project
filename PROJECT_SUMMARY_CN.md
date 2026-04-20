# 糖尿病预测 Kaggle 项目总结

最后更新：2026-04-20

## 1. 项目目标

本项目面向 Kaggle 糖尿病预测二分类竞赛，目标是基于表格数据输出每个测试样本的糖尿病患病概率，并以 `ROC-AUC` 作为唯一优化指标。

项目整体思路不是直接堆复杂特征，而是按下面顺序稳定推进：

1. 建立可靠的本地验证框架。
2. 跑通强基线模型。
3. 用 OOF 结果判断哪些方向值得继续。
4. 先优化最强单模，再做 seed ensemble 和 blend。
5. 只保留本地 OOF 和 Kaggle 提交都同方向提升的方案。

本项目最终采用的是：

- `Python 3.11`
- `CPU 16 线程`
- `notebook + src 公共模块` 的组织方式
- 主力模型：`LightGBM / CatBoost / XGBoost`
- 验证方式：`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`

## 2. 数据概况

### 2.1 数据规模

- 训练集：`700000` 行，`26` 列
- 测试集：`300000` 行，`25` 列
- 目标列：`diagnosed_diabetes`
- 正样本比例：`0.6232957143`
- 缺失值总数：`0`

### 2.2 字段类型

去掉 `id` 和目标列后，共有 `24` 个输入特征。

数值特征包括：

- `age`
- `alcohol_consumption_per_week`
- `physical_activity_minutes_per_week`
- `diet_score`
- `sleep_hours_per_day`
- `screen_time_hours_per_day`
- `bmi`
- `waist_to_hip_ratio`
- `systolic_bp`
- `diastolic_bp`
- `heart_rate`
- `cholesterol_total`
- `hdl_cholesterol`
- `ldl_cholesterol`
- `triglycerides`
- `family_history_diabetes`
- `hypertension_history`
- `cardiovascular_history`

类别特征包括：

- `gender`
- `ethnicity`
- `education_level`
- `income_level`
- `smoking_status`
- `employment_status`

### 2.3 数据特点

- 这是典型的表格二分类任务。
- 数值特征和类别特征混合。
- 样本量较大，适合树模型。
- 无缺失值，因此不需要复杂缺失值插补。
- 比赛指标是概率层面的 `ROC-AUC`，因此不需要阈值优化。

## 3. 工程结构

项目采用 notebook 分阶段推进，公共逻辑统一沉淀到 `src/`。

### 3.1 目录结构

- `data/`：原始数据
- `notebooks/`：分阶段 notebook
- `src/`：公共训练、调参、融合代码
- `outputs/oof/`：每个模型的 OOF 预测
- `outputs/test_pred/`：每个模型对测试集的概率输出
- `outputs/submissions/`：最终提交文件
- `outputs/logs/experiment_log.csv`：实验记录

### 3.2 主要 notebook

- [notebooks/01_eda_and_cv_setup.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/01_eda_and_cv_setup.ipynb)
- [notebooks/02_catboost_baseline.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/02_catboost_baseline.ipynb)
- [notebooks/03_lgb_xgb_baseline.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/03_lgb_xgb_baseline.ipynb)
- [notebooks/04_feature_engineering.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/04_feature_engineering.ipynb)
- [notebooks/05_ensemble_and_submission.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/05_ensemble_and_submission.ipynb)
- [notebooks/06_lgb_tuning.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/06_lgb_tuning.ipynb)
- [notebooks/07_seed_ensemble_and_blend.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/07_seed_ensemble_and_blend.ipynb)

### 3.3 主要公共模块

- [src/data_utils.py](/d:/Learning%20Year3%20Sem2/DSAI4203/project/src/data_utils.py)：数据读取、特征类型识别、类别编码
- [src/trainers.py](/d:/Learning%20Year3%20Sem2/DSAI4203/project/src/trainers.py)：三类模型统一 CV 训练接口
- [src/feature_engineering.py](/d:/Learning%20Year3%20Sem2/DSAI4203/project/src/feature_engineering.py)：特征工程
- [src/tuning.py](/d:/Learning%20Year3%20Sem2/DSAI4203/project/src/tuning.py)：Optuna 调参辅助
- [src/blend_utils.py](/d:/Learning%20Year3%20Sem2/DSAI4203/project/src/blend_utils.py)：OOF 融合与权重搜索
- [src/io_utils.py](/d:/Learning%20Year3%20Sem2/DSAI4203/project/src/io_utils.py)：实验日志、预测结果、submission 保存

## 4. 建模与优化思路

### 4.1 为什么优先使用树模型

本题数据为中等维度的混合型表格数据，训练样本多、无缺失、类别特征基数不高，这类任务通常最适合基于梯度提升树的模型。

选择理由如下：

- `CatBoost`：天然适配类别特征，基线稳定。
- `LightGBM`：训练速度快，调参空间大，通常是最有希望做到单模最强的模型。
- `XGBoost`：和前两者有一定差异，适合参与融合。

### 4.2 验证原则

整个项目只认 `OOF AUC`，不以单次 public leaderboard 波动作为主要决策依据。

核心原则：

- 所有模型都输出 OOF 概率。
- 所有对比都建立在同一套 `5-fold StratifiedKFold` 上。
- 每次实验只改一个主变量。
- 新模型只有在 OOF 真正提升时才进入提交池。

### 4.3 优化顺序

实际采用的优化顺序如下：

1. 跑三模型 baseline。
2. 试一组少量医学合理特征。
3. 判断 feature engineering 是否有效。
4. 锁定最强单模 `LightGBM`。
5. 对 `LightGBM` 做 Optuna 调参。
6. 对调优后的 `LightGBM` 做多 seed。
7. 用 `LightGBM + CatBoost + XGBoost` 做 blend。

## 5. 已尝试的实验与结果

### 5.1 Baseline 阶段

| 模型 | 特征集 | OOF AUC |
|---|---|---:|
| `lightgbm_baseline` | `raw` | `0.727783824` |
| `catboost_baseline` | `raw` | `0.726845045` |
| `xgboost_baseline` | `raw` | `0.726758453` |

结论：

- `LightGBM` 是最强单模。
- 三个 baseline 的差距不大，说明三者都值得保留到 blend 池。

### 5.2 第一版特征工程 `feature_v1`

尝试的特征包括：

- `pulse_pressure = systolic_bp - diastolic_bp`
- `non_hdl_cholesterol`
- `triglycerides_to_hdl_ratio`
- `ldl_to_hdl_ratio`
- `age_bmi_interaction`
- `bmi_family_history`
- `age_bin`
- `bmi_bin`
- `systolic_bp_bin`
- `pulse_pressure_bin`

实验结果：

| 模型 | 特征集 | OOF AUC |
|---|---|---:|
| `lightgbm_feature_v1` | `feature_v1` | `0.727013006` |
| `catboost_feature_v1` | `feature_v1` | `0.726260110` |
| `xgboost_feature_v1` | `feature_v1` | `0.726212833` |

结论：

- `feature_v1` 对三个模型都没有带来提升。
- 这说明“医学上看起来合理”的特征，不一定在当前数据上对 AUC 有帮助。
- 因此后续没有继续深挖该方向，而是转向单模调参和 seed ensemble。

### 5.3 LightGBM 调参阶段

在 [notebooks/06_lgb_tuning.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/06_lgb_tuning.ipynb) 中，先在采样数据上用 Optuna 做粗搜索，再把最优参数用 full 5-fold 重新训练。

最优参数为：

```python
{
    "colsample_bytree": 0.7,
    "learning_rate": 0.0383427782659158,
    "min_child_samples": 175,
    "min_split_gain": 0.2,
    "num_leaves": 31,
    "reg_lambda": 5.0,
    "subsample": 0.75,
}
```

对应 full 5-fold 结果：

| 模型 | OOF AUC |
|---|---:|
| `lightgbm_baseline` | `0.727783824` |
| `lightgbm_tuned_raw_coarse` | `0.728221072` |

提升约为：

- `+0.000437`

调参结论：

- 更小的 `num_leaves`
- 更大的 `min_child_samples`
- 更高的 `reg_lambda`
- 更高的 `min_split_gain`
- 更低的 `colsample_bytree`

在本题上优于 baseline，说明本题的最优方向是“更强正则、更小树、更低列采样”，而不是继续增加树复杂度。

### 5.4 Seed Ensemble 阶段

在 [notebooks/07_seed_ensemble_and_blend.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/07_seed_ensemble_and_blend.ipynb) 中，基于调优后的 `LightGBM` 参数尝试不同随机种子。

结果如下：

| 模型 | OOF AUC |
|---|---:|
| `lightgbm_tuned_raw_coarse` | `0.728221072` |
| `lightgbm_raw_seed42` | `0.728221072` |
| `lightgbm_raw_seed2024` | `0.728256083` |
| `lightgbm_raw_seed3407` | `0.728171675` |

说明：

- `seed2024` 略好于当前 tuned 主力。
- `seed42` 和 `tuned_raw_coarse` 得分完全一致，是因为它本质上对应同一套参数与同一随机种子。
- 多个 seed 虽然彼此高度相关，但仍有小幅互补价值。

## 6. 当前最佳融合方案

### 6.1 候选模型

当前最优 blend 使用以下 4 个候选模型：

- `lightgbm_tuned_raw_coarse`
- `lightgbm_raw_seed2024`
- `catboost_baseline`
- `xgboost_baseline`

### 6.2 融合权重

最佳权重为：

```python
{
    "lightgbm_tuned_raw_coarse": 0.4,
    "catboost_baseline": 0.1,
    "xgboost_baseline": 0.1,
    "lightgbm_raw_seed2024": 0.4,
}
```

### 6.3 融合效果

- `Best single-model AUC = 0.728256083`
- `Blend OOF AUC = 0.728609841`
- 本地提升约为 `+0.000354`

该提升在当前这种高相关树模型融合场景下是合理且有价值的。

### 6.4 Kaggle 提交反馈

根据当前提交反馈，这一版提交相较上一版约提升：

- `+0.0003`

说明：

- 本地 OOF 提升与 public leaderboard 提升方向一致。
- 当前本地验证框架具有较好的可信度。

### 6.5 当前最佳提交文件

当前最佳融合提交文件位于：

- [outputs/submissions/seed_blend_raw.csv](/d:/Learning%20Year3%20Sem2/DSAI4203/project/outputs/submissions/seed_blend_raw.csv)

之前的基础 blend 提交文件位于：

- [outputs/submissions/blend_best_auc.csv](/d:/Learning%20Year3%20Sem2/DSAI4203/project/outputs/submissions/blend_best_auc.csv)

## 7. 关键观察与经验总结

### 7.1 有效方向

- `LightGBM` 是最值得优先优化的主力模型。
- 单模调参带来的收益高于第一版手工特征工程。
- 在单模已经较强时，`seed ensemble + blend` 仍能继续带来稳健增益。

### 7.2 无效或收益有限的方向

- 第一版特征工程 `feature_v1` 没有带来收益。
- 当前模型之间相关性较高，意味着继续增加相似模型的收益有限。
- 因为比赛指标是 `ROC-AUC`，阈值优化和概率校准都不是当前重点。

### 7.3 当前项目最重要的结论

本题最有效的路线不是复杂手工特征，而是：

1. 建立稳健 OOF。
2. 找到最强单模。
3. 对最强单模做参数优化。
4. 再做 seed ensemble 和异质融合。

## 8. 复现与运行顺序

建议复现实验时按以下顺序执行：

1. [01_eda_and_cv_setup.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/01_eda_and_cv_setup.ipynb)
2. [02_catboost_baseline.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/02_catboost_baseline.ipynb)
3. [03_lgb_xgb_baseline.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/03_lgb_xgb_baseline.ipynb)
4. [04_feature_engineering.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/04_feature_engineering.ipynb)
5. [05_ensemble_and_submission.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/05_ensemble_and_submission.ipynb)
6. [06_lgb_tuning.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/06_lgb_tuning.ipynb)
7. [07_seed_ensemble_and_blend.ipynb](/d:/Learning%20Year3%20Sem2/DSAI4203/project/notebooks/07_seed_ensemble_and_blend.ipynb)

## 9. 主要产物与位置

### 9.1 OOF 文件

当前核心 OOF 文件位于：

- [outputs/oof/lightgbm_baseline.csv](/d:/Learning%20Year3%20Sem2/DSAI4203/project/outputs/oof/lightgbm_baseline.csv)
- [outputs/oof/catboost_baseline.csv](/d:/Learning%20Year3%20Sem2/DSAI4203/project/outputs/oof/catboost_baseline.csv)
- [outputs/oof/xgboost_baseline.csv](/d:/Learning%20Year3%20Sem2/DSAI4203/project/outputs/oof/xgboost_baseline.csv)
- [outputs/oof/lightgbm_tuned_raw_coarse.csv](/d:/Learning%20Year3%20Sem2/DSAI4203/project/outputs/oof/lightgbm_tuned_raw_coarse.csv)
- [outputs/oof/lightgbm_raw_seed2024.csv](/d:/Learning%20Year3%20Sem2/DSAI4203/project/outputs/oof/lightgbm_raw_seed2024.csv)

### 9.2 实验日志

实验日志位于：

- [outputs/logs/experiment_log.csv](/d:/Learning%20Year3%20Sem2/DSAI4203/project/outputs/logs/experiment_log.csv)

该文件记录了：

- 实验时间
- 阶段
- 模型名
- 模型家族
- 特征集
- 每折分数
- OOF 均值
- 参数字典

### 9.3 提交文件

- [outputs/submissions/blend_best_auc.csv](/d:/Learning%20Year3%20Sem2/DSAI4203/project/outputs/submissions/blend_best_auc.csv)
- [outputs/submissions/seed_blend_raw.csv](/d:/Learning%20Year3%20Sem2/DSAI4203/project/outputs/submissions/seed_blend_raw.csv)

## 10. 可直接写入报告的结论

可以将下面几条作为报告中的核心结论：

- 本项目采用了基于 `5-fold StratifiedKFold` 的稳定 OOF 验证框架，以 `ROC-AUC` 作为唯一优化指标。
- 在三种主流表格树模型中，`LightGBM` 是最强单模，baseline OOF AUC 达到 `0.727783824`。
- 第一版人工特征工程未能带来提升，说明该数据集更依赖模型本身的拟合与正则能力，而不是手工交叉特征。
- 通过 Optuna 调参，`LightGBM` 的 OOF AUC 提升到 `0.728221072`，证明更强正则、更小树、更低列采样是本题更优的参数方向。
- 在此基础上，通过 `LightGBM` 多 seed 与 `CatBoost/XGBoost` 的加权融合，最终本地 OOF AUC 提升到 `0.728609841`。
- 当前最佳提交文件为 `seed_blend_raw.csv`，根据 Kaggle 提交反馈，相较上一版约提升 `0.0003`。

## 11. 当前收尾状态

项目目前已经完成：

- 数据分析
- 三模型 baseline
- 第一版特征工程验证
- `LightGBM` 粗调参并 full refit
- `LightGBM` 多 seed
- 强融合与提交

当前阶段决定在此收手，原因是：

- 已经获得稳定、可解释、可复现的提升链路。
- 本地 OOF 与 Kaggle 提交都显示正向提升。
- 后续继续提升的空间仍然存在，但收益将明显变小，且需要投入更多时间进行更细粒度搜索。

