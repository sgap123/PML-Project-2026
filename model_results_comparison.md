# Model results 

- find details below

## Best performing model per task

| Target | Best model | Score |
|---|---|---:|
| `mental_health_index` | SVR | RMSE 6.1157 ± 0.0830 |
| `academic_performance_gpa` | Linear regression | RMSE 0.2744 ± 0.0025 |
| `perceived_stress_score` | Linear regression | RMSE 4.4917 ± 0.1660 |
| `overall_impact` | Multinomial Logistic Regression | Macro F1 0.7593 ± 0.0288 |

--------------------------------------

This comparison summarizes the primary evaluation results recorded in

- [`baseline_models.ipynb`](notebooks/baseline_models.ipynb)
- [`linear_regression.ipynb`](notebooks/linear_regression.ipynb)
- [`svc_svr.ipynb`](notebooks/svc_svr.ipynb)
- [`xgboost.ipynb`](notebooks/xgboost.ipynb)
- [`multinomial_logistic_regression_habits.ipynb`](notebooks/multinomial_logistic_regression_habits.ipynb)

Scores below are cross-validation means ± standard deviations on the training
split, not held-out test-set scores. Lower regression errors are better; higher
classification scores are better.

## Regression

- each regression cell gives (mean ± standard
deviation)
- to choose the best hyperparametres of each model, we used RMSE

### `mental_health_index`

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Mean baseline | 12.8944 ± 0.2554 | 10.2399 ± 0.2015 | -0.0016 ± 0.0011 |
| Linear regression | 6.1192 ± 0.0861 | 4.8788 ± 0.0692 | 0.7742 ± 0.0102 |
| SVR | **6.1157 ± 0.0830** | **4.8745 ± 0.0708** | **0.7745 ± 0.0092** |
| XGBoost | 6.1524 ± 0.0837 | 4.9239 ± 0.0699 | 0.7717 ± 0.0096 |

### `academic_performance_gpa`

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Mean baseline | 0.3943 ± 0.0085 | 0.3144 ± 0.0097 | -0.0010 ± 0.0012 |
| Linear regression | **0.2744 ± 0.0025** | 0.2222 ± 0.0030 | **0.5150 ± 0.0171** |
| SVR | 0.2753 ± 0.0023 | **0.2222 ± 0.0029** | 0.5116 ± 0.0192 |
| XGBoost | 0.2748 ± 0.0023 | 0.2231 ± 0.0026 | 0.5132 ± 0.0206 |

### `perceived_stress_score`

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Mean baseline | 7.0634 ± 0.1484 | 5.5818 ± 0.0574 | -0.0006 ± 0.0004 |
| Linear regression | **4.4917 ± 0.1660** | 3.5915 ± 0.1189 | **0.5952 ± 0.0209** |
| SVR | 4.4922 ± 0.1639 | **3.5893 ± 0.1203** | 0.5951 ± 0.0208 |
| XGBoost | 4.4989 ± 0.1379 | 3.6012 ± 0.1000 | 0.5939 ± 0.0176 |

## Classification: `overall_impact`
- to choose the best hyperparametres of each model, we used Macro F1

| Model | Macro F1 | Accuracy | Balanced accuracy | Macro precision | Macro recall | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| Majority-class baseline | 0.3000 ± 0.0021 | 0.8181 ± 0.0103 | 0.3333 ± 0.0000 | 0.2727 ± 0.0034 | 0.3333 ± 0.0000 | 0.7362 ± 0.0143 |
| SVC | 0.7517 ± 0.0185 | 0.9028 ± 0.0099 | 0.7279 ± 0.0054 | 0.7891 ± 0.0402 | 0.7279 ± 0.0054 | **0.8984 ± 0.0107** |
| XGBoost | 0.7549 ± 0.0157 | **0.9031 ± 0.0072** | 0.7262 ± 0.0187 | **0.7930 ± 0.0213** | 0.7262 ± 0.0187 | 0.8983 ± 0.0072 |
| Multinomial Logistic Regression | **0.7593 ± 0.0288** | 0.8900 ± 0.0122 | **0.7787 ± 0.0214** | 0.7465 ± 0.0421 | **0.7787 ± 0.0214** | 0.8930 ± 0.0119 |
