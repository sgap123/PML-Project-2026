# Model notebooks

The notebooks use the dataset and shared split files from the repository root.
The common configuration is in [`config.py`](./config.py).

## Files

- [`student_impact_EDA.ipynb`](./student_impact_EDA.ipynb): exploratory
  analysis of the input features and four targets.
- [`notebook_template.ipynb`](./notebook_template.ipynb): starter notebook for
  classification or regression models.
- [`example_model.ipynb`](./example_model.ipynb): working KNN classifier
  example for `overall_impact`.
- [`mutlinomial_logistic_regression_habits.ipynb`](./mutlinomial_logistic_regression_habits.ipynb):
  multinomial classifier used by the overall-impact API.

Reusable code is in [`lib/`](./lib/):

```text
lib/
├── base.py                 # Shared BaseModel wrapper
├── preprocessing.py        # Configurable preprocessing pipeline
└── data/
    ├── download.py         # Kaggle dataset download
    ├── loading.py          # Target and input-feature loading
    └── splitting.py        # Shared split generation/loading
```

## Shared configuration

[`config.py`](./config.py) defines:

- `INPUT_FEATURES`: the predictors passed to models
- `CLASSIFICATION_TARGETS`: `overall_impact`
- `REGRESSION_TARGETS`: `mental_health_index`,
  `academic_performance_gpa`, and `perceived_stress_score`
- `TARGETS`: the combined four-target list
- `RANDOM_SEED`: the fixed random seed
- `DEFAULT_DATASET_NAME`: the local CSV filename
- `CLASSIFICATION_METRICS`: the metric used for classification model selection
- `REGRESSION_METRICS`: the metric used for regression model selection

The regression targets are outcomes. Do not include them in `INPUT_FEATURES`
or load them as predictors.

## Model selection and evaluation

Use GridSearch and cross-validation on `X_train` to tune hyperparameters and
select the best model. Use `CLASSIFICATION_METRICS` for classification targets
and `REGRESSION_METRICS` for regression targets, as defined in
[`config.py`](./config.py).

The held-out `X_test` and `y_test` split should be used only after model
selection. This keeps test data separate from hyperparameter and model choices.

## Dataset and split

Download the CSV and create the shared split from the repository root:

```bash
python -m notebooks.lib.data.download
python -m notebooks.lib.data.splitting
```

See [`data/README.md`](../data/README.md) for credentials and details.

The split is generated with `overall_impact` stratification and is stored in:

```text
data/splits/train_idx.npy
data/splits/test_idx.npy
```

## Loading a target

```python
from notebooks.config import setup_notebook_environment
setup_notebook_environment()

from notebooks.config import DEFAULT_DATASET_NAME
from notebooks.lib.data.loading import load_dataset
from notebooks.lib.data.splitting import get_train_test_split

X, y = load_dataset(
    DEFAULT_DATASET_NAME,
    target="overall_impact",
)
X_train, X_test, y_train, y_test = get_train_test_split(X, y)
```

`load_dataset()` returns only `INPUT_FEATURES` as predictors and excludes
`TARGETS` and `student_id`.

For targets with missing values, `get_train_test_split()` drops rows with missing
target values by default. Pass `drop_missing_targets=False` to keep those rows.

## Preprocessing and BaseModel

[`BaseModel`](./lib/base.py) validates input columns, applies configurable
preprocessing, clones and fits the estimator, and provides `predict()`.
It provides `predict_proba()` when the configured estimator supports it.

[`ConfigurablePreprocessor`](./lib/preprocessing.py) defaults to:

- median imputation for numeric features
- most-frequent imputation for categorical and boolean features
- one-hot encoding for categories
- ordinal encoding for booleans
- no numeric scaling unless `scale_numeric=True`

## Saving an artifact

After fitting a `BaseModel`, save it as a joblib file:

```python
from pathlib import Path

artifact = Path("models") / TARGET / "model.joblib"
model.save(artifact)
```

The intended target directories are:

```text
models/overall_impact/
models/mental_health_index/
models/academic_performance_gpa/
models/perceived_stress_score/
```

The habits notebook saves the API-ready classifier to
`models/overall_impact/multinomial_logistic_regression_api.joblib`. Its estimator
is defined in `notebooks.lib.multinomial_logistic_regression` so the saved
pipeline can be loaded outside Jupyter. Run the notebook through the save cell
to regenerate it. The legacy API still uses `models/model.pkl`.

The multinomial estimator optionally accepts `class_weight`, a mapping from
original class labels to positive, finite weights, for example
`class_weight={"Negative": 4.0}`. Unspecified classes have weight 1. Weights
are normalized to a mean of 1 in each training fold.
