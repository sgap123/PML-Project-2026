# Model notebooks

The notebook workflow uses one shared dataset, one shared 80/20 split, and
configurations from [`config.py`](./config.py).

## Layout

```text
notebooks/
├── config.py
├── notebook_template.ipynb
├── random_forest_example.ipynb
├── student_impact_EDA.ipynb
├── lib/
│   ├── data/
│   │   ├── download.py
│   │   ├── loading.py
│   │   └── splitting.py
│   ├── models/
│   │   ├── base.py
│   │   ├── template_clas_model.py
│   │   └── template_reg_model.py
│   └── preprocessing.py
└── README.md
```

The reusable model code is flattened under `notebooks/lib/models/`; it does
not use separate `classification/` or `regression/` package directories.

## Shared configuration

`notebooks/config.py` defines:

- `INPUT_FEATURES`: the only predictors accepted by the current `BaseModel`
- `CLASSIFICATION_TARGETS`: `overall_impact`
- `REGRESSION_TARGETS`: `mental_health_index`, `academic_performance_gpa`,
  and `perceived_stress_score`
- `TARGETS`: the combined four-target list
- `RANDOM_SEED`: the shared random seed
- `DEFAULT_DATASET_NAME`: the local dataset filename

The three regression targets are outcomes. Do not include them in
`INPUT_FEATURES`, load them as predictors, or pass them to the API request
contract.

## Dataset and split

The shared dataset is
`data/Social_media_impact_on_life.csv`. Obtain it and generate the split from
the repository root:

```bash
python -m notebooks.lib.data.download
python -m notebooks.lib.data.splitting
```

See [data/README.md](../data/README.md) for credential setup and full details.
All target notebooks must use the indices in `data/splits/train_idx.npy` and
`data/splits/test_idx.npy` rather than creating independent splits.

Load a target with the shared helpers:

```python
from notebooks.config import setup_notebook_environment
setup_notebook_environment()

from notebooks.lib.data.loading import load_dataset
from notebooks.lib.data.splitting import get_train_test_split

X, y = load_dataset("Social_media_impact_on_life.csv", target="mental_health_index")
X_train, X_test, y_train, y_test = get_train_test_split(X, y)
```

The loader returns `INPUT_FEATURES` as predictors and excludes all targets and
the student ID column.

## Notebook workflow

1. Start from `notebook_template.ipynb`
2. Set `TARGET` explicitly to one entry in `TARGETS` and load it with
   `load_dataset()`.
3. Use `get_train_test_split(X, y)` for the shared 80/20 split.
4. Fit reusable estimators only on training rows and evaluate once on the
   held-out test rows.
5. Keep exploratory analysis in `student_impact_EDA.ipynb`, not in target model
   notebooks.

## BaseModel and reusable estimators

[`BaseModel`](./lib/models/base.py) owns raw-input validation,
preprocessing, fitting, prediction, and artifact serialization.

- The pure estimator receives already-preprocessed feature matrices.
- The model wrapper receives an estimator and delegates its public
  fit/predict behavior to `BaseModel`.
- Each model instance clones both the estimator and preprocessor.
- `predict_proba()` is available when the configured estimator supports it.

Example model:

- [`random_forest_example.ipynb`](./random_forest_example.ipynb): a
  working example that configures scikit-learn's random forest estimator with
  `BaseModel`

The default preprocessor in [`preprocessing.py`](./lib/preprocessing.py)
median-imputes numeric features, most-frequent-imputes categorical and boolean
features, one-hot encodes categories, ordinal-encodes booleans, and does not
scale numeric features unless explicitly configured.


## Saving artifacts

Save the complete fitted preprocessing-and-estimator pipeline:

```python
from pathlib import Path

artifact_path = Path("models") / target / "model.joblib"
model.save(artifact_path)
```

The recommended target directories are currently reserved under `models/`:

| Target | Artifact path |
| --- | --- |
| `overall_impact` | `models/overall_impact/model.joblib` |
| `mental_health_index` | `models/mental_health_index/model.joblib` |
| `academic_performance_gpa` | `models/academic_performance_gpa/model.joblib` |
| `perceived_stress_score` | `models/perceived_stress_score/model.joblib` |

These paths are not currently consumed by `app/`. `app/` still uses the
legacy `models/model.pkl` pipeline. See [TODO.md](../TODO.md) for the required
API migration.

Serialized joblib pipelines execute code on load; only load trusted artifacts.
