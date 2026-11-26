# Model notebooks

Model notebooks are organized by prediction target. Each notebook trains and
evaluates a model for one target; it does not perform exploratory data
inspection. Use [`student_impact_EDA.ipynb`](./student_impact_EDA.ipynb) for
dataset exploration.

## Structure

```text
notebooks/
├── overall_impact/                 # Classification notebooks
├── mental_health_index/             # Regression notebooks
├── academic_performance_gpa/        # Regression notebooks
├── perceived_stress_score/          # Regression notebooks
├── config.py                         # Shared paths, features, and targets
├── lib/
│   ├── data/                         # Loading, downloading, and splitting
│   ├── models/
│   │   ├── classification/           # Classifiers and classification starter
│   │   ├── regression/               # Regressors and regression starter
│   │   └── base.py
│   └── preprocessing.py
├── notebook_template.ipynb
├── student_impact_EDA.ipynb         # Exploratory analysis only
└── README.md
```

Put each model notebook in the folder for its target. Name notebooks for the
model or experiment, for example `linear_regression_training.ipynb`. Do not
copy the dataset or shared estimator implementations into target folders.
[`overall_impact/random_forest_training.ipynb`](./overall_impact/random_forest_training.ipynb)
is a concise example of importing a library model, passing estimator
parameters, fitting it, and making predictions.

## One dataset and one shared split

The repository has one dataset, `data/Social_media_impact_on_life.csv`. Keep
one local copy there and use the shared loader rather than reading a separate
CSV in each notebook. Dataset files are not tracked; see
[`data/README.md`](../data/README.md) to obtain the file.

Generate the shared 80/20 split once from the repository root:

```bash
python -m notebooks.lib.data.splitting
```

The split is stratified by `overall_impact` and saved as row indices in
`data/splits/`. All four targets use those same row indices so their held-out
rows remain comparable. Keep the dataset row order unchanged. Regenerate the
split only when the dataset or split settings change, then use the regenerated
files for every target.

Each model notebook loads its target from the shared dataset and applies the
saved indices:

```python
from notebooks.config import DEFAULT_DATASET_NAME
from notebooks.lib.data.loading import load_dataset
from notebooks.lib.data.splitting import get_train_test_split

target = "mental_health_index"  # Set to the target for this folder.
X, y = load_dataset(DEFAULT_DATASET_NAME, target=target)
X_train, X_test, y_train, y_test = get_train_test_split(X, y)
```

Use `CLASSIFICATION_TARGETS` for the classification notebook. The loader
returns only the configured `INPUT_FEATURES` and the selected target. Model
notebooks should not inspect columns, missingness, distributions, or other
dataset properties; that work belongs in the EDA notebook.

## Model notebook workflow

1. Copy [`notebook_template.ipynb`](./notebook_template.ipynb) into the
   appropriate target folder. Its setup cell finds the repository root and
   sets the working directory, including when Jupyter starts in a nested
   notebook folder.
2. Set the target explicitly and load/split it as above. Do not create another
   train/test split or alter the row order.
3. Use a shared estimator from `notebooks.lib` where it fits. Keep the
   algorithm in a pure estimator class, then wrap it in an `XXXModel` subclass
   of [`BaseModel`](./lib/models/base.py). The estimator handles already-
   preprocessed features; `BaseModel` handles preprocessing, input validation,
   fitting, prediction, and saving.
4. Fit only on the training rows and evaluate once on the held-out test rows.
   For `overall_impact`, report appropriate classification metrics such as
   per-class precision/recall, macro F1, and a confusion matrix. For numerical
   targets, report regression metrics such as MAE, RMSE, and R².
5. Export the fitted preprocessing-and-estimator pipeline to the matching
   artifact path in `models/`. Record the estimator, target, shared split,
   metrics, and artifact path in the notebook.

## Building models with `BaseModel`

Put reusable estimators and model wrappers in `notebooks/lib/`, not in
individual target notebooks. A model has two distinct classes with separate
responsibilities:

1. **Pure estimator (`XXXEstimator`)** implements the learning algorithm. Its
   `fit(X, y)` and `predict(X)` methods work on the already-transformed feature
   matrix. It does **not** impute missing values, encode categories, scale
   features, or validate the raw input columns.
2. **Model wrapper (`XXXModel`)** subclasses `BaseModel` and declares an
   estimator instance as a class attribute. `BaseModel` adds the default
   preprocessor and raw-input validation, then fits and predicts through the
   combined pipeline. It clones the estimator and preprocessor for every model
   instance.

Start from [`template_reg_model.py`](./lib/models/regression/template_reg_model.py)
or [`template_clas_model.py`](./lib/models/classification/template_clas_model.py)
for the corresponding task. Each file contains both parts: a pure estimator class whose `fit()` and
`predict()` implement the algorithm, and an `XXXModel(BaseModel)` wrapper that
adds preprocessing and raw-input validation. Fill in the estimator's
`NotImplementedError` sections, then rename the estimator and wrapper to
identify your algorithm or target. The classification template also includes
`predict_proba()`; implement it if you want probability predictions, or remove
it if the classifier does not support probabilities.

The project’s from-scratch example is
[`LinearRegressionEstimator` and `LinearRegressionModel`](./lib/models/regression/linear_regression.py).
`LinearRegressionEstimator` contains only the regression algorithm;
`LinearRegressionModel` connects it to `BaseModel`:

```python
class LinearRegressionModel(BaseModel):
    estimator = LinearRegressionEstimator()
```

See [`linear_regression.py`](./lib/models/regression/linear_regression.py) for the complete
estimator implementation. This separation is important: do not put the
`ColumnTransformer` or other preprocessing inside `XXXEstimator`, because
`BaseModel` owns and fits preprocessing as part of the full pipeline.

### Use a model with the default preprocessor

The default preprocessor uses the configured input features, imputes numeric
and categorical values, one-hot encodes categorical inputs, ordinal-encodes
boolean inputs, and does not scale numeric features. Usually, just create the
model and fit it on the training split:

```python
from notebooks.lib.models.regression.linear_regression import LinearRegressionModel

model = LinearRegressionModel()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

[`RandomForestClassifierModel`](./lib/models/classification/random_forest.py) is a
reusable classification example built with scikit-learn. Its class-level
estimator uses a fixed random seed; the inherited constructor needs no
`__init__` boilerplate:

```python
from notebooks.lib.models.classification.random_forest import (
    RandomForestClassifierModel,
)

model = RandomForestClassifierModel()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

If the estimator supports `predict_proba()`, the wrapper exposes it as well.
Probability columns correspond to the fitted estimator’s class order:

```python
probability_by_class = dict(
    zip(
        model.to_pipeline().classes_,
        model.predict_proba(X_test)[0],
    )
)
```

### Customize preprocessing for one model instance

Preprocessor customization is optional and should be uncommon. Every
`XXXModel` instance can receive its own preprocessor. For example, these two
instances use the same estimator class but different preprocessing settings;
one instance’s fitted preprocessing does not affect the other:

```python
from notebooks.lib.models.regression.linear_regression import LinearRegressionModel
from notebooks.lib.preprocessing import create_preprocessor

default_model = LinearRegressionModel()
scaled_model = LinearRegressionModel(
    preprocessor=create_preprocessor(scale_numeric=True)
)

default_model.fit(X_train, y_train)
scaled_model.fit(X_train, y_train)

default_predictions = default_model.predict(X_test)
scaled_predictions = scaled_model.predict(X_test)
```

You can also override the estimator for a single instance while keeping the
same wrapper and preprocessing behavior:

```python
from notebooks.lib.models.regression.linear_regression import (
    LinearRegressionEstimator,
    LinearRegressionModel,
)

no_intercept_model = LinearRegressionModel(
    estimator=LinearRegressionEstimator(fit_intercept=False)
)
no_intercept_model.fit(X_train, y_train)
```

`BaseModel` can also be constructed directly with `estimator=...` for a
one-off model. Prefer a named `XXXModel` subclass when the estimator
configuration is reused or should be clear in the notebook.

The custom linear regression estimator uses the normal equations
`beta = pinv(X.T @ X) @ X.T @ y`. With an intercept it adds a column of ones;
sparse preprocessor output is converted to dense for the calculation.

## Artifacts and serving

Use `model.save(path)` to save the complete fitted pipeline—not just the
estimator. It creates the parent directory if needed. The following is the
recommended local artifact layout:

| Target | Training artifact |
| --- | --- |
| `overall_impact` | `models/overall_impact/model.joblib` |
| `mental_health_index` | `models/mental_health_index/model.joblib` |
| `academic_performance_gpa` | `models/academic_performance_gpa/model.joblib` |
| `perceived_stress_score` | `models/perceived_stress_score/model.joblib` |

For example:

```python
from pathlib import Path

artifact_path = Path("models") / target / "model.joblib"
model.save(artifact_path)
```

These paths are **not currently consumed by `app/`**. The API still has its
legacy single-target schema and pipeline and must be migrated before the
four-target artifacts can be served; see the project
[`TODO.md`](../TODO.md). The API does not train models or fit preprocessing.
Serialized joblib files can execute code when loaded, so load only artifacts
from trusted sources.

## Jupyter setup

Create and activate the project's virtual environment, install dependencies,
and launch Jupyter from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyter
jupyter lab
```
