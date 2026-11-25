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
├── lib/                              # Shared loading, preprocessing, models
├── notebook_template.ipynb
├── student_impact_EDA.ipynb         # Exploratory analysis only
└── README.md
```

Put each model notebook in the folder for its target. Name notebooks for the
model or experiment, for example `linear_regression_training.ipynb`. Do not
copy the dataset or shared estimator implementations into target folders.

## One dataset and one shared split

The repository has one dataset, `data/Social_media_impact_on_life.csv`. Keep
one local copy there and use the shared loader rather than reading a separate
CSV in each notebook. Dataset files are not tracked; see
[`data/README.md`](../data/README.md) to obtain the file.

Generate the shared 80/20 split once from the repository root:

```bash
python -m notebooks.lib.splitting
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
from notebooks.lib.data_loading import load_dataset
from notebooks.lib.splitting import get_train_test_split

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
3. Use a shared estimator from `notebooks.lib` where it fits. Every estimator
   should use [`BaseModel`](./lib/base_model.py) so preprocessing, input
   validation, `fit()`, and `predict()` follow the same interface.
4. Fit only on the training rows and evaluate once on the held-out test rows.
   For `overall_impact`, report appropriate classification metrics such as
   per-class precision/recall, macro F1, and a confusion matrix. For numerical
   targets, report regression metrics such as MAE, RMSE, and R².
5. Export the fitted preprocessing-and-estimator pipeline to the matching
   artifact path in `models/`. Record the estimator, target, shared split,
   metrics, and artifact path in the notebook.

## Shared estimator implementations

Put reusable estimator classes and modeling utilities in `notebooks/lib/`,
not in individual target notebooks. A target notebook should configure and
train an estimator, not reimplement it.

For example, [`LinearRegressionModel`](./lib/linear_regression.py) can be shared by all three
numerical targets: `mental_health_index`, `academic_performance_gpa`, and
`perceived_stress_score`. Each target notebook creates and fits its own model
instance with the same estimator implementation and the target-specific `y`.
Add other reusable estimators to `notebooks/lib/` when they are needed by
multiple notebooks.

`LinearRegressionModel` subclasses `BaseModel`, so it uses
`create_preprocessor()` automatically when no preprocessor is supplied. The
default preprocessor uses the configured feature groups, imputes numeric and
categorical values, one-hot encodes categorical inputs, ordinal-encodes
boolean inputs, and does not scale numeric features.

To customize preprocessing for one model instance, create a preprocessor with
the desired options and pass it to that instance:

```python
from notebooks.lib.linear_regression import LinearRegressionModel
from notebooks.lib.preprocessor import create_preprocessor

# Default feature groups and preprocessing.
default_model = LinearRegressionModel()
default_model.fit(X_train, y_train)
y_pred_default = default_model.predict(X_test)

# Same estimator, with numeric scaling enabled for this instance.
custom_preprocessor = create_preprocessor(scale_numeric=True)
custom_model = LinearRegressionModel(preprocessor=custom_preprocessor)
custom_model.fit(X_train, y_train)
y_pred_custom = custom_model.predict(X_test)
```

The custom linear regression estimator uses the normal equations
`beta = pinv(X.T @ X) @ X.T @ y`. With an intercept it adds a column of ones;
sparse preprocessor output is converted to dense for the calculation.

## Artifacts and serving

Save the complete fitted pipeline—not just the estimator—using the API's
expected artifact path:

| Target | Artifact |
| --- | --- |
| `overall_impact` | `models/overall_impact.joblib` |
| `mental_health_index` | `models/mental_health_index.joblib` |
| `academic_performance_gpa` | `models/academic_performance_gpa.joblib` |
| `perceived_stress_score` | `models/perceived_stress_score.joblib` |

For example:

```python
from pathlib import Path
import joblib

artifact_path = Path("models") / f"{target}.joblib"
artifact_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model.to_pipeline(), artifact_path)
```

The API only loads fitted artifacts and performs inference; it does not train
models or fit preprocessing. Serialized joblib files can execute code when
loaded, so load only artifacts from trusted sources.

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
