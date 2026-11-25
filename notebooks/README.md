# Model training notebooks

Use this directory for Jupyter notebooks that explore data, train models, and
export artifacts for the API. Keep one notebook per prediction task or model
experiment, for example:

```text
notebooks/
├── README.md
├── overall_impact_training.ipynb
└── another_task_training.ipynb
```

## Notebook and model naming

Name each notebook `<task>_training.ipynb` and save its fitted model pipeline
as `models/<task>.joblib`. Use the same task name for both files:

| Notebook | Model artifact |
| --- | --- |
| `notebooks/overall_impact_training.ipynb` | `models/overall_impact.joblib` |
| `notebooks/another_task_training.ipynb` | `models/another_task.joblib` |

If you are training distinct model variants for the same task, include the
variant in both names, such as
`overall_impact_random_forest_training.ipynb` and
`models/overall_impact_random_forest.joblib`. Avoid generic names such as
`model.pkl`; descriptive, matching names make it clear which notebook produced
each artifact and help prevent accidentally overwriting a different model.

## Starting a new notebook

Copy [`notebook_template.ipynb`](./notebook_template.ipynb), rename it for its
purpose, and replace the introduction and placeholder cells. Its first code
cell locates the repository root from the current directory, imports the
shared `setup_notebook_environment()` helper, and sets the kernel's working
directory and import path. It supports starting Jupyter from the repository
root or from any subfolder under `notebooks/`.

## Set up Jupyter

Create and activate the project's virtual environment, install the application
dependencies, then install Jupyter:

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyter
jupyter lab
```

Run Jupyter from the repository root so relative paths such as `data/...` and
`models/...` resolve consistently.

Place local datasets in `data/`. The directory's contents are ignored by Git
and Docker, so download the dataset separately on each machine; see
[`data/README.md`](../data/README.md) for a Kaggle CLI example. Do not commit
private or identifiable student data.

## Shared train/test split

All model notebooks must use the same saved row indices so their evaluation
results are comparable. After placing the dataset in `data/`, generate the
indices once from the repository root:

```bash
python -m notebooks.lib.splitting
```

This uses `Social_media_impact_on_life.csv` by default, creates a stratified
80/20 split with random seed `42`, and saves `train_idx.npy` and `test_idx.npy`
under `data/splits/`. The dataset and split files are local and are not tracked
by Git. Do not regenerate the files for each model; regenerate them only when
the dataset or intended split settings change, then use the new files for all
models being compared.

In every notebook, select the target explicitly, load the dataset in its
original row order, and apply the shared indices before any filtering or
reordering:

```python
from notebooks.lib.config import DEFAULT_DATASET_NAME, DEFAULT_TARGET
from notebooks.lib.data_loading import load_dataset
from notebooks.lib.splitting import get_train_test_split

X, y = load_dataset(DEFAULT_DATASET_NAME, target=DEFAULT_TARGET)
X_train, X_test, y_train, y_test = get_train_test_split(X, y)
```

`get_train_test_split` loads the saved indices and selects the corresponding
rows from `X` and `y`. Keep the dataset contents, row order, and preprocessing
split consistent across notebooks; fit preprocessing and models using the
training rows only.

## Notebook workflow

For each model:

1. Load a labeled dataset and inspect its columns, missing values, class
   distribution, and data quality.
2. Select features and the target explicitly. For student impact, use the
   feature names in `app/schemas/prediction.py`; the target labels expected by
   the current API are `Beneficial`, `Neutral`, and `Negative`. Most
   scikit-learn classifiers accept these string labels directly, so target
   encoding is usually unnecessary. The shared preprocessor encodes input
   features (`X`), not the target (`y`).
   If an estimator or workflow requires numeric target labels, use the
   project's `notebooks.lib.label_encoder.encode_target` helper:

   ```python
   from notebooks.lib.label_encoder import encode_target

   y_train, target_encoder = encode_target(y_train)
   y_test = target_encoder.transform(y_test)
   ```

   The helper fits a `LabelEncoder` to the known labels in
   `DEFAULT_TARGET_ORDER`, so the mapping is consistent across splits. A
   `LabelEncoder` sorts its `classes_`; `DEFAULT_TARGET_ORDER` does not
   determine the integer order. The API-bound artifact must return original
   string labels from `predict()`. Prefer training directly on string labels;
   if encoding is necessary, package decoding into the exported inference
   artifact. The API only calls the artifact's `predict()` and does not apply
   training-time encoders.
3. Use the shared train/test split before fitting any transformations. Use
   stratification for classification when appropriate, and report suitable
   metrics such as per-class precision/recall, F1, and a confusion matrix.
   Avoid evaluating only on the training data.
4. Build preprocessing with `notebooks.lib.preprocessor.create_preprocessor`.
   It returns a `ColumnTransformer` that imputes and encodes the configured
   feature groups, optionally scaling numeric features; features not listed
   are dropped by default.
   Use the feature groups in `notebooks.lib.config` so the schema and
   preprocessing stay in sync:

   ```python
   from sklearn.pipeline import Pipeline
   from sklearn.linear_model import LogisticRegression

   from notebooks.lib.config import (
       NUMERIC_FEATURES,
       NOMINAL_FEATURES,
       ORDINAL_FEATURES,
       BOOLEAN_FEATURES,
   )
   from notebooks.lib.preprocessor import create_preprocessor

   model_pipeline = Pipeline([
       ("preprocessor", create_preprocessor(
           numeric_features=NUMERIC_FEATURES,
           nominal_features=NOMINAL_FEATURES,
           ordinal_features=ORDINAL_FEATURES,
           boolean_features=BOOLEAN_FEATURES,
       )),
       ("classifier", LogisticRegression(max_iter=1000)),
   ])

   model_pipeline.fit(X_train, y_train)
   y_pred = model_pipeline.predict(X_test)
   ```

   The preprocessor defaults to median numeric imputation, most-frequent
   categorical imputation, one-hot nominal and ordinal encoding, ordinal
   boolean encoding, and no numeric scaling. One-hot encoding drops the first
   category by default. Set `one_hot_ordinal=False` to encode ordered
   categories as integer ranks instead, or `scale_numeric=True` to scale
   numeric features. Keep preprocessing and the estimator in the same
   scikit-learn `Pipeline`; fit on training rows only, then use that pipeline
   for evaluation and inference so transformations are learned only from
   training data and applied consistently.
5. Save the complete fitted pipeline to `models/` using the matching name
   described above. For `overall_impact_training.ipynb`, save it as
   `models/overall_impact.joblib`:

   ```python
   from pathlib import Path
   import joblib

   output_path = Path("models/overall_impact.joblib")
   output_path.parent.mkdir(parents=True, exist_ok=True)
   joblib.dump(model_pipeline, output_path)
   ```

6. Reload the saved artifact in the notebook and run a prediction using a
   representative, unprocessed row with the same feature names and types as
   the API input. The saved pipeline applies preprocessing itself. Record the
   data source, target definition, split strategy, metrics, and artifact
   filename in the notebook.

Do not use example or synthetic data as evidence of real-world model quality.
Do not commit private or identifiable student data. Serialized `joblib`/pickle
files can execute code when loaded, so only load artifacts from trusted sources.

## Serving models through the API

Training a notebook creates an artifact; it does not automatically add an API
endpoint. To serve another task, add a model-specific pipeline under
`app/pipelines/`, register its instance in `app/pipelines/__init__.py`, add
endpoint schemas in `app/schemas/`, add a router in `app/routers/`, and include
the router in `app/main.py`. Give each model its own configurable artifact path
and document the environment variable used by the deployment.

The API only loads pre-trained artifacts and performs inference; it does not
train models or fit preprocessing. Configure each target's artifact path with
its own environment variable:

```bash
export OVERALL_IMPACT_MODEL_PATH=models/overall_impact.joblib
export PERCEIVED_STRESS_MODEL_PATH=models/perceived_stress_score.joblib
export MENTAL_HEALTH_MODEL_PATH=models/mental_health_index.joblib
export ACADEMIC_PERFORMANCE_MODEL_PATH=models/academic_performance_gpa.joblib
uvicorn app.main:app --reload --port 8000
```

Set these variables in the runtime environment when deploying. Each artifact
must include its fitted preprocessing and estimator. Keep training and serving
scikit-learn versions compatible when serializing and loading models. The
corresponding endpoints are `/predict/overall-impact`,
`/predict/perceived-stress`, `/predict/mental-health`, and
`/predict/academic-performance`.
