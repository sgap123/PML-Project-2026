# Model training notebooks

Use this directory for Jupyter notebooks that explore data, train models, and
export artifacts for the API. Keep one notebook per prediction task or model
experiment, for example:

```text
notebooks/
├── README.md
├── student_impact_training.ipynb
└── another_task_training.ipynb
```

## Notebook and model naming

Name each notebook `<task>_training.ipynb` and save its fitted model pipeline
as `models/<task>.joblib`. Use the same task name for both files:

| Notebook | Model artifact |
| --- | --- |
| `notebooks/student_impact_training.ipynb` | `models/student_impact.joblib` |
| `notebooks/another_task_training.ipynb` | `models/another_task.joblib` |

If you are training distinct model variants for the same task, include the
variant in both names, such as
`student_impact_random_forest_training.ipynb` and
`models/student_impact_random_forest.joblib`. Avoid generic names such as
`model.pkl`; descriptive, matching names make it clear which notebook produced
each artifact and help prevent accidentally overwriting a different model.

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

## Notebook workflow

For each model:

1. Load a labeled dataset and inspect its columns, missing values, class
   distribution, and data quality.
2. Select features and the target explicitly. For student impact, use the
   feature names in `app/schemas/prediction.py`; the target labels expected by
   the current API are `Beneficial`, `Neutral`, and `Negative`.
3. Split training and evaluation data before fitting preprocessing or model
   steps. Use stratification for classification when appropriate, and report
   suitable metrics such as per-class precision/recall, F1, and a confusion
   matrix. Avoid evaluating only on the training data.
4. Put imputers, encoders, feature transformations, and the estimator in one
   scikit-learn `Pipeline` (and `ColumnTransformer` where useful). This ensures
   inference applies the same fitted transformations as training.
5. Save the complete fitted pipeline to `models/` using the matching name
   described above. For `student_impact_training.ipynb`, save it as
   `models/student_impact.joblib`:

   ```python
   from pathlib import Path
   import joblib

   output_path = Path("models/student_impact.joblib")
   output_path.parent.mkdir(parents=True, exist_ok=True)
   joblib.dump(model_pipeline, output_path)
   ```

6. Reload the saved artifact in the notebook and run a prediction using a
   representative row with the same feature names and types as the API input.
   Record the data source, target definition, split strategy, metrics, and
   artifact filename in the notebook.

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

The existing student-impact service reads `STUDENT_IMPACT_MODEL_PATH`, falling
back to `MODEL_PATH` and then `models/model.pkl`. To serve the artifact created
by `student_impact_training.ipynb`, point the service at its matching filename:

```bash
STUDENT_IMPACT_MODEL_PATH=models/student_impact.joblib \
  uvicorn app.main:app --reload --port 8000
```

For deployment, set the same environment variable in the runtime environment.
Keep the training and serving scikit-learn versions compatible when serializing
and loading models.
