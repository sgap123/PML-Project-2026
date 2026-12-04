# Social Media Impact Modeling Project

This repository contains a shared dataset workflow and model-development notebooks for four outcomes:

- `overall_impact`: classification
- `mental_health_index`: regression
- `academic_performance_gpa`: regression
- `perceived_stress_score`: regression

The notebook configuration defines the approved input features in
[`notebooks/config.py`](./notebooks/config.py). The three regression outcomes
are not input features.

## Setup

Create a virtual environment and install the dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Prepare the local dataset and shared split:

```bash
python -m notebooks.lib.data.download
python -m notebooks.lib.data.splitting
```

See [`data/README.md`](./data/README.md) for Kaggle credentials and download
details.

## Model development

Open the notebooks in Jupyter or VS Code:

```bash
jupyter lab
```

- [`notebooks/student_impact_EDA.ipynb`](./notebooks/student_impact_EDA.ipynb)
  explores the dataset and the four outcomes.
- [`notebooks/notebook_template.ipynb`](./notebooks/notebook_template.ipynb)
  provides the model-development template.
- [`notebooks/example_model.ipynb`](./notebooks/example_model.ipynb)
  demonstrates a KNN classifier using the shared preprocessing and model wrapper.

All target notebooks use:

```text
data/splits/train_idx.npy
data/splits/test_idx.npy
```

See [`notebooks/README.md`](./notebooks/README.md) for the shared configuration,
loading helpers, preprocessing, and artifact conventions.

## API

`POST /predict/overall-impact/multinomial-logistic-regression-habits` serves
the multinomial habits model. There is no default overall-impact model;
additional models can have their own named endpoints. This endpoint accepts
the 11 lowercase input features defined in `notebooks/config.py`; use a JSON
boolean for `late_night_usage`. It returns the predicted label and probabilities
keyed by the model's class labels. For example:

```json
{
  "age": 20,
  "daily_usage_hours": 3.5,
  "weekend_extra_hours": 2.0,
  "sleep_duration_hours": 6.5,
  "sleep_quality_score": 3,
  "gender": "Female",
  "primary_platform": "Instagram",
  "device_type": "Smartphone",
  "academic_level": "Undergraduate",
  "social_comparison_frequency": "Sometimes",
  "late_night_usage": true
}
```

By default the endpoint loads
`models/overall_impact/multinomial_logistic_regression_api.joblib`. Override
this with `OVERALL_IMPACT_MULTINOMIAL_HABITS_MODEL_PATH`. Run the habits notebook through its
save cell to generate a portable artifact; an older artifact saved with the
estimator defined in a notebook cell cannot be loaded by the API directly.
Only load trusted joblib files.

The legacy `/predict` endpoint remains unchanged and loads `models/model.pkl`.
`/health` reports 503 if either registered model fails to load; the new endpoint
can still serve requests if its model loaded successfully. The three regression
targets do not yet have API endpoints.

Start the API locally:

```bash
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000/docs` for the existing endpoint documentation.

## Docker

The included Docker image starts the current FastAPI app:

```bash
docker build -t ml-fastapi-service .
docker run --rm -p 8000:8000 ml-fastapi-service
```

## Tests

```bash
python -m pytest
```

## Project layout

```text
app/          FastAPI application and legacy prediction pipeline
data/         Local dataset and shared split indices
models/       Model artifacts and legacy model.pkl
notebooks/    EDA, templates, examples, and reusable notebook code
tests/        Automated tests
```
