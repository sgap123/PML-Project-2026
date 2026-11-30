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

## API status

The FastAPI app currently implements a legacy single-target `/predict`
endpoint. It loads `models/model.pkl` and accepts the three regression outcomes
as fields in its request schema.

Do not use the current API as a serving interface for the four notebook targets.
The API, pipeline registry, schemas, routes, artifact paths, and health checks
still need migration. See [`TODO.md`](./TODO.md).

The legacy API can be started locally for development:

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
