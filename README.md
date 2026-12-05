# Predicting Student Wellbeing from Social Media Use and Lifestyle Factors

Final project for the Production Ready Machine Learning course. Machine learning
models predict four outcomes for a student from their social media habits and
lifestyle. They are served by a FastAPI API with a Streamlit interface.

| Target | Task | Model | CV score |
|---|---|---|---:|
| `mental_health_index` | Regression | SVR | RMSE 6.1157 ± 0.0830 |
| `academic_performance_gpa` | Regression | Random Forest | RMSE 0.2743 ± 0.0026 |
| `perceived_stress_score` | Regression | Linear regression | RMSE 4.4917 ± 0.1660 |
| `overall_impact` | Classification | Random Forest | Macro F1 0.7602 ± 0.0211 |

Scores are cross-validation means ± standard deviations on the training split,
not held-out test scores. Several models perform almost identically; see
[`model_results.md`](model_results.md) for the full comparison.

## Project structure

```
app/                  FastAPI application
ui/                   Streamlit interface
models/               Saved models, one folder per target
notebooks/            Training notebooks, config.py and shared code in lib/
data/                 Dataset and train/test split (see data/README.md)
pyproject.toml        Dependencies
uv.lock               Locked dependency versions
Dockerfile            Image used by both the API and the UI
compose.yaml          Runs the API and the UI together
```

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Training

1. Download the dataset (details in `data/README.md`):
   ```bash
   uv run python -m notebooks.lib.data.download
   ```
2. Run the notebooks in `notebooks/` using the project's `.venv` as the kernel.

The model files used by the API are listed in `app/predictor.py`. Re-save them
after changing dependency versions or the code of any custom class they use.

## Run with Docker

The saved models must be present in `models/` before building.

```bash
docker compose up --build
```

- Streamlit interface: http://localhost:8501
- API documentation: http://localhost:8000/docs

## Run without Docker

In one terminal:

```bash
uv run uvicorn app.main:app --reload
```

In another:

```bash
uv run streamlit run ui/streamlit_app.py
```

The interface connects to `http://localhost:8000` by default. Set `API_URL` to
change it.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Checks that the API is running |
| `POST` | `/predict` | Returns predictions for all four targets |

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 20,
    "daily_usage_hours": 3.5,
    "weekend_extra_hours": 1.0,
    "sleep_duration_hours": 7.0,
    "sleep_quality_score": 6,
    "gender": "Female",
    "primary_platform": "TikTok",
    "device_type": "Smartphone",
    "academic_level": "Undergraduate",
    "social_comparison_frequency": "Sometimes",
    "late_night_usage": true
  }'
```

The response contains `mental_health_index`, `academic_performance_gpa`,
`perceived_stress_score` and `overall_impact` (`Negative`, `Neutral` or
`Beneficial`). All input fields are required; send `null` for a missing value.
Accepted values are defined in `app/schemas.py`.