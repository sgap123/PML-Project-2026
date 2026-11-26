# FastAPI Machine Learning Service Template

A production-ready template for containerizing and serving Machine Learning models using **FastAPI**, **Pydantic (v2)**, and **Docker**.

## 🚀 Quick Start with Devcontainers

This project includes a `.devcontainer` configuration for an isolated local development environment using Visual Studio Code or GitHub Codespaces.

1. Open this repository in **VS Code**.
2. Install the **Dev Containers** extension if you haven't already.
3. Click the green button in the bottom-left corner and select **"Reopen in Container"**.
4. VS Code will build the container, install all dependencies listed in `requirements.txt`, and configure your environment automatically.

---

## 🛠️ Local Development & Setup

If you prefer to run the application locally without Docker or Devcontainers:

### 1. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train and place the model artifacts

Training notebooks belong in `notebooks/`; see
[notebooks/README.md](./notebooks/README.md) for setup, training, evaluation,
and artifact-export instructions. Training and artifact creation happen
outside the API. Export one complete, fitted preprocessing-and-model artifact
for each target, then place the artifacts in `models/`:

| Target | Default artifact | Environment variable |
| --- | --- | --- |
| Overall impact | `models/overall_impact/model.joblib` | `OVERALL_IMPACT_MODEL_PATH` |
| Perceived stress | `models/perceived_stress_score/model.joblib` | `PERCEIVED_STRESS_MODEL_PATH` |
| Mental health | `models/mental_health_index/model.joblib` | `MENTAL_HEALTH_MODEL_PATH` |
| Academic performance | `models/academic_performance_gpa/model.joblib` | `ACADEMIC_PERFORMANCE_MODEL_PATH` |

The API only loads these pre-trained artifacts and runs inference; it does not
load training data, fit preprocessing, or train models.

### 4. Run the Development Server

```bash
uvicorn app.main:app --reload --port 8000
```

Access the interactive API documentation at: **`http://localhost:8000/docs`**
The service is ready only when all four artifacts load successfully.

---

## 🐳 Docker Deployment (Production)

The production configuration uses a **multi-stage Docker build** to keep the runtime image as lightweight and secure as possible by eliminating compiler dependencies.

### Build the Image

```bash
docker build -t ml-fastapi-service .
```

### Run the Container

```bash
docker run -d \
  -p 8000:8000 \
  --name ml-service \
  ml-fastapi-service
```

---

## 🧪 Testing the API

Use the health check to verify all four models loaded, or send an inference
request to one of the target-specific endpoints.

Install the test dependencies and run the test suite:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

### Health Check

```bash
curl -X GET http://localhost:8000/health
```

**Response:** `{"status": "healthy"}`

### Model Inference

```bash
curl -X POST http://localhost:8000/predict/overall-impact \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

The other endpoints use the same request fields:
`/predict/perceived-stress`, `/predict/mental-health`, and
`/predict/academic-performance`.

---

## 📊 Project Structure

```text
├── .devcontainer/
│   └── devcontainer.json # VS Code Devcontainer configuration
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application setup and model lifespan
│   ├── pipelines/
│   │   ├── __init__.py         # Inference pipelines registered for startup and health
│   │   ├── base.py             # Shared pre-trained artifact loading
│   │   ├── regression.py       # Regression inference
│   │   └── student_impact.py   # Classification inference
│   ├── routers/
│   │   ├── health.py           # /health endpoint
│   │   └── predictions.py      # Target-specific prediction endpoints
│   └── schemas/
│       └── prediction.py       # Shared request and task-specific responses
├── notebooks/
│   └── README.md               # Notebook setup, training, and serving guide
├── data/                       # Local datasets (not committed or included in Docker)
├── models/
│   ├── overall_impact/         # Overall-impact artifact
│   ├── perceived_stress_score/ # Perceived-stress artifact
│   ├── mental_health_index/    # Mental-health artifact
│   └── academic_performance_gpa/ # Academic-performance artifact
├── Dockerfile           # Multi-stage production build script
├── requirements.txt     # Locked production dependencies
└── README.md            # Service documentation
```

Each prediction route calls its matching inference pipeline from
`app/pipelines/`. Register every instance in `PIPELINES` so it is loaded at
startup and included in the readiness check. Configure each model artifact
independently with its target-specific environment variable.
