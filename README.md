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

### 3. Train and place your model

Training notebooks belong in `notebooks/`; see
[notebooks/README.md](./notebooks/README.md) for setup, training, evaluation,
and artifact-export instructions. Place trained model artifacts in `models/`.
Name notebooks `<task>_training.ipynb` and save their artifacts as
`models/<task>.joblib` (for example,
`notebooks/student_impact_training.ipynb` produces
`models/student_impact.joblib`). Include a model variant in both names when
training multiple models for one task. The student-impact API currently
defaults to:

```bash
models/model.pkl
```

You can set `STUDENT_IMPACT_MODEL_PATH` to use a different artifact path.
For example, to serve the artifact produced by
`student_impact_training.ipynb`, run:

```bash
STUDENT_IMPACT_MODEL_PATH=models/student_impact.joblib \
  uvicorn app.main:app --reload --port 8000
```

Training or saving additional models does not automatically expose them as API
endpoints; each requires a registered pipeline, schema, and router.

### 4. Run the Development Server

```bash
uvicorn app.main:app --reload --port 8000
```

Access the interactive API documentation at: **`http://localhost:8000/docs`**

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

You can verify the API is running correctly using the built-in health check or by sending inference queries.

### Health Check

```bash
curl -X GET http://localhost:8000/health
```

**Response:** `{"status": "healthy"}`

### Model Inference

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "feature_1": 5.1,
    "feature_2": 3.5,
    "feature_3": 1.4,
    "feature_4": 0.2
  }'
```

---

## 📊 Project Structure

```text
├── .devcontainer/
│   └── devcontainer.json # VS Code Devcontainer configuration
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application setup and model lifespan
│   ├── pipelines/
│   │   ├── __init__.py         # Pipeline instances registered for startup and health checks
│   │   └── student_impact.py   # Social media impact model pipeline
│   ├── routers/
│   │   ├── health.py           # /health endpoint
│   │   └── predictions.py      # /predict endpoint
│   └── schemas/
│       └── prediction.py       # /predict request and response models
├── notebooks/
│   └── README.md               # Notebook setup, training, and serving guide
├── data/                       # Local datasets (not committed or included in Docker)
├── models/                     # Trained model artifacts
├── Dockerfile           # Multi-stage production build script
├── requirements.txt     # Locked production dependencies
└── README.md            # Service documentation
```

Each prediction router should call its own pipeline instance from
`app/pipelines/`. Register every instance in `PIPELINES` so it is loaded at
startup and included in the health check. Set `STUDENT_IMPACT_MODEL_PATH` to
configure the student-impact model independently; `MODEL_PATH` remains a
fallback for compatibility.
