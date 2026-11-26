# Social Media Impact Modeling Project

This project contains a shared data-preparation and model-training workflow for
four targets: `overall_impact`, `perceived_stress_score`,
`mental_health_index`, and `academic_performance_gpa`. See
[data/README.md](./data/README.md) to prepare the local dataset and shared split,
and [notebooks/README.md](./notebooks/README.md) for model development.

> **API status:** `app/` has not been updated for the current four-target
> configuration. It still exposes the legacy single-target `/predict` route
> and request schema. The three regression targets are currently represented
> as request fields there, although they are targets—not input features—in
> `notebooks/config.py`. Do not treat the current API as serving the four
> notebook models; the legacy pipeline defaults to `models/model.pkl`, not
> the target-specific training artifacts. See [TODO.md](./TODO.md) for the
> required API migration.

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

### 3. Prepare the data and train models

Follow [data/README.md](./data/README.md) to download the dataset and generate
the shared split indices. Model notebooks and artifact-export instructions
are in [notebooks/README.md](./notebooks/README.md).

### 4. Current API (legacy single-target)

The following command starts the existing API, but it does **not** serve the
four targets listed above:

```bash
uvicorn app.main:app --reload --port 8000
```

The existing route and schema are documented at **`http://localhost:8000/docs`**.
The API pipelines, registry, request/response schemas, routes, artifact
configuration, and readiness checks all need to be updated before the four
notebook models can be served.

---

## 🐳 Docker

The Docker image packages the current app. It is not yet a deployment path for
the four-target modeling workflow; complete the API migration first.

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

## 🧪 Tests

```bash
pip install pytest httpx
python -m pytest
```

---

## 📊 Project Structure

```text
├── .devcontainer/
│   └── devcontainer.json # VS Code Devcontainer configuration
├── app/
│   ├── __init__.py
│   ├── main.py                 # Legacy single-target FastAPI application
│   ├── pipelines/
│   │   ├── __init__.py
│   │   └── student_impact.py   # Legacy student-impact inference
│   ├── routers/
│   │   ├── health.py           # /health endpoint
│   │   └── predictions.py      # Legacy /predict endpoint
│   └── schemas/
│       └── prediction.py       # Legacy request/response schema
├── notebooks/
│   ├── config.py               # Current input and target definitions
│   ├── README.md               # Notebook setup and model-development guide
│   └── lib/
│       ├── data/               # Dataset loading, download, and split helpers
│       ├── models/
│       │   ├── classification/
│       │   └── regression/
│       └── preprocessing.py
├── data/                       # Local datasets (not committed or included in Docker)
├── models/                     # Local model artifacts
├── Dockerfile                 # Docker build configuration
├── requirements.txt           # Python dependencies
└── README.md                  # Project guide
```

The four-target training code is separate from the current `app/` API. Update
the API pipeline registry, input contract, routes, output schemas, artifact
paths, health/readiness behavior, and corresponding docs/tests before using it
to serve these models.
