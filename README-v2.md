# FastAPI Machine Learning Service Template

A production-ready template for containerizing and serving Machine Learning models using **FastAPI**, **Pydantic (v2)**, and **Docker**.

> **Upgrading from the old container?** Read [CONTAINER-UPDATE.md](./CONTAINER-UPDATE.md) **before** you rebuild, or you might lose work.

## 🚀 Quick Start with Devcontainers

This project includes a `.devcontainer` configuration for an isolated local development environment using Visual Studio Code or GitHub Codespaces.

1. Open this repository in **VS Code**.
2. Install the **Dev Containers** extension if you haven't already.
3. Click the remote button in the bottom-left corner and select **"Reopen in Container"**.
4. VS Code builds the image, installs every package from `uv.lock` into `/opt/venv`, and configures your environment automatically.

How the container works:

- **Your project folder is mounted live at `/workspace`.** Edits in the container show up on your drive, and files you add on your drive show up in the container. Rebuilding does not delete your files.
- **Packages sync on every start.** The container runs `uv sync` each time it starts, so after a `git pull` you only need to restart it to get teammates' new packages.
- **Notebooks:** choose `/opt/venv/bin/python` as the kernel.
- **Commit from the container terminal.** The pre-commit hook needs uv, which is installed in the container.

---

## 📦 Managing Packages (uv)

Packages are managed with [uv](https://docs.astral.sh/uv/), not pip.

| File | Purpose |
|---|---|
| `pyproject.toml` | The packages the project needs. |
| `uv.lock` | The exact version of every package, so everyone gets the same versions. |
| `requirements.txt` | Generated from `uv.lock` by a pre-commit hook. **Don't edit it by hand.** |

| Task | Command |
|---|---|
| Add a package | `uv add seaborn` |
| Add a specific version | `uv add "scikit-learn==1.5.2"` |
| Remove a package | `uv remove seaborn` |
| Upgrade one package | `uv lock --upgrade-package pandas && uv sync` |
| Get teammates' new packages | `uv sync` (or restart the container) |

**Don't use `pip install` or `uv pip install`.** They don't record the package, and the next `uv sync` removes it.

When you add or remove a package, commit `pyproject.toml`, `uv.lock` and `requirements.txt` together. If the pre-commit hook updates `requirements.txt`, the commit stops: run `git add requirements.txt` and commit again.

**Automatic sync after pulls:** a Git hook runs `uv sync` after every `git pull`, `git checkout` and rebase, so teammates' package changes are installed straight away.

>**Build fails with a `gcc` or `cc` error after `uv add`?** The package needs compiling and the image has no C compiler. Add `RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*` to the `Dockerfile` before the `uv sync` line.
---

## 🛠️ Local Development & Setup

If you prefer to run the application locally without Docker or Devcontainers:

### 1. Install Dependencies

**With uv (recommended):** [install uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
uv sync                    # creates .venv with the exact locked versions
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

**Without uv:** use the generated `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.11 is required.

### 2. Train and place your model

Training notebooks belong in `notebooks/`; see [notebooks/README.md](./notebooks/README.md) for setup, training, evaluation, and artifact-export instructions. Place trained model artifacts in `models/`. Name notebooks `<task>_training.ipynb` and save their artifacts as `models/<task>.joblib` (for example, `notebooks/student_impact_training.ipynb` produces `models/student_impact.joblib`). Include a model variant in both names when training multiple models for one task. The student-impact API currently defaults to:

```bash
models/model.pkl
```

You can set `STUDENT_IMPACT_MODEL_PATH` to use a different artifact path. For example, to serve the artifact produced by `student_impact_training.ipynb`, run:

```bash
STUDENT_IMPACT_MODEL_PATH=models/student_impact.joblib \
  uvicorn app.main:app --reload --port 8000
```

Training or saving additional models does not automatically expose them as API endpoints; each requires a registered pipeline, schema, and router.

A model file only loads with the same scikit-learn version that trained it. `uv.lock` keeps that version the same for everyone. To pin it explicitly, run `uv add "scikit-learn==<version>"`.

### 3. Run the Development Server

```bash
uvicorn app.main:app --reload --port 8000
```

Access the interactive API documentation at: **`http://localhost:8000/docs`**

### 4. Run the Tests

```bash
pytest
```

---

## 🐳 Docker Deployment (Production)

Dev and prod use **the same single-stage image**. It contains every package (API, notebooks and tooling), installed by uv from `uv.lock` into `/opt/venv`. The image is larger than a slim production-only image, but what you test in the dev container is exactly what runs in production.

The image starts the API with `uvicorn` on port 8000 and includes a Docker `HEALTHCHECK` that calls `/health`.

### Build the Image

```bash
docker build -t ml-fastapi-service .
```

`uv sync --locked` runs during the build and fails if `uv.lock` is out of date with `pyproject.toml`. Run `uv lock` and commit the result if that happens.

### Run the Container

```bash
docker run -d \
  -p 8000:8000 \
  --name ml-service \
  ml-fastapi-service
```

Check the health status with `docker ps` (the `STATUS` column shows `healthy` once the API is up).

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
│   ├── devcontainer.json       # VS Code Devcontainer configuration (live mount, uv sync on start)
│   └── devcontainer-lock.json  # Pinned devcontainer feature versions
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
│   ├── lib/                    # Shared data loading, preprocessing and splitting code
│   └── README.md               # Notebook setup, training, and serving guide
├── tests/                      # pytest tests
├── data/                       # Local datasets (not committed or included in Docker)
├── models/                     # Trained model artifacts
├── .pre-commit-config.yaml     # Hooks that keep uv.lock and requirements.txt in sync
├── Dockerfile                  # Single-stage uv build, shared by dev and prod
├── pyproject.toml              # Project packages (edit with uv add / uv remove)
├── uv.lock                     # Exact locked versions of every package
├── requirements.txt            # Generated from uv.lock (do not edit by hand)
├── CONTAINER-UPDATE.md         # Migration guide for the new container
└── README.md                   # Service documentation
```

Each prediction router should call its own pipeline instance from `app/pipelines/`. Register every instance in `PIPELINES` so it is loaded at startup and included in the health check. Set `STUDENT_IMPACT_MODEL_PATH` to configure the student-impact model independently; `MODEL_PATH` remains a fallback for compatibility.
