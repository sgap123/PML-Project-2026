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
[`model_results_comparison.md`](model_results_comparison.md) for the full
comparison and [`report/main.pdf`](report/main.pdf) for the held-out test results.

## Project structure

```
app/                     FastAPI application (models used are listed in predictor.py)
ui/                      Streamlit interface
models/                  Saved models, one folder per target
notebooks/               Training notebooks, config.py and shared code in lib/
data/                    Dataset and train/test split (not committed, see data/README.md)
tests/                   API, model and unit tests
report/                  Final report (LaTeX source, figures, PDF)
.devcontainer/           VS Code dev container configuration
.github/workflows/       CI/CD pipeline
.pre-commit-config.yaml  Git hooks (see CONTRIBUTING.md)
pyproject.toml           Dependencies (edit with uv add / uv remove)
uv.lock                  Locked dependency versions
requirements.txt         Generated from uv.lock (do not edit by hand)
Dockerfile               Image used by the dev container, the API and the UI
compose.yaml             Runs the API and the UI together
```

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

### Option 1: Dev container (recommended)

1. Open the repository in VS Code with the **Dev Containers** extension installed.
2. Click the remote button in the bottom-left corner and select **Reopen in Container**.

How the container works:

- **Your project folder is mounted live at `/workspace`.** Edits in the
  container show up on your drive and the other way round. Rebuilding does not
  delete your files.
- **Packages and Git hooks are installed on every start.** The container runs
  `uv sync` and `pre-commit install` each time it starts, so after a `git pull`
  you only need to restart it to get teammates' new packages.
- **Packages live in `/opt/venv`.** Choose `/opt/venv/bin/python` as the
  notebook kernel.
- **Port 8000 is forwarded**, so the API is reachable from your browser at
  http://localhost:8000.
- **Commit from the container terminal.** Some Git hooks need uv, which is
  installed in the container.

### Option 2: Local

```bash
uv sync                       # creates .venv with the exact locked versions
uv run pre-commit install     # installs the Git hooks (once per clone)
```

Without uv, use the generated `requirements.txt`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate     # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
pre-commit install
```

Choose the project's `.venv` as the notebook kernel.

## Managing packages

Packages are managed with uv, not pip.

| Task | Command |
|---|---|
| Add a package | `uv add seaborn` |
| Add a specific version | `uv add "scikit-learn==1.5.2"` |
| Remove a package | `uv remove seaborn` |
| Upgrade one package | `uv lock --upgrade-package pandas && uv sync` |
| Get teammates' new packages | `uv sync` (or restart the container) |

**Don't use `pip install` or `uv pip install`.** They don't record the package,
and the next `uv sync` removes it.

When you add or remove a package, commit `pyproject.toml`, `uv.lock` and
`requirements.txt` together. If the pre-commit hook updates `requirements.txt`,
the commit stops: run `git add requirements.txt` and commit again. A Git hook
also runs `uv sync` after every `git pull`, `git checkout` and rebase.

A saved model only loads with the scikit-learn version that trained it.
`uv.lock` keeps that version the same for everyone.

> **Build fails with a `gcc` or `cc` error after `uv add`?** The package needs
> compiling and the image has no C compiler. Add
> `RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*`
> to the `Dockerfile` before the `uv sync` line.

## Training

1. Download the dataset and create the shared train/test split (needs Kaggle
   credentials, details in [`data/README.md`](data/README.md)):
   ```bash
   uv run python -m notebooks.lib.data.download
   uv run python -m notebooks.lib.data.splitting
   ```
2. Run the notebooks in `notebooks/` (see [`notebooks/README.md`](notebooks/README.md)).

The model files used by the API are listed in `MODEL_FILES` in
`app/predictor.py`. Re-save them after changing dependency versions or the code
of any custom class they use.

## Run the app

### In the dev container or locally

In one terminal:

```bash
uv run uvicorn app.main:app --reload
```

In another:

```bash
uv run streamlit run ui/streamlit_app.py --server.headless true
```

- API documentation: http://localhost:8000/docs
- Streamlit interface: http://localhost:8501 (in the dev container, forward
  port 8501 from VS Code's **Ports** tab if it does not open automatically)

The interface connects to `http://localhost:8000` by default. Set `API_URL` to
change it. `--server.headless true` skips Streamlit's first-run email prompt,
which otherwise stops the UI from starting.

### With Docker Compose

Run this on your own machine, not inside the dev container. The saved models
must be present in `models/` before building.

```bash
docker compose up --build
```

- Streamlit interface: http://localhost:8501
- API documentation: http://localhost:8000/docs

The same image is used for development and production. It starts the API with
`uvicorn` on port 8000 and has a health check that calls `/health`.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` when the API is running |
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

## Tests

```bash
uv run pytest
```

`tests/test_models.py` includes a performance gate that checks each deployed
model against the held-out test scores in the report. It is skipped when the
dataset and split are not downloaded.

## CI/CD

[`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml) runs on every pull
request and every push to `main`:

1. **Tests and model checks:** `uv run pytest`, including the performance gate
   when the Kaggle secrets are set.
2. **Docker build and smoke test:** starts the API and UI with Docker Compose and
   calls `/health`, `/predict` and the Streamlit health endpoint.
3. **Deploy to AWS EC2:** manual only (Actions tab → CI/CD → Run workflow on
   `main`), after both jobs above pass.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the branch, commit and pull request
workflow.
