# Contributing

Following these guidelines keeps `main` working and the history easy to follow
for everyone on the team.

## 🤝 Code of Conduct

By participating in this project, you agree to maintain a professional,
welcoming, and collaborative environment. Please treat all contributors with
respect.

---

## 🔒 Rules for `main`

`main` is what CI tests, what gets deployed and what the final report describes.

- **Never commit or push directly to `main`.** Every change goes through a pull
  request with at least one review.
- **Never force-push `main`** and never rewrite its history (`reset`, `rebase`).
  A force-push deletes teammates' merged work.
- **To undo something that is already on `main`,** revert it on a branch and open
  a pull request:
  ```bash
  git switch main && git pull
  git switch -c fix/revert-<topic>
  git revert <commit>              # for a merged PR: git revert -m 1 <merge commit>
  git push -u origin fix/revert-<topic>
  ```
- **To bring back work that was reverted,** revert the revert on a new branch
  (`git revert <revert commit>`, or `git revert -m 1 <merge commit>` if the revert
  was merged as a PR). Merging or rebasing the original branch does not work,
  because Git treats those commits as already merged.

### Git hooks

Git hooks in [`.pre-commit-config.yaml`](.pre-commit-config.yaml) enforce the
first rule on your machine:

| Hook | What it does |
|---|---|
| `no-commit-to-branch` | Blocks `git commit` while you are on `main` |
| `no-push-to-main` | Blocks pushing to `main`, including `git push origin <branch>:main` and force-pushes |
| `uv-lock`, `uv-export` | Keep `uv.lock` and `requirements.txt` in sync with `pyproject.toml` |
| `uv-sync` | Installs teammates' package changes after a pull, checkout or rebase |

The dev container installs the hooks every time it starts. Outside the
container, run `uv run pre-commit install` once per clone. If you already have a
clone, run it again after pulling a change to `.pre-commit-config.yaml` (or
restart the container).

**Don't use `--no-verify`** to get around the hooks. The hooks only run on your
own machine, so `main` should also be protected on GitHub (Settings → Branches →
require a pull request before merging), which only the repository owner can
set up.

---

## 🏗️ Branches

### 1. Branch naming

Prefix the branch name with the type of work, followed by a short slug in
lowercase with hyphens:

- **Features:** `feat/feature-name` (e.g., `feat/stress-score-imputer`)
- **Bug fixes:** `fix/bug-name` (e.g., `fix/gpa-schema-null`)
- **Tests:** `test/test-target` (e.g., `test/inference-pipeline`)
- **Documentation:** `docs/topic` (e.g., `docs/update-readme`)
- **Refactoring:** `refactor/component` (e.g., `refactor/pipeline-loading`)
- **Tooling and setup:** `chore/topic` (e.g., `chore/pre-commit`)

### 2. One branch per piece of work

For each feature, fix, documentation update, or other task, start a new branch
from the latest `main`. Keep each branch focused on one task.

```bash
git switch main
git pull origin main
git switch -c feat/stress-score-imputer
```

After your pull request is merged, update `main` again before starting the next
branch:

```bash
git switch main
git pull origin main
git switch -c fix/gpa-schema-null
```

---

## 📝 Commit Messages

We use the **Conventional Commits** format so the history is easy to read and
audit:

```text
<type>(<scope>): <short description in imperative present tense>
```

### Types

- **`feat`**: A new feature or ML pipeline component (e.g., a new model or preprocessing step).
- **`fix`**: A bug fix (e.g., fixing a crash when inputs contain null values).
- **`test`**: Adding missing tests, restructuring test setups, or fixing broken assertions.
- **`docs`**: Documentation-only changes (like this file, the `README.md` or the report).
- **`refactor`**: Code changes that neither fix a bug nor add a feature.
- **`chore`**: Build tasks, dependencies, Git hooks, CI or dev container changes.

### Examples

- `feat(pipeline): add simpleimputer step for perceived stress scores`
- `fix(schema): allow gpa to accept null types for survey completeness`
- `test(api): assert health route returns 200 status code`
- `docs(contributing): document the pull request workflow`

---

## 🧩 Code Conventions

- **Feature and target names:** lowercase snake case, exactly as in
  [`notebooks/config.py`](notebooks/config.py) and
  [`app/schemas.py`](app/schemas.py) (e.g., `daily_usage_hours`,
  `sleep_quality_score`, `overall_impact`).
- **Formatting:** [Black](https://black.readthedocs.io/). The dev container
  formats Python files on save.
- **Tests:** in `tests/`, in files named `test_*.py`. Name each test function
  after the component and the expected behaviour so a failure is self-explanatory
  (e.g., `test_missing_values_are_imputed`,
  `test_kmeans_nan_input_raises_value_error`).
- **Packages:** add and remove them with `uv add` / `uv remove`, and commit
  `pyproject.toml`, `uv.lock` and `requirements.txt` together (see the
  [README](README.md#managing-packages)).

### Changing a deployed model

The API serves the models listed in `MODEL_FILES` in
[`app/predictor.py`](app/predictor.py), and the report quotes their scores. If
you retrain, replace or add a deployed model, update in the **same pull
request**:

1. the saved `.joblib` file in `models/<target>/` and, if the file name changed,
   `MODEL_FILES`;
2. [`model_results_comparison.md`](model_results_comparison.md) and the results
   table in the [README](README.md);
3. the affected numbers in [`report/main.tex`](report/main.tex);
4. the score limits in `PERFORMANCE_LIMITS` in
   [`tests/test_models.py`](tests/test_models.py), if they moved.

---

## 🚀 Pull Requests

### 1. Workflow

1. **Create a branch** from the latest `main` (see Branches above).
2. **Make your changes** following the conventions above.
3. **Add or update tests** for what you changed.
4. **Commit** using Conventional Commit messages.
5. **Push your branch** (`git push -u origin <branch>`) and open a pull request
   against `main`.
6. **Get at least one review**, then merge on GitHub.

### 2. Checklist before asking for review

1. `uv run pytest` passes locally.
2. The app starts (`uv run uvicorn app.main:app --reload`) and `/health` returns
   `200`.
3. The CI checks on the pull request are green. CI runs the tests and builds and
   smoke-tests the Docker image with Docker Compose.
4. The pull request only contains changes for its one task. Check the
   **Files changed** tab.
5. If you changed a deployed model, the report, results table and tests are
   updated too (see [Changing a deployed model](#changing-a-deployed-model)).
