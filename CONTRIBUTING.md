# Contributing to FastAPI Machine Learning Service

Thank you for your interest in contributing to this project! Following these guidelines helps ensure a smooth, efficient, and highly organized development process for everyone.

## 🤝 Code of Conduct

By participating in this project, you agree to maintain a professional, welcoming, and collaborative environment. Please treat all contributors with respect.

---

## 🏗️ Git Branch & Nomenclature Standards

To keep our repository tracking clean and readable, always use the following naming structures when creating branches, writing tests, or adding components.

### 1. Branch Naming Conventions

Always prefix your branch name with the type of work being done, followed by a short descriptive slug in lowercase with hyphens:

- **Features:** `feat/feature-name` (e.g., `feat/stress-score-imputer`)
- **Bug Fixes:** `fix/bug-name` (e.g., `fix/gpa-schema-null`)
- **Tests:** `test/test-target` (e.g., `test/inference-pipeline`)
- **Documentation:** `docs/topic` (e.g., `docs/update-readme`)
- **Refactoring:** `refactor/component` (e.g., `refactor/pipeline-loading`)

### 2. Create a Separate Branch for Every Piece of Work

Do not make changes directly on `main`. For each feature, fix, documentation update, or other task, start a new branch from the latest `main` branch. Keep each branch focused on one task, and open a pull request from that branch when the work is ready.

For example:

```bash
git switch main
git pull origin main
git switch -c feat/stress-score-imputer
```

Git hooks in `.pre-commit-config.yaml` enforce this. Committing on `main` and pushing to `main` (including `git push origin <branch>:main`) are both blocked. The devcontainer installs the hooks every time it starts. Outside the container, run `pre-commit install` once. Don't use `--no-verify` to get around them.

After the pull request is merged, switch back to `main` and update it before creating a separate branch for your next task:

```bash
git switch main
git pull origin main
git switch -c fix/gpa-schema-null
```

### 3. Feature & Pipeline Component Nomenclature

When adding features or preprocessing steps for our _Social Media Impact_ models, align your variables and pipelines exactly with the schema naming conventions:

- **Behavioral Variables:** Capitalized snake case matching the dataset (e.g., `Daily_Usage_Hours`, `Sleep_Quality_Score`).
- **Categorical Transformers:** Named using the suffix `_transformer` or `_encoder` (e.g., `cat_transformer`, `platform_onehot`).

### 4. Test File & Function Nomenclature

We use structured testing names so failures can be traced instantly.

- **Test Files:** Must reside in a `tests/` directory and use the `test_*.py` prefix (e.g., `tests/test_pipeline.py`).
- **Test Functions:** Must be lowercase, prefixed with `test_`, and follow a `test_[component]_[scenario]_[expected_outcome]` pattern.
  - _Example:_ `def test_pipeline_missing_stress_score_applies_median_imputation():`
  - _Example:_ `def test_schema_invalid_gpa_raises_validation_error():`

---

## 📝 Structured Commit Message Guidelines

We strictly enforce the **Conventional Commits** specification. This allows automated changelog generation and makes the repository history easy to audit.

Commit messages must follow this structural layout:

```text
<type>(<scope>): <short description in imperative present tense>
```

### Allowed Types (`<type>`)

- **`feat`**: A new feature or ML pipeline component (e.g., adding a new model or preprocessor step).
- **`fix`**: A bug fix (e.g., fixing a crash when inputs contain null values).
- **`test`**: Adding missing tests, restructuring test setups, or fixing broken assertions.
- **`docs`**: Documentation-only changes (like updating this file or the `README.md`).
- **`refactor`**: Code changes that neither fix a bug nor add a feature (e.g., optimizing imports).
- **`chore`**: Updating build tasks, package manager dependencies, or devcontainer environments.

### Examples of Good Commits:

- `feat(pipeline): add simpleimputer step for perceived stress scores`
- `fix(schema): allow gpa to accept null types for survey completeness`
- `test(endpoints): assert health route returns 200 status code`
- `docs(contributing): implement strict conventional commit standards`

---

## 🚀 How to Contribute

### 1. Standard Pull Request (PR) Workflow

1. **Fork the repository** if needed, then create a new branch from the latest `main` using the strict branch nomenclature. Never commit task changes directly to `main`:
   ```bash
   git switch main
   git pull origin main
   git switch -c feat/your-feature-name
   ```
2. **Make your changes** following the code formatting and naming guidelines.
3. **Write corresponding tests** matching our test function naming structure.
4. **Commit your changes** using the strict Conventional Commit rules.
5. **Push to your branch** and submit a Pull Request against our `main` branch.

### 2. Pre-PR Checklist

Before marking your Pull Request as ready for review, make sure:

1. The app starts successfully within your local environment or `.devcontainer`.
2. The `/health` endpoint responds with a status code of `200`.
3. The production `Dockerfile` builds cleanly without any broken layers.
