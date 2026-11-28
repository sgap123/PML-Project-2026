# Dev Container Update

The dev container has been updated. Read this before you rebuild, or you might lose work.

- [What changed](#what-changed)
- [How to rebuild without losing work](#how-to-rebuild-without-losing-work)
- [How to use the new container](#how-to-use-the-new-container)

---

## What changed

### 1. Your project folder is now live in the container
**Before:** VS Code opened `/workspace`, which was a copy baked into the image. Edits never reached your drive, and **Rebuild Container deleted everything not pushed to GitHub**.

**Now:** your project folder on your drive is mounted at `/workspace`. It is the same folder, not a copy.
- Edit in the container and the change shows up on your drive.
- Drag files into the folder in File Explorer and they show up in the container.
- Rebuilding no longer deletes your files.

### 2. uv replaces pip
[uv](https://docs.astral.sh/uv/) now manages Python packages.

| File | What it does |
|---|---|
| `pyproject.toml` | The list of packages we need. |
| `uv.lock` | The exact version of every package. Everyone gets the same versions. |
| `requirements.txt` | Made from `uv.lock` automatically. **Don't edit it by hand.** |

No more `pip freeze`. `uv add <package>` installs a package and records it in one step.

### 3. One image for dev and prod
The same image runs the notebooks, the tests and the API. Packages live in `/opt/venv`, outside the project folder.

### 4. Packages sync on every start
The container runs `uv sync` every time it starts. If a teammate adds a package and you `git pull`, just restart the container.

### 5. Other fixes
- Added missing packages: `scipy`, `kagglehub`, `matplotlib`, `seaborn`, `pytest`.
- Git is installed from apt, so rebuilds are much faster.
- A pre-commit hook keeps `requirements.txt` up to date.
- `.dockerignore` now skips `.git`, caches and PDFs, so builds are smaller.
- The image has a health check on `/health`.
- Removed settings that did nothing.

### Files changed
`Dockerfile`, `.devcontainer/devcontainer.json`, `pyproject.toml` (new), `uv.lock` (new), `requirements.txt`, `.pre-commit-config.yaml` (new), `.dockerignore`, `.gitignore`

---

## How to rebuild without losing work

In the old setup, your latest work is **inside the container**, not on your drive. Follow these steps in order.

### Step 1: Push your work from the old container
Open a terminal in your current container and run:

```bash
cd /workspace
git status                 # see what's changed
git add -A
git commit -m "wip: save work before container update"
git push
git status -sb             # first line must NOT say [ahead N]
```

If `git push` fails, use Step 2 to copy everything out instead.

### Step 2: Copy anything not in Git to your drive
Some files are ignored by Git, like the dataset in `data/`. Copy them out, or they'll be lost.

In the **old container**, your drive's project folder is at `/workspaces/<your folder name>`. Run:

```bash
ls /workspaces/            # find your folder name
cp -r /workspace/data "/workspaces/<your folder name>/"
```

**Fallback (copies everything):** in PowerShell on Windows, run:

```powershell
docker ps -a                                   # find your container name
docker cp "<container name>:/workspace/." "D:\backup-workspace"
```

Then check `D:\backup-workspace` has your latest files.

### Step 3: Get the new setup on your drive
In PowerShell, in your project folder:

```powershell
git status                 # commit or stash anything listed first
git fetch origin
git checkout <branch>      # the branch with the container update
git pull
```

### Step 4: Rebuild
1. Close VS Code.
2. In Docker Desktop, stop and delete your old container for this project.
3. Open the project folder in VS Code.
4. Press `Ctrl+Shift+P` and run **Dev Containers: Rebuild and Reopen in Container**.

The first build takes a few minutes.

### Step 5: Check it works
In the container terminal:

```bash
touch test.txt             # this file should appear on your drive
rm test.txt
uv run pytest              # tests should run
```

Then open a notebook and run a cell. Choose `/opt/venv/bin/python` as the kernel if VS Code asks.

---

## How to use the new container

### Packages

| Task | Command |
|---|---|
| Add a package | `uv add seaborn` |
| Add a specific version | `uv add "scikit-learn==1.5.2"` |
| Remove a package | `uv remove seaborn` |
| Upgrade one package | `uv lock --upgrade-package pandas && uv sync` |
| Get teammates' new packages | `uv sync` (or restart the container) |

**Don't use `pip install` or `uv pip install`.** They don't record the package, and `uv sync` removes it on the next start.

### Committing
- Commit from the **container terminal**. The pre-commit hook needs uv, which isn't on Windows.
- When you add or remove a package, commit `pyproject.toml`, `uv.lock` and `requirements.txt` together.
- If the hook changes `requirements.txt`, the commit stops. Run `git add requirements.txt` and commit again.

### Running things

| Task | Command |
|---|---|
| Run the API | `uvicorn app.main:app --reload --port 8000` |
| Run tests | `pytest` |
| Download the dataset | `python notebooks/lib/download_dataset.py` |

The API is forwarded to http://localhost:8000.

### Daily habits
1. Start of a session: `git pull`, then `uv sync`.
2. Work on a feature branch, not `main`.
3. Commit small and often.
4. **Push at the end of every session.** Your files are safe on your drive now, but only pushed work survives a broken laptop.

### Troubleshooting

| Problem | Fix |
|---|---|
| VS Code can't connect to Docker | Wait until Docker Desktop says "Engine running", then run **Developer: Reload Window**. |
| A package is missing | Run `uv sync`. If it's still missing, `uv add` it. |
| Notebook can't find a package | Choose `/opt/venv/bin/python` as the kernel. |
| Changes on your drive don't show in the container | Check that Docker Desktop > Bind mounts shows your folder mapped to `/workspace`. If not, rebuild. |
