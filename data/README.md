# Local datasets

Put downloaded datasets in this directory. Dataset files are excluded from Git and Docker builds, so they stay on your machine and do not increase the size of the repository or application image. Only Markdown (`.md`) files directly in `data/` are tracked by Git; everything else here, including subfolders such as `data/splits/`, is ignored.

For a Kaggle dataset, configure the Kaggle CLI credentials on your machine, then download the dataset into this directory from the repository root:

```bash
kaggle datasets download -d <owner>/<dataset-slug> -p data
```

Replace `<owner>/<dataset-slug>` with the dataset's identifier from its Kaggle URL. If Kaggle downloads a ZIP file, extract it under `data/`. In notebooks, load files using paths such as `data/<filename>.csv`, starting Jupyter from the repository root.

## Downloading the Social media impact dataset

The dataset used for exploration, training and testing is [Impact of Social Media on Life](https://www.kaggle.com/datasets/harishyadav0506/impact-of-social-media-on-life). It is not committed to the repo.

Both download options below need Kaggle API credentials. The `kaggle` package itself is included in `requirements.txt`.

### Setting up Kaggle API credentials

You only need to do this once per machine.

1. **Get an API token.** Sign in to [kaggle.com](https://www.kaggle.com), open your [account settings](https://www.kaggle.com/settings), scroll to the **API** section and create a new token. Your browser downloads a file called `kaggle.json` that looks like this:

   ```json
   {"username": "your-kaggle-username", "key": "0123456789abcdef0123456789abcdef"}
   ```

2. **Make the token available** by moving the downloaded file into a `.kaggle` folder in the root directory and make it readable only by you:

    ```bash
    mkdir -p ~/.kaggle
    mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
    chmod 600 ~/.kaggle/kaggle.json
    ```

    On Windows (outside WSL), the file goes in `C:\Users\<your-windows-user>\.kaggle\kaggle.json`. If you work in WSL or the dev container, put it in the Linux home directory (`~/.kaggle/`), not the Windows one.

3. **Check that it works:**

    ```bash
    kaggle datasets list -s "impact of social media"
    ```

    If you get a list of datasets, you're set up. An authentication error means the file is in the wrong place or a variable is misspelled.

Never commit `kaggle.json` or your key to the repository.

### Downloading

Run either command from the project root. Both save `data/Social_media_impact_on_life.csv`.

#### Option A: download script

The script lives at `notebooks/lib/download_dataset.py`. Run it as a module so that it can import `notebooks.lib.config`:

```bash
python -m notebooks.lib.download_dataset
```

The download folder and filename come from `DATA_DIR` and `DEFAULT_DATASET_NAME` in `notebooks/lib/config.py`; change them there rather than in the script.

The script skips the download if the CSV is already present. To download it again and overwrite the existing file, add `--force`:

```bash
python -m notebooks.lib.download_dataset --force
```

#### Option B: Kaggle CLI

```bash
kaggle datasets download -d harishyadav0506/impact-of-social-media-on-life -p data --unzip
```
