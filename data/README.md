# Prepare the data

Every developer needs the dataset and shared split indices locally before
running training notebooks. These files are excluded from Git and Docker; only
this README is tracked in `data/`.

Run the commands below from the repository root. Install dependencies first
if needed:

```bash
pip install -r requirements.txt
```

Both download options require Kaggle API credentials. Configure them as
`~/.kaggle/kaggle.json` or set `KAGGLE_USERNAME` and `KAGGLE_KEY`. Never commit
your credentials.

## 1. Download the dataset

The [Impact of Social Media on Life dataset](https://www.kaggle.com/datasets/harishyadav0506/impact-of-social-media-on-life)
is saved as `data/Social_media_impact_on_life.csv`.

**Option A — project script** (skips the download if the CSV already exists):

```bash
python -m notebooks.lib.data.download
```

To download it again and overwrite the existing CSV:

```bash
python -m notebooks.lib.data.download --force
```

**Option B — Kaggle CLI:**

```bash
kaggle datasets download -d harishyadav0506/impact-of-social-media-on-life -p data --unzip
```

## 2. Generate the shared split indices

After the CSV is present, generate the shared 80/20 train/test split:

```bash
python -m notebooks.lib.data.splitting
```

This stratifies on `overall_impact`, uses the fixed seed from
[`notebooks/config.py`](../notebooks/config.py), and writes:

```text
data/
├── Social_media_impact_on_life.csv
└── splits/
    ├── train_idx.npy
    └── test_idx.npy
```

All target notebooks use these same row indices. Keep the dataset row order
unchanged; regenerate the split only if the dataset or split settings change.
