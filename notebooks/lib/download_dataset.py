"""Download the "Impact of Social Media on Life" dataset from Kaggle into data/.

Usage (from the repository root):

    python -m notebooks.lib.download_dataset            # skip if the CSV already exists
    python -m notebooks.lib.download_dataset --force    # re-download and overwrite

The target directory and filename come from notebooks.lib.config
(DATA_DIR and DEFAULT_DATASET_NAME).

Requires Kaggle API credentials: either ~/.kaggle/kaggle.json or the
KAGGLE_USERNAME and KAGGLE_KEY environment variables.
"""

import argparse
import sys
from pathlib import Path

from notebooks.lib.config import DATA_DIR, DEFAULT_DATASET_NAME

DATASET_SLUG = "harishyadav0506/impact-of-social-media-on-life"


def download(force: bool = False) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = DATA_DIR / DEFAULT_DATASET_NAME
    if target.exists() and not force:
        print(f"Dataset already present at {target} (use --force to re-download).")
        return target

    try:
        # Importing the kaggle package authenticates immediately and raises
        # if no credentials are configured.
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit(
            "The kaggle package is not installed. Run: pip install -r requirements.txt"
        )
    except (OSError, ValueError) as exc:
        sys.exit(
            f"Kaggle authentication failed: {exc}\n" "Set up ~/.kaggle/kaggle.json."
        )

    api = KaggleApi()
    api.authenticate()

    print(f"Downloading {DATASET_SLUG} into {DATA_DIR} ...")
    api.dataset_download_files(
        DATASET_SLUG, path=str(DATA_DIR), unzip=True, force=force, quiet=False
    )

    if not target.exists():
        sys.exit(
            f"Download finished but {DEFAULT_DATASET_NAME} was not found in {DATA_DIR}."
        )

    print(f"Saved {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download even if the CSV already exists",
    )
    args = parser.parse_args()
    download(force=args.force)


if __name__ == "__main__":
    main()
