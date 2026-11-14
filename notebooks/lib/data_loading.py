from pathlib import Path
import pandas as pd

from notebooks.lib.config import (
    TARGET,
    ID_COLUMN,
    DATA_DIR,
)


def load_dataset(name):
    df = pd.read_csv(DATA_DIR / name)

    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    y = df.pop(TARGET) if TARGET in df.columns else None

    df = df.drop(columns=[ID_COLUMN], errors="ignore")

    return df, y