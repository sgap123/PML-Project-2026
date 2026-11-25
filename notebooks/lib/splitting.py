import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from notebooks.lib.config import (
    DEFAULT_DATASET_NAME,
    DEFAULT_TARGET,
    RANDOM_SEED,
    SPLIT_DIR,
)
from notebooks.lib.data_loading import load_dataset


def generate_split(
    test_size=0.2, random_state=RANDOM_SEED, dataset_name=DEFAULT_DATASET_NAME
):
    X, y = load_dataset(name=dataset_name, target=DEFAULT_TARGET)

    indices = np.arange(len(X))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(SPLIT_DIR / "train_idx.npy", train_idx)
    np.save(SPLIT_DIR / "test_idx.npy", test_idx)

    print(f"Training samples: {len(train_idx)}")
    print(f"Testing samples: {len(test_idx)}")
    print(f"Split saved to: {SPLIT_DIR}")


def get_train_test_split(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return the shared, reproducible train/test split.

    Returns:
        (X_train, X_test, y_train, y_test)
    """

    train_idx = np.load(SPLIT_DIR / "train_idx.npy")
    test_idx = np.load(SPLIT_DIR / "test_idx.npy")

    return (
        X.iloc[train_idx],
        X.iloc[test_idx],
        y.iloc[train_idx],
        y.iloc[test_idx],
    )


if __name__ == "__main__":
    generate_split()
