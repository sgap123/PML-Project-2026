import pandas as pd

from notebooks.config import (
    INPUT_FEATURES,
    TARGETS,
    DATA_DIR,
)


def load_raw_dataset(name: str) -> pd.DataFrame:
    """Load a CSV with normalized column names, preserving all columns."""
    df = pd.read_csv(DATA_DIR / name)
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )
    return df


def load_dataset(name: str, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load one target and only the configured input features from a CSV.

    CAREFUL!! some of the targets (academic_performance_gpa, perceived_stress_score) have missing values, 
    we should exclude these samples from training and testing (it is done when splitting)
    """
    df = load_raw_dataset(name)

    if target not in TARGETS:
        raise ValueError(f"Unknown target {target!r}; expected one of {TARGETS}.")

    if target not in df.columns:
        raise ValueError(f"Target column {target!r} is missing from {name!r}.")

    missing_features = [
        feature for feature in INPUT_FEATURES if feature not in df.columns
    ]
    if missing_features:
        raise ValueError(f"Missing input feature columns in {name!r}: {missing_features}")

    X = df.loc[:, INPUT_FEATURES].copy()
    y = df[target].copy()
    return X, y