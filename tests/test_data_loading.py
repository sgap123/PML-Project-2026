import pandas as pd
import pytest

from notebooks.lib.data import loading as data_loading
from notebooks.config import ID_COLUMN, INPUT_FEATURES, NUMERIC_FEATURES, TARGETS


TARGET_VALUES = {
    "overall_impact": ["Negative", "Beneficial"],
    "mental_health_index": [40, 60],
    "academic_performance_gpa": [2.5, 3.5],
    "perceived_stress_score": [20, 10],
}


@pytest.fixture
def dataset_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loading, "DATA_DIR", tmp_path)

    data = {feature: [1, 2] for feature in NUMERIC_FEATURES}
    data.update(
        {
            feature: ["value-1", "value-2"]
            for feature in INPUT_FEATURES
            if feature not in NUMERIC_FEATURES
        }
    )

    data.update(
        {
            **TARGET_VALUES,
            ID_COLUMN: [101, 102],
        }
    )
    pd.DataFrame(data).to_csv(tmp_path / "sample.csv", index=False)
    return "sample.csv"


@pytest.mark.parametrize("target", TARGETS)
def test_load_dataset_excludes_all_targets_from_predictors(dataset_csv, target):
    X, y = data_loading.load_dataset(dataset_csv, target=target)

    assert X.columns.tolist() == INPUT_FEATURES
    assert set(X.columns).isdisjoint(TARGETS)
    assert ID_COLUMN not in X.columns
    assert y.name == target
    assert y.tolist() == TARGET_VALUES[target]
    assert len(X) == len(y) == 2


def test_load_dataset_rejects_unknown_target(dataset_csv):
    with pytest.raises(ValueError, match="Unknown target"):
        data_loading.load_dataset(dataset_csv, target="unknown_target")


def test_load_raw_dataset_preserves_targets_and_id(dataset_csv):
    raw_data = data_loading.load_raw_dataset(dataset_csv)

    assert set(TARGETS).issubset(raw_data.columns)
    assert ID_COLUMN in raw_data.columns
    assert set(INPUT_FEATURES).issubset(raw_data.columns)


def test_load_dataset_rejects_missing_target_column(dataset_csv, tmp_path):
    dataset = pd.read_csv(tmp_path / dataset_csv).drop(columns=["overall_impact"])
    dataset.to_csv(tmp_path / dataset_csv, index=False)

    with pytest.raises(ValueError, match="Target column .* is missing"):
        data_loading.load_dataset(dataset_csv, target="overall_impact")


def test_load_dataset_rejects_missing_input_feature(dataset_csv, tmp_path):
    missing_feature = INPUT_FEATURES[0]
    dataset = pd.read_csv(tmp_path / dataset_csv).drop(columns=[missing_feature])
    dataset.to_csv(tmp_path / dataset_csv, index=False)

    with pytest.raises(ValueError, match="Missing input feature columns"):
        data_loading.load_dataset(dataset_csv, target="overall_impact")
