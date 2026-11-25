import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import OneHotEncoder

from notebooks.lib.config import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    INPUT_FEATURES,
    NUMERIC_FEATURES,
)
from notebooks.lib.preprocessor import create_preprocessor


def test_create_preprocessor_defaults_to_configured_input_features():
    rows = 3
    values = {feature: [1, 2, 3] for feature in NUMERIC_FEATURES}
    values.update(
        {
            feature: [levels[0], levels[-1], levels[0]]
            for feature, levels in CATEGORICAL_FEATURES.items()
        }
    )
    values.update(
        {
            feature: [False, True, False]
            for feature in BOOLEAN_FEATURES
        }
    )
    X = pd.DataFrame(values)

    preprocessor = create_preprocessor()
    transformed = preprocessor.fit_transform(X)
    categorical_encoder = next(
        transformer.named_steps["encoder"]
        for name, transformer, _ in preprocessor.transformers
        if name == "categorical"
    )

    assert preprocessor.feature_names_in_.tolist() == INPUT_FEATURES
    assert isinstance(categorical_encoder, OneHotEncoder)
    assert transformed.shape[0] == rows
    assert np.isfinite(transformed).all()


@pytest.mark.parametrize(
    "boolean_values",
    [
        [True, False, True],
        [True, False, None],
    ],
)
def test_default_preprocessor_handles_boolean_input_and_serializes(
    tmp_path, boolean_values
):
    rows = 3
    values = {feature: [1, 2, 3] for feature in NUMERIC_FEATURES}
    values.update(
        {
            feature: [levels[0], levels[-1], levels[0]]
            for feature, levels in CATEGORICAL_FEATURES.items()
        }
    )
    values.update(
        {
            feature: pd.Series(boolean_values)
            for feature in BOOLEAN_FEATURES
        }
    )
    X = pd.DataFrame(values)

    preprocessor = create_preprocessor(
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        boolean_features=BOOLEAN_FEATURES,
    )
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == rows
    assert np.isfinite(transformed).all()

    artifact_path = tmp_path / "preprocessor.joblib"
    joblib.dump(preprocessor, artifact_path)
    restored = joblib.load(artifact_path)
    np.testing.assert_allclose(restored.transform(X), transformed)
