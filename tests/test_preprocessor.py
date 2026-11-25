import joblib
import numpy as np
import pandas as pd
import pytest

from notebooks.lib.config import (
    BOOLEAN_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
)
from notebooks.lib.preprocessor import create_preprocessor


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
            for feature, levels in NOMINAL_FEATURES.items()
        }
    )
    values.update(
        {
            feature: [levels[0], levels[-1], levels[0]]
            for feature, levels in ORDINAL_FEATURES.items()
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
        nominal_features=NOMINAL_FEATURES,
        ordinal_features=ORDINAL_FEATURES,
        boolean_features=BOOLEAN_FEATURES,
    )
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == rows
    assert np.isfinite(transformed).all()

    artifact_path = tmp_path / "preprocessor.joblib"
    joblib.dump(preprocessor, artifact_path)
    restored = joblib.load(artifact_path)
    np.testing.assert_allclose(restored.transform(X), transformed)
