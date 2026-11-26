import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.dummy import DummyClassifier, DummyRegressor

from notebooks.lib.models.base import BaseModel
from notebooks.config import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    INPUT_FEATURES,
    NUMERIC_FEATURES,
)
from notebooks.lib.models.regression.linear_regression import (
    LinearRegressionEstimator,
    LinearRegressionModel,
)
from notebooks.lib.preprocessing import create_preprocessor
from notebooks.lib.models.classification.random_forest import (
    RandomForestClassifierModel,
)


class MeanModel(BaseModel):
    estimator = DummyRegressor(strategy="mean")


def feature_frame(rows=6):
    values = {
        feature: np.arange(18, 18 + rows)
        for feature in NUMERIC_FEATURES
    }
    values.update(
        {
            feature: [levels[index % len(levels)] for index in range(rows)]
            for feature, levels in CATEGORICAL_FEATURES.items()
        }
    )
    values.update(
        {
            feature: [bool(index % 2) for index in range(rows)]
            for feature in BOOLEAN_FEATURES
        }
    )
    return pd.DataFrame(values)


def default_preprocessor(*, scale_numeric=False):
    return create_preprocessor(scale_numeric=scale_numeric)


def test_base_model_fits_preprocessor_and_exports_predictable_pipeline(tmp_path):
    X = feature_frame().loc[:, ::-1]
    y = pd.Series(np.arange(len(X), dtype=float))
    model = MeanModel()

    with pytest.raises(RuntimeError, match="fit"):
        model.save(tmp_path / "artifacts" / "model.joblib")

    model.fit(X, y)

    predictions = model.predict(X)
    assert predictions.shape == (len(X),)
    fitted_preprocessor = model.to_pipeline().named_steps["preprocessor"]
    assert fitted_preprocessor.feature_names_in_.tolist() == INPUT_FEATURES

    artifact_path = model.save(tmp_path / "artifacts" / "model.joblib")
    restored_pipeline = joblib.load(artifact_path)
    restored_predictions = restored_pipeline.predict(X.loc[:, INPUT_FEATURES])
    np.testing.assert_allclose(restored_predictions, predictions)


def test_base_model_accepts_custom_preprocessor_per_instance():
    custom_preprocessor = default_preprocessor(scale_numeric=True)
    first_model = MeanModel(preprocessor=custom_preprocessor)
    second_model = MeanModel(preprocessor=custom_preprocessor)

    first_preprocessor = first_model._pipeline.named_steps["preprocessor"]
    second_preprocessor = second_model._pipeline.named_steps["preprocessor"]

    assert first_preprocessor is not custom_preprocessor
    assert first_preprocessor is not second_preprocessor
    numeric_pipeline = first_preprocessor.get_params()["transformers"][0][1]
    assert numeric_pipeline.steps[-1][0] == "scaler"


def test_base_model_clones_class_level_estimator_per_instance():
    first_model = MeanModel()
    second_model = MeanModel()

    first_estimator = first_model._pipeline.named_steps["estimator"]
    second_estimator = second_model._pipeline.named_steps["estimator"]

    assert first_estimator is not MeanModel.estimator
    assert first_estimator is not second_estimator


def test_base_model_requires_estimator():
    with pytest.raises(TypeError, match="define an estimator"):
        BaseModel()


def test_linear_regression_model_uses_its_class_level_estimator():
    X = feature_frame()
    model = LinearRegressionModel().fit(X, np.arange(len(X), dtype=float))

    assert model.predict(X).shape == (len(X),)
    assert isinstance(
        model.to_pipeline().named_steps["estimator"],
        LinearRegressionEstimator,
    )


def test_linear_regression_model_uses_custom_preprocessor():
    X = feature_frame()
    y = pd.Series(np.arange(len(X), dtype=float))
    preprocessor = default_preprocessor(scale_numeric=True)
    model = LinearRegressionModel(
        estimator=LinearRegressionEstimator(fit_intercept=False),
        preprocessor=preprocessor,
    )
    assert isinstance(model, BaseModel)
    model.fit(X, y)

    assert isinstance(
        model.to_pipeline().named_steps["estimator"],
        LinearRegressionEstimator,
    )
    assert model.predict(X).shape == (len(X),)
    numeric_pipeline = model.to_pipeline().named_steps["preprocessor"]
    numeric_transformer = numeric_pipeline.get_params()["transformers"][0][1]
    assert numeric_transformer.steps[-1][0] == "scaler"


def test_random_forest_classifier_model_predicts_labels_and_probabilities():
    X = feature_frame()
    y = pd.Series(["Negative", "Neutral", "Beneficial"] * 2)
    model = RandomForestClassifierModel().fit(X, y)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    assert predictions.shape == (len(X),)
    assert probabilities.shape == (len(X), 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


@pytest.mark.parametrize("use_sparse_input", [False, True])
def test_custom_linear_regression_recovers_coefficients(use_sparse_input):
    X = np.arange(4, dtype=float).reshape(-1, 1)
    if use_sparse_input:
        X = csr_matrix(X)
    y = np.array([3, 5, 7, 9], dtype=float)

    estimator = LinearRegressionEstimator().fit(X, y)

    np.testing.assert_allclose(estimator.coef_, [2.0], atol=1e-8)
    assert estimator.intercept_ == pytest.approx(3.0, abs=1e-8)
    np.testing.assert_allclose(estimator.predict(X), y, atol=1e-8)


def test_base_model_rejects_missing_unexpected_and_duplicate_columns():
    X = feature_frame()
    model = MeanModel()

    with pytest.raises(ValueError, match="Missing"):
        model.fit(X.drop(columns=[INPUT_FEATURES[0]]), np.arange(len(X)))

    with pytest.raises(ValueError, match="unexpected"):
        model.fit(X.assign(overall_impact="Neutral"), np.arange(len(X)))

    duplicate_columns = pd.concat([X, X[[INPUT_FEATURES[0]]]], axis=1)
    with pytest.raises(ValueError, match="duplicates"):
        model.fit(duplicate_columns, np.arange(len(X)))


def test_base_model_validates_prediction_input_and_requires_fit():
    X = feature_frame()
    model = MeanModel()

    with pytest.raises(RuntimeError, match="fit"):
        model.predict(X)

    model.fit(X, np.arange(len(X)))

    with pytest.raises(ValueError, match="unexpected"):
        model.predict(X.assign(mental_health_index=50))


def test_base_model_requires_dataframe_input():
    model = MeanModel()

    with pytest.raises(TypeError, match="DataFrame"):
        model.fit(np.ones((2, len(INPUT_FEATURES))), np.array([0, 1]))


def test_predict_proba_is_available_only_when_supported():
    X = feature_frame()
    classifier = BaseModel(estimator=DummyClassifier(strategy="prior"))
    classifier.fit(X, pd.Series(["Negative", "Beneficial"] * 3))

    probabilities = classifier.predict_proba(X)

    assert probabilities.shape == (len(X), 2)

    regressor = MeanModel().fit(X, np.arange(len(X)))
    with pytest.raises(NotImplementedError, match="predict_proba"):
        regressor.predict_proba(X)
