import numpy as np
import pytest
from sklearn.base import clone

from notebooks.lib.models.multinomial_logistic_regression import MultinomialLogisticRegression


def test_class_weight_uses_original_labels_and_changes_gradient():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array(["Beneficial", "Negative", "Neutral"])
    model = MultinomialLogisticRegression(
        learning_rate=0.3, iterations=1, class_weight={"Negative": 4.0}
    )
    model = clone(model).fit(X, y)

    targets = np.eye(3)[[0, 1, 2]]
    error = (np.full((3, 3), 1 / 3) - targets) * np.array([0.5, 2.0, 0.5])[:, None]
    np.testing.assert_allclose(model.weights_, -0.3 * (X.T @ error) / len(y))
    np.testing.assert_allclose(model.bias_, -0.3 * error.mean(axis=0))


def test_equal_class_weights_preserve_unweighted_results():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array(["Beneficial", "Negative", "Neutral"])
    plain = MultinomialLogisticRegression(iterations=10, l2=0.2).fit(X, y)
    weighted = MultinomialLogisticRegression(
        iterations=10, l2=0.2, class_weight=dict.fromkeys(y, 3.0)
    ).fit(X, y)
    np.testing.assert_allclose(plain.predict_proba(X), weighted.predict_proba(X))


def test_legacy_estimator_without_class_weight_can_be_cloned():
    model = MultinomialLogisticRegression()
    del model.class_weight
    assert clone(model).class_weight is None


@pytest.mark.parametrize("weight", [0.0, -1.0, np.nan, np.inf])
def test_invalid_class_weights_raise(weight):
    X = np.array([[0.0], [1.0]])
    y = np.array(["Beneficial", "Negative"])
    model = MultinomialLogisticRegression(class_weight={"Negative": weight})
    with pytest.raises(ValueError, match="positive and finite"):
        model.fit(X, y)
