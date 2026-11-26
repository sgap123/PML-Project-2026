"""Starter pattern for implementing a classifier and BaseModel wrapper.

The classifier works on already-preprocessed features. Keep preprocessing in
BaseModel. Replace the NotImplementedError lines with the learning algorithm
before fitting a model.

Example:
    model = ClassificationModelTemplate()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

Each instance can receive its own preprocessor:
    model = ClassificationModelTemplate(preprocessor=my_preprocessor)
"""

from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from notebooks.lib.models.base import BaseModel


class ClassificationEstimator(ClassifierMixin, BaseEstimator):
    """Pure classification algorithm; receives transformed features."""

    def __init__(self) -> None:
        pass

    def fit(self, X: Any, y: Any) -> Self:
        X, y = check_X_y(
            X,
            y,
            accept_sparse=True,
            dtype=np.float64,
        )

        # TODO: learn the classifier, set classes_, and store learned attributes.
        raise NotImplementedError(
            "Implement the classifier's fit() and set classes_."
        )

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self)
        X = check_array(X, accept_sparse=True, dtype=np.float64)

        # TODO: return one class label for each row in X.
        raise NotImplementedError("Implement the classifier's predict().")

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return probabilities ordered by classes_ for each row in X."""
        check_is_fitted(self)
        X = check_array(X, accept_sparse=True, dtype=np.float64)

        # TODO: return an array with shape (n_samples, n_classes).
        raise NotImplementedError(
            "Implement probability estimates or remove this method if unsupported."
        )


class ClassificationModelTemplate(BaseModel):
    """Preprocessing-aware wrapper around the pure classification estimator."""

    estimator = ClassificationEstimator()
