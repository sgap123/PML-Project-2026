"""Starter pattern for implementing a regression estimator and BaseModel wrapper.

Example:
    model = RegressionModelTemplate()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

Each instance can receive its own preprocessor:
    model = RegressionModelTemplate(preprocessor=my_preprocessor)

Implement the estimator using already-preprocessed features only. Replace the
NotImplementedError lines with the learning algorithm before fitting a model.
"""

from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from notebooks.lib.models.base import BaseModel


class RegressionEstimator(RegressorMixin, BaseEstimator):
    """Pure regression algorithm; receives transformed features from BaseModel."""

    def __init__(self) -> None:
        pass

    def fit(self, X: Any, y: Any) -> Self:
        X, y = check_X_y(
            X,
            y,
            accept_sparse=True,
            dtype=np.float64,
            y_numeric=True,
        )

        # TODO: fit the regression algorithm and store learned attributes.
        raise NotImplementedError("Implement the regression estimator's fit().")

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self)
        X = check_array(X, accept_sparse=True, dtype=np.float64)

        # TODO: return one numeric prediction for each row in X.
        raise NotImplementedError("Implement the regression estimator's predict().")


class RegressionModelTemplate(BaseModel):
    """Preprocessing-aware wrapper around the pure regression estimator."""

    estimator = RegressionEstimator()
