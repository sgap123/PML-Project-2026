from typing import Any, Self

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from notebooks.lib.base_model import BaseModel


class LinearRegressionEstimator(RegressorMixin, BaseEstimator):
    """Ordinary least squares estimator using the normal equations."""

    def __init__(self, *, fit_intercept: bool = True) -> None:
        self.fit_intercept = fit_intercept

    def fit(self, X: Any, y: Any) -> Self:
        X, y = check_X_y(
            X,
            y,
            accept_sparse=True,
            dtype=np.float64,
            y_numeric=True,
        )

        if sparse.issparse(X):
            X = X.toarray()

        self.n_features_in_ = X.shape[1]

        if self.fit_intercept:
            X = np.column_stack([np.ones(X.shape[0]), X])
        else:
            X = np.asarray(X)

        coefficients = np.linalg.pinv(X.T @ X) @ X.T @ y

        if self.fit_intercept:
            self.intercept_ = float(coefficients[0])
            self.coef_ = coefficients[1:]
        else:
            self.coef_ = coefficients
            self.intercept_ = 0.0

        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, attributes=["coef_", "intercept_"])
        X = check_array(X, accept_sparse=True, dtype=np.float64)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} transformed features; "
                f"received {X.shape[1]}."
            )

        return np.asarray(X @ self.coef_).reshape(-1) + self.intercept_


class LinearRegressionModel(BaseModel):
    """Custom linear regression with shared preprocessing and feature checks."""

    def __init__(
        self,
        *,
        preprocessor: BaseEstimator | None = None,
        fit_intercept: bool = True,
    ) -> None:
        super().__init__(
            estimator=LinearRegressionEstimator(fit_intercept=fit_intercept),
            preprocessor=preprocessor,
        )
