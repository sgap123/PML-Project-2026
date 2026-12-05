import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class LinearRegression(RegressorMixin, BaseEstimator):
    """Ordinary least squares: find coefficients that minimise the sum of squared error."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        Xb = np.c_[np.ones(len(X)), X]  # add a column of 1s for the intercept
        theta, *_ = np.linalg.lstsq(Xb, np.asarray(y, dtype=float), rcond=None)
        self.intercept_ = theta[0]
        self.coef_ = theta[1:]
        return self

    def predict(self, X):
        return self.intercept_ + np.asarray(X, dtype=float) @ self.coef_