"""Importable equivalents of the regression estimators defined in project notebooks.

Used to refit and export portable stacking pipelines.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from notebooks.lib.stacking_xgboost import HistTreeBuilder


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

class XGBoostRegressor(RegressorMixin, BaseEstimator):
    """Gradient boosted regression trees in the style of XGBoost, using squared error loss.

    Each round fits a tree (see HistTreeBuilder) to the gradient g and hessian h of the
    loss. For squared error, g = prediction - y and h = 1.
    """

    def __init__(
        self,
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        reg_lambda=1.0,
        gamma=0.0,
        min_child_weight=1.0,
        subsample=1.0,
        max_bins=64,
        random_state=42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.max_bins = max_bins
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        builder = HistTreeBuilder(
            self.max_depth, self.reg_lambda, self.gamma, self.min_child_weight, self.max_bins
        )
        X_binned = builder.fit_bins(X)

        self.base_score_ = y.mean()
        pred = np.full(len(y), self.base_score_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            g = pred - y          # gradient of 0.5 * (pred - y)^2
            h = np.ones_like(y)   # hessian
            rows = np.arange(len(y))
            if self.subsample < 1.0:
                rows = rng.choice(len(y), size=int(self.subsample * len(y)), replace=False)
            tree = builder.build(X_binned, g, h, rows)
            pred += self.learning_rate * HistTreeBuilder.predict(tree, X)
            self.trees_.append(tree)

        self.gain_importance_ = builder.gain_importance_
        total = self.gain_importance_.sum()
        self.feature_importances_ = self.gain_importance_ / total if total > 0 else self.gain_importance_
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        pred = np.full(len(X), self.base_score_)
        for tree in self.trees_:
            pred += self.learning_rate * HistTreeBuilder.predict(tree, X)
        return pred
