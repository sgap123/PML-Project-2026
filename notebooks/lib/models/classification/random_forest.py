from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from notebooks.config import RANDOM_SEED
from notebooks.lib.models.base import BaseModel


class RandomForestEstimator(ClassifierMixin, BaseEstimator):
    """Random forest classifier for already-preprocessed feature matrices."""

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        class_weight: str | dict | None = None,
        random_state: int | None = RANDOM_SEED,
        n_jobs: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: Any, y: Any) -> Self:
        X, y = check_X_y(X, y, accept_sparse=True, dtype=np.float64)
        self.classifier_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        ).fit(X, y)
        self.classes_ = self.classifier_.classes_
        self.n_features_in_ = self.classifier_.n_features_in_
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, attributes=["classifier_"])
        X = check_array(X, accept_sparse=True, dtype=np.float64)
        return self.classifier_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, attributes=["classifier_"])
        X = check_array(X, accept_sparse=True, dtype=np.float64)
        return self.classifier_.predict_proba(X)


class RandomForestClassifierModel(BaseModel):
    """Preprocessing-aware random forest classification model."""

    estimator = RandomForestEstimator()
