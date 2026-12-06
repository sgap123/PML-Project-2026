from collections.abc import Mapping

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class MultinomialLogisticRegression(ClassifierMixin, BaseEstimator):
    class_weight = None

    def __init__(self, learning_rate=0.01, iterations=1000, l2=0.0, class_weight=None):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.l2 = l2
        self.class_weight = class_weight

    def _softmax(self, scores):
        scores = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def fit(self, X, y):
        X, y = check_X_y(X, y, accept_sparse="csr", dtype=np.float64)
        n_samples, self.n_features_in_ = X.shape
        self.classes_, encoded_y = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("At least two classes are required.")

        n_classes = len(self.classes_)
        self.weights_ = np.zeros((self.n_features_in_, n_classes))
        self.bias_ = np.zeros(n_classes)
        targets = np.eye(n_classes)[encoded_y]

        if self.class_weight is None:
            sample_weights = np.ones(n_samples)
        else:
            if not isinstance(self.class_weight, Mapping):
                raise ValueError("class_weight must be a mapping of class labels to weights.")
            sample_weights = np.array(
                [self.class_weight.get(label, 1.0) for label in y], dtype=float
            )
        if not np.all(np.isfinite(sample_weights)) or np.any(sample_weights <= 0):
            raise ValueError("Class weights must be positive and finite.")
        sample_weights /= sample_weights.mean()

        for _ in range(self.iterations):
            probabilities = self._softmax(X @ self.weights_ + self.bias_)
            error = (probabilities - targets) * sample_weights[:, np.newaxis]
            dw = (X.T @ error + self.l2 * self.weights_) / n_samples
            db = np.mean(error, axis=0)
            self.weights_ -= self.learning_rate * dw
            self.bias_ -= self.learning_rate * db

        return self

    def predict_proba(self, X):
        check_is_fitted(self, ["weights_", "bias_", "classes_"])
        X = check_array(X, accept_sparse="csr", dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}."
            )
        return self._softmax(X @ self.weights_ + self.bias_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
