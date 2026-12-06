import numpy as np
from sklearn.base import BaseEstimator  # this provides get_params() and set_params() automatically, so it works well with Pipeline()
from sklearn.utils.validation import check_array, check_X_y, check_is_fitted


class BaselineClassifier(BaseEstimator):
    def __init__(self):
        pass  # no hyperparameters for this baseline model

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        unique, counts = np.unique(y, return_counts=True)
        self.classes_ = unique
        self.class_weights_ = counts / len(y)
        self.prediction_ = self.classes_[np.argmax(self.class_weights_)]

    def predict(self, X):
        # Implement the prediction logic for your estimator
        check_is_fitted(self, "prediction_")
        return np.full(len(X), self.prediction_)


class BaselineRegressor(BaseEstimator):
    def __init__(self):
        pass  # no hyperparameters for this baseline model

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.prediction_ = np.mean(y)

    def predict(self, X):
        # Implement the prediction logic for your estimator
        check_is_fitted(self, "prediction_")
        return np.full(len(X), self.prediction_)

    def get_prediction(self):
        check_is_fitted(self, "prediction_")
        return self.prediction_