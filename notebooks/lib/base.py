from pathlib import Path
from typing import Any, ClassVar, Self, final

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.pipeline import Pipeline

from notebooks.config import INPUT_FEATURES
from notebooks.lib.preprocessing import ConfigurablePreprocessor


class BaseModel(BaseEstimator):
    """Shared fit/predict template for preprocessing-aware model wrappers.

    Subclasses can configure a class-level estimator. They should not override
    its public methods.
    """

    estimator: ClassVar[BaseEstimator | None] = None

    def __init__(
        self,
        *,
        estimator: BaseEstimator | None = None,
        preprocessor: ConfigurablePreprocessor | None = None,
    ) -> None:
        if estimator is None:
            estimator = self.estimator

        if estimator is None:
            raise TypeError("Provide estimator=... or define an estimator on the subclass.")

        if preprocessor is None:
            preprocessor = ConfigurablePreprocessor()

        self.estimator = estimator
        self.preprocessor = preprocessor

    @staticmethod
    def _validate_input(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Model input must be a pandas DataFrame.")

        duplicate_columns = X.columns[X.columns.duplicated()].unique().tolist()
        missing_columns = [
            feature for feature in INPUT_FEATURES if feature not in X.columns
        ]
        unexpected_columns = [
            column for column in X.columns if column not in INPUT_FEATURES
        ]
        if duplicate_columns or missing_columns or unexpected_columns:
            raise ValueError(
                "Input columns must match INPUT_FEATURES exactly. "
                f"Missing: {missing_columns}; "
                f"unexpected: {unexpected_columns}; "
                f"duplicates: {duplicate_columns}."
            )

        return X.loc[:, INPUT_FEATURES].copy()

    def _require_fitted(self) -> None:
        if not getattr(self, "_is_fitted", False):
            raise RuntimeError("Call fit() before requesting predictions.")

    @final
    def fit(self, X: pd.DataFrame, y: Any, **fit_params: Any) -> Self:
        """Fit preprocessing and the estimator on the approved input columns."""

        estimator = self.estimator if self.estimator is not None else self.__class__.estimator

        if estimator is None:
            raise TypeError(
                "Provide estimator=... or define an estimator on the subclass."
            )

        pipeline = Pipeline([
            ("preprocessor", clone(self.preprocessor)),
            ("estimator", clone(estimator)),
        ])

        pipeline.fit(self._validate_input(X), y, **fit_params)

        self._pipeline = pipeline
        self._is_fitted = True

        return self

    @final
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Transform approved input columns and return model predictions."""
        self._require_fitted()
        return self._pipeline.predict(self._validate_input(X))

    @final
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probabilities when the estimator supports classification scores."""
        self._require_fitted()
        estimator = self._pipeline.named_steps["estimator"]
        if not callable(getattr(estimator, "predict_proba", None)):
            raise NotImplementedError(
                "The configured estimator does not support predict_proba()."
            )
        return self._pipeline.predict_proba(self._validate_input(X))

    @final
    def to_pipeline(self) -> Pipeline:
        """Return the fitted preprocessing-and-estimator pipeline for export."""
        self._require_fitted()
        return self._pipeline

    @final
    def save(self, path: str | Path) -> Path:
        """Save the fitted preprocessing-and-estimator pipeline to disk."""
        pipeline = self.to_pipeline()
        artifact_path = Path(path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, artifact_path)
        return artifact_path
