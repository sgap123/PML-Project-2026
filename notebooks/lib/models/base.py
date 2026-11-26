from pathlib import Path
from typing import Any, ClassVar, Self, final

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.pipeline import Pipeline

from notebooks.config import INPUT_FEATURES
from notebooks.lib.preprocessing import create_preprocessor


class BaseModel:
    """Shared fit/predict template for preprocessing-aware model wrappers.

    Subclasses can configure a class-level estimator. They should not override
    its public methods.
    """

    estimator: ClassVar[BaseEstimator | None] = None

    def __init__(
        self,
        *,
        estimator: BaseEstimator | None = None,
        preprocessor: BaseEstimator | None = None,
    ) -> None:
        if estimator is None:
            estimator = self.estimator
        if estimator is None:
            raise TypeError(
                "Provide estimator=... or define an estimator on the subclass."
            )
        if not callable(getattr(estimator, "fit", None)):
            raise TypeError("estimator must provide fit().")
        if not callable(getattr(estimator, "predict", None)):
            raise TypeError("estimator must provide predict().")

        if preprocessor is None:
            preprocessor = create_preprocessor()
        elif not callable(getattr(preprocessor, "fit", None)) or not callable(
            getattr(preprocessor, "transform", None)
        ):
            raise TypeError("preprocessor must provide fit() and transform().")

        self._pipeline = Pipeline(
            [
                ("preprocessor", clone(preprocessor)),
                ("estimator", clone(estimator)),
            ]
        )
        self._is_fitted = False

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
        if not self._is_fitted:
            raise RuntimeError("Call fit() before requesting predictions.")

    @final
    def fit(self, X: pd.DataFrame, y: Any, **fit_params: Any) -> Self:
        """Fit preprocessing and the estimator on the approved input columns."""
        self._is_fitted = False
        self._pipeline.fit(self._validate_input(X), y, **fit_params)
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
