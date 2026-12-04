import os
from pathlib import Path

import joblib
import pandas as pd


class MultinomialHabitsPipeline:
    def __init__(self, model_path: str | Path | None = None):
        self.model = None
        self.model_path = Path(model_path or os.getenv(
            "OVERALL_IMPACT_MULTINOMIAL_HABITS_MODEL_PATH",
            str(Path(__file__).resolve().parents[2] / "models" / "overall_impact"
                / "multinomial_logistic_regression_api.joblib"),
        ))

    def load_model(self):
        self.model = None
        model = joblib.load(self.model_path)
        if not callable(getattr(model, "predict_proba", None)) or not hasattr(model, "classes_"):
            raise ValueError("Multinomial habits model must provide classes_ and predict_proba.")
        self.model = model

    def predict(self, input_df: pd.DataFrame):
        if self.model is None:
            raise RuntimeError("Multinomial habits model is uninitialized.")

        prediction = str(self.model.predict(input_df)[0])
        values = self.model.predict_proba(input_df)[0]
        classes = self.model.classes_
        if len(values) != len(classes):
            raise ValueError("Probability count does not match model classes.")
        probabilities = {str(label): float(value) for label, value in zip(classes, values)}
        return prediction, probabilities
