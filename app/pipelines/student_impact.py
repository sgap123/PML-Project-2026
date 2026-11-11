import os

import joblib
import pandas as pd


class StudentImpactPipeline:
    def __init__(self, model_path: str | None = None):
        self.model = None
        self.model_path = model_path or os.getenv(
            "STUDENT_IMPACT_MODEL_PATH",
            os.getenv("MODEL_PATH", "models/model.pkl"),
        )
        self.classes = ["Beneficial", "Neutral", "Negative"]

    def load_model(self):
        """Loads the serialized preprocessing and model pipeline."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
        self.model = joblib.load(self.model_path)

    def predict(self, input_df: pd.DataFrame):
        """Generates categorical warning classification and full probabilities."""
        if self.model is None:
            raise RuntimeError("Model is uninitialized.")

        raw_pred = self.model.predict(input_df)[0]

        if isinstance(raw_pred, (int, float)):
            prediction = self.classes[int(raw_pred)]
        else:
            prediction = str(raw_pred)

        probabilities = {}
        if hasattr(self.model, "predict_proba"):
            raw_prob = self.model.predict_proba(input_df)[0].tolist()
            probabilities = {
                self.classes[i]: prob for i, prob in enumerate(raw_prob)
            }

        return prediction, probabilities
