from pathlib import Path

import joblib
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


class RegressionPipeline:
    def __init__(self, target: str, model_name: str):
        self.target = target
        self.model_name = model_name
        self.model = None
        self.model_path = MODELS_DIR / target / f"{model_name}.joblib"

    def load_model(self):
        self.model = None
        self.model = joblib.load(self.model_path)

    def predict(self, input_df: pd.DataFrame) -> float:
        if self.model is None:
            raise RuntimeError(f"{self.model_name} model for {self.target} is uninitialized.")
        return float(self.model.predict(input_df)[0])