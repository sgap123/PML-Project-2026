import os
import joblib
import pandas as pd

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")

class StudentImpactPipeline:
    def __init__(self):
        self.model = None
        # Ground-truth multi-class label indexing order
        self.classes = ["Beneficial", "Neutral", "Negative"]

    def load_model(self):
        """Loads the serialized preprocessing and model pipeline."""
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        self.model = joblib.load(MODEL_PATH)

    def predict(self, input_df: pd.DataFrame):
        """Generates categorical warning classification and full probabilities."""
        if self.model is None:
            raise RuntimeError("Model is uninitialized.")
        
        # Get raw prediction
        raw_pred = self.model.predict(input_df)[0]
        
        # Resolve to text label string if model outputs internal indices
        if isinstance(raw_pred, (int, float)):
            prediction = self.classes[int(raw_pred)]
        else:
            prediction = str(raw_pred)
            
        probabilities = {}
        if hasattr(self.model, "predict_proba"):
            raw_prob = self.model.predict_proba(input_df)[0].tolist()
            # Construct a clear class-to-probability mapping dictionary
            probabilities = {self.classes[i]: prob for i, prob in enumerate(raw_prob)}
            
        return prediction, probabilities

ml_pipeline = StudentImpactPipeline()
