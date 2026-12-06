import joblib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

targets = [ "overall_impact"]

model = "multinomial_logistic_regression"  # adjust to your model name

for t in targets:
    pipeline = joblib.load(REPO_ROOT / f"models/{t}/{model}.joblib")  # adjust to your filename
    print(f"{t}: {type(pipeline.named_steps['estimator'])}")