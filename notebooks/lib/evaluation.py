from notebooks.config import CLASSIFICATION_METRICS, REGRESSION_METRICS
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_validate, cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report, make_scorer, precision_score


CLASSIFICATION_REPORT_SCORES = [
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
]

REGRESSION_REPORT_SCORES = [
    "r2",
    "neg_mean_squared_error",
    "neg_root_mean_squared_error",
    "neg_mean_absolute_error",
    "explained_variance",
]


def evaluate_model(model: BaseEstimator, X, y, is_classification, cv=5):
    if is_classification:
        main, scores = CLASSIFICATION_METRICS, CLASSIFICATION_REPORT_SCORES
        title = "Classification"
    else:
        main, scores = REGRESSION_METRICS, REGRESSION_REPORT_SCORES
        title = "Regression"

    # Include the main score even if it isn't in the list, without duplicates
    scoring = {name: name for name in [main] + scores}
    if is_classification:
        scoring["precision_macro"] = make_scorer(
            precision_score, average="macro", zero_division=0
        )
    results = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    def show(name):
        values = results[f"test_{name}"]
        label = name
        if name.startswith("neg_"):
            values = -values  # show errors as positive values
            label = name.removeprefix("neg_")
        return f"{label:<30}: {values.mean():.4f} ± {values.std():.4f}"

    print(f"\n{title} Metrics (CV mean ± std)")
    print("=" * 55)
    print(f"\033[1m★ MAIN SCORE → {show(main)}\033[0m")
    print("-" * 55)

    for name in scoring:
        if name != main:
            print(show(name))

    if is_classification:
        y_pred = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)
        cm = confusion_matrix(y, y_pred)

        # Binary only: the second label is treated as the positive class
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            print(f"{'sensitivity (pooled)':<30}: {tp / (tp + fn) if tp + fn else 0:.4f}")
            print(f"{'specificity (pooled)':<30}: {tn / (tn + fp) if tn + fp else 0:.4f}")

        print("\nConfusion Matrix (pooled across folds)")
        print(cm)

        print("\nClassification Report (pooled across folds)")
        print(classification_report(y, y_pred, zero_division=0))