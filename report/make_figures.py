"""Generate the evaluation figures and numbers used in the final report.

Run from the repository root (with the dataset, the shared split and the saved
models in place, see data/README.md and app/predictor.py):

    python report/make_figures.py

Writes PDF figures to report/figures/ and all computed numbers to
report/figures/results.json. Nothing is tuned here: the selected models are
loaded as saved and evaluated once on the held-out test split.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.dummy import DummyClassifier, DummyRegressor  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.predictor import MODEL_FILES, MODELS_DIR  # noqa: E402
from notebooks.config import (  # noqa: E402
    DEFAULT_DATASET_NAME,
    INPUT_FEATURES,
    NUMERIC_FEATURES,
    REGRESSION_TARGETS,
)
from notebooks.lib.data.loading import load_dataset, load_raw_dataset  # noqa: E402
from notebooks.lib.data.splitting import get_train_test_split  # noqa: E402

OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

# ---- style (validated categorical palette, light print surface) -------------------
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CLASS_ORDER = ["Negative", "Neutral", "Beneficial"]
CLASS_COLOR = {"Negative": ORANGE, "Neutral": YELLOW, "Beneficial": BLUE}
PRETTY = {
    "mental_health_index": "Mental health index",
    "academic_performance_gpa": "Academic GPA",
    "perceived_stress_score": "Perceived stress score",
    "overall_impact": "Overall impact",
}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
results = {}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


def split(target):
    X, y = load_dataset(DEFAULT_DATASET_NAME, target=target)
    X_tr, X_te, y_tr, y_te = get_train_test_split(X, y)
    return X_tr[INPUT_FEATURES], X_te[INPUT_FEATURES], y_tr, y_te


# ---- 1. EDA: class balance and correlations --------------------------------------
raw = load_raw_dataset(DEFAULT_DATASET_NAME)
counts = raw["overall_impact"].value_counts().reindex(CLASS_ORDER)
fig, ax = plt.subplots(figsize=(4.2, 1.6))
ax.barh(CLASS_ORDER, counts.values, color=[CLASS_COLOR[c] for c in CLASS_ORDER], height=0.6)
for i, v in enumerate(counts.values):
    ax.text(v + 40, i, f"{v:,} ({v / counts.sum():.1%})", va="center", color=INK, fontsize=8)
ax.set_xlim(0, counts.max() * 1.3)
ax.set_xlabel("Students")
ax.grid(axis="y", visible=False)
ax.set_title("Overall impact: class distribution (all 4,500 students)", loc="left")
save(fig, "class_balance")
results["class_counts"] = counts.to_dict()

X_tr_all, _, _, _ = split("overall_impact")
train_rows = raw.iloc[np.load(ROOT / "data" / "splits" / "train_idx.npy")]
corr = pd.DataFrame({
    t: [train_rows[f].corr(train_rows[t], method="spearman") for f in NUMERIC_FEATURES]
    for t in REGRESSION_TARGETS
}, index=NUMERIC_FEATURES)
results["spearman"] = corr.round(3).to_dict()
results["usage_sleep_corr"] = round(train_rows["daily_usage_hours"].corr(
    train_rows["sleep_duration_hours"]), 3)
results["usage_sleepq_corr"] = round(train_rows["daily_usage_hours"].corr(
    train_rows["sleep_quality_score"]), 3)
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

div = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
fig, ax = plt.subplots(figsize=(4.6, 2.6))
im = ax.imshow(corr.values, cmap=div, vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(3), [PRETTY[t] for t in REGRESSION_TARGETS], rotation=15, ha="right")
ax.set_yticks(range(len(NUMERIC_FEATURES)), [f.replace("_", " ") for f in NUMERIC_FEATURES])
ax.grid(False)
for i in range(corr.shape[0]):
    for j in range(corr.shape[1]):
        ax.text(j, i, f"{corr.values[i, j]:+.2f}", ha="center", va="center", fontsize=8, color=INK)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="Spearman ρ")
ax.set_title("Spearman correlation, numeric features vs. targets (training split)", loc="left")
save(fig, "correlations")

# ---- 2. CV comparison (from model_results_comparison.md, team's official record) -
CV = {
    "mental_health_index": {"Linear regression": (6.1192, .0861), "SVR": (6.1157, .0830),
                            "XGBoost": (6.1524, .0837), "Random forest": (6.1688, .0952),
                            "Extra trees": (6.1887, .0812)},
    "academic_performance_gpa": {"Linear regression": (.2744, .0025), "SVR": (.2753, .0023),
                                 "XGBoost": (.2748, .0023), "Random forest": (.2743, .0026),
                                 "Extra trees": (.2746, .0025)},
    "perceived_stress_score": {"Linear regression": (4.4917, .1660), "SVR": (4.4922, .1639),
                               "XGBoost": (4.4989, .1379), "Random forest": (4.5180, .1321),
                               "Extra trees": (4.5183, .1315)},
    "overall_impact": {"Multinomial log. reg.": (.7593, .0288), "SVC": (.7517, .0185),
                       "XGBoost": (.7549, .0157), "Random forest": (.7602, .0211),
                       "Extra trees": (.7489, .0197)},
}
SELECTED = {"mental_health_index": "SVR", "academic_performance_gpa": "Random forest",
            "perceived_stress_score": "Linear regression", "overall_impact": "Random forest"}
fig, axes = plt.subplots(1, 4, figsize=(10, 2.4))
for ax, (t, d) in zip(axes, CV.items()):
    names = list(d)[::-1]
    for i, n in enumerate(names):
        m, s = d[n]
        c = ORANGE if n == SELECTED[t] else BLUE
        ax.errorbar(m, i, xerr=s, fmt="o", color=c, ms=5, elinewidth=1.2, capsize=2)
    ax.set_yticks(range(len(names)), names)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=2, min_n_ticks=2))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3g"))
    ax.set_title(PRETTY[t], loc="left")
    ax.set_xlabel("CV macro F1 (higher is better)" if t == "overall_impact"
                  else "CV RMSE (lower is better)")
    ax.grid(axis="y", visible=False)
fig.suptitle("5-fold CV on the training split (mean ± 1 s.d.); selected model in orange",
             x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout()
save(fig, "cv_comparison")

# ---- 3. Training time of each saved configuration ---------------------------------
times = {}
for t in list(REGRESSION_TARGETS) + ["overall_impact"]:
    X_tr, _, y_tr, _ = split(t)
    for f in sorted((MODELS_DIR / t).glob("*.joblib")):
        if f.stem in {"baseline", "multinomial_logistic_regression_api"}:
            continue
        try:
            model = clone(joblib.load(f))
            start = time.perf_counter()
            model.fit(X_tr, y_tr)
            times.setdefault(f.stem, {})[t] = round(time.perf_counter() - start, 2)
        except Exception as e:  # report, do not fail the whole run
            times.setdefault(f.stem, {})[t] = f"error: {type(e).__name__}"
results["fit_seconds"] = times
print("fit times:", times)

# ---- 4. Test-set evaluation of the selected models --------------------------------
selected = {t: joblib.load(MODELS_DIR / t / f) for t, f in MODEL_FILES.items()}
test = {}
fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
for ax, t in zip(axes, REGRESSION_TARGETS):
    X_tr, X_te, y_tr, y_te = split(t)
    pred = selected[t].predict(X_te)
    base = DummyRegressor().fit(X_tr, y_tr).predict(X_te)
    test[t] = {
        "n": int(len(y_te)),
        "model": {"RMSE": root_mean_squared_error(y_te, pred), "MAE": mean_absolute_error(y_te, pred),
                  "R2": r2_score(y_te, pred)},
        "baseline": {"RMSE": root_mean_squared_error(y_te, base), "MAE": mean_absolute_error(y_te, base),
                     "R2": r2_score(y_te, base)},
    }
    ax.scatter(y_te, pred, s=8, alpha=0.35, color=BLUE, linewidths=0)
    lo, hi = min(y_te.min(), pred.min()), max(y_te.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    ax.set_xlabel(f"Actual {PRETTY[t].lower()}")
    ax.set_ylabel("Predicted")
    ax.set_title(f"{PRETTY[t]} ({MODEL_FILES[t].removesuffix('.joblib').replace('_', ' ')})",
                 loc="left")
    ax.text(0.03, 0.95, f"RMSE {test[t]['model']['RMSE']:.3g}\nR² {test[t]['model']['R2']:.2f}",
            transform=ax.transAxes, va="top", fontsize=8, color=INK)
fig.tight_layout()
save(fig, "regression_pred_vs_actual")

t = "overall_impact"
X_tr, X_te, y_tr, y_te = split(t)
clf = selected[t]
y_pred = clf.predict(X_te)
base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr).predict(X_te)


def cls_metrics(y, p):
    macro = {"average": "macro", "zero_division": 0}
    per = {c: {"precision": precision_score(y, p, labels=[c], average="macro", zero_division=0),
               "recall": recall_score(y, p, labels=[c], average="macro", zero_division=0),
               "f1": f1_score(y, p, labels=[c], average="macro", zero_division=0),
               "support": int((y == c).sum())} for c in CLASS_ORDER}
    return {"macro_f1": f1_score(y, p, **macro), "accuracy": accuracy_score(y, p),
            "balanced_accuracy": balanced_accuracy_score(y, p),
            "macro_precision": precision_score(y, p, **macro),
            "weighted_f1": f1_score(y, p, average="weighted", zero_division=0), "per_class": per}


test[t] = {"n": int(len(y_te)), "model": cls_metrics(y_te, y_pred), "baseline": cls_metrics(y_te, base)}
cm = confusion_matrix(y_te, y_pred, labels=CLASS_ORDER)
test[t]["confusion"] = cm.tolist()

# at-risk screen view: Negative or Neutral = "flag"
risk_true = y_te.isin(["Negative", "Neutral"]).to_numpy()
risk_pred = pd.Series(y_pred).isin(["Negative", "Neutral"]).to_numpy()
test[t]["screen"] = {
    "recall": float(risk_pred[risk_true].mean()), "precision": float(risk_true[risk_pred].mean()),
    "fpr": float(risk_pred[~risk_true].mean()), "n_at_risk": int(risk_true.sum()),
}
results["test"] = test

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
seq = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#257de0", "#0e3d7e"])
ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap=seq, vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        frac = cm[i, j] / cm[i].sum()
        ax.text(j, i, f"{cm[i, j]}\n{frac:.0%}", ha="center", va="center", fontsize=8,
                color="#ffffff" if frac > 0.55 else INK)
ax.set_xticks(range(3), CLASS_ORDER)
ax.set_yticks(range(3), CLASS_ORDER)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.grid(False)
ax.set_title("Confusion matrix (test, n = 900)", loc="left")

ax = axes[1]
proba = clf.predict_proba(X_te)
classes = list(clf.classes_)
ap = {}
for c in CLASS_ORDER:
    yb = (y_te == c).to_numpy()
    p, r, _ = precision_recall_curve(yb, proba[:, classes.index(c)])
    ap[c] = average_precision_score(yb, proba[:, classes.index(c)])
    ax.step(r, p, where="post", color=CLASS_COLOR[c], lw=2, label=f"{c} (AP {ap[c]:.2f})")
    ax.axhline(yb.mean(), color=CLASS_COLOR[c], lw=1, ls=":")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_xlim(0, 1.01)
ax.set_ylim(0, 1.03)
ax.legend(loc="lower left", fontsize=8)
ax.set_title("Precision–recall, one-vs-rest (dotted = prevalence)", loc="left")
fig.tight_layout()
save(fig, "classification_test")
results["test"][t]["average_precision"] = ap

# ---- 5. Permutation importance on the test split (raw input features) ------------
imp = {}
fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
order = None
for ax, tt in zip(axes, list(REGRESSION_TARGETS) + ["overall_impact"]):
    X_tr, X_te, y_tr, y_te = split(tt)
    scoring = "f1_macro" if tt == "overall_impact" else "neg_root_mean_squared_error"
    r = permutation_importance(selected[tt], X_te, y_te, scoring=scoring, n_repeats=10,
                               random_state=SEED, n_jobs=-1)
    s = pd.Series(r.importances_mean, index=INPUT_FEATURES)
    sd = pd.Series(r.importances_std, index=INPUT_FEATURES)
    imp[tt] = {"mean": s.round(4).to_dict(), "std": sd.round(4).to_dict()}
    if order is None:
        order = s.sort_values().index.tolist()
    ax.barh(range(len(order)), s[order], xerr=sd[order], color=BLUE, height=0.6,
            error_kw={"elinewidth": 0.8, "ecolor": INK2})
    ax.set_yticks(range(len(order)), [o.replace("_", " ") for o in order])
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_title(PRETTY[tt], loc="left")
    ax.set_xlabel("Drop in macro F1" if tt == "overall_impact" else "Increase in RMSE")
    ax.grid(axis="y", visible=False)
fig.suptitle("Permutation importance of the selected models (test split, 10 repeats)",
             x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout()
save(fig, "permutation_importance")
results["permutation_importance"] = imp


# ---- 6. Bias audit -----------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


audit = {}
X_tr, X_te, y_tr, y_te = split("overall_impact")
pred = pd.Series(clf.predict(X_te), index=X_te.index)
for attr in ["gender", "academic_level"]:
    rows = []
    for g, idx in X_te.groupby(attr).groups.items():
        yt = y_te.loc[idx].isin(["Negative", "Neutral"])
        yp = pred.loc[idx].isin(["Negative", "Neutral"])
        k, n = int((yp & yt).sum()), int(yt.sum())
        fp, nn = int((yp & ~yt).sum()), int((~yt).sum())
        rows.append({
            "group": g, "n": int(len(idx)), "at_risk_rate": float(yt.mean()),
            "flag_rate": float(yp.mean()),
            "recall": k / n if n else np.nan, "recall_ci": wilson(k, n), "n_at_risk": n,
            "fpr": fp / nn if nn else np.nan, "fpr_ci": wilson(fp, nn),
            "macro_f1": f1_score(y_te.loc[idx], pred.loc[idx], average="macro", zero_division=0),
        })
    reg = {}
    for tt in REGRESSION_TARGETS:
        _, Xr, _, yr = split(tt)
        e = pd.Series(selected[tt].predict(Xr), index=Xr.index) - yr
        reg[tt] = {g: {"rmse": float(np.sqrt((e.loc[i] ** 2).mean())), "mean_error": float(e.loc[i].mean()),
                       "n": int(len(i))} for g, i in Xr.groupby(attr).groups.items()}
    audit[attr] = {"classification": rows, "regression": reg}
results["bias_audit"] = audit

fig, axes = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
labels, rec, rlo, rhi, fpr, flo, fhi, ns = [], [], [], [], [], [], [], []
for attr in ["gender", "academic_level"]:
    for r in audit[attr]["classification"]:
        labels.append(f"{r['group']} (n={r['n']})")
        rec.append(r["recall"])
        rlo.append(r["recall"] - r["recall_ci"][0])
        rhi.append(r["recall_ci"][1] - r["recall"])
        fpr.append(r["fpr"])
        flo.append(r["fpr"] - r["fpr_ci"][0])
        fhi.append(r["fpr_ci"][1] - r["fpr"])
ypos = np.arange(len(labels))[::-1]
overall = results["test"]["overall_impact"]["screen"]
for ax, vals, lo, hi, ref, title in [
    (axes[0], rec, rlo, rhi, overall["recall"], "Recall of at-risk students (TPR)"),
    (axes[1], fpr, flo, fhi, overall["fpr"], "False-alarm rate (FPR)"),
]:
    ax.errorbar(vals, ypos, xerr=[lo, hi], fmt="o", color=BLUE, ms=5, elinewidth=1.2, capsize=2)
    ax.axvline(ref, color=ORANGE, lw=1.2, ls="--", label=f"all students ({ref:.2f})")
    ax.set_title(title, loc="left")
    ax.set_xlim(-0.02, 1.02)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(ypos, labels)
axes[0].axhline(len(labels) - 4.5, color=AXIS, lw=0.8)
fig.suptitle("Bias audit of the overall-impact screen (test split; at-risk = Negative or Neutral; "
             "95% Wilson CIs)", x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout()
save(fig, "bias_audit")


# ---- write numbers ---------------------------------------------------------------------
def to_builtin(o):
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


(OUT / "results.json").write_text(json.dumps(to_builtin(results), indent=2))
print("wrote results.json")
