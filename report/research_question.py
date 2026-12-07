"""Analysis for the proposal's research question:
"How does social media usage affect the academic performance and social interactions
of students?"

Run from the repository root (with the dataset and the shared split in place):

    python report/research_question.py

Uses the training split only, like the EDA. Writes report/figures/research_question.pdf
and report/figures/research_question.json.

- Academic performance: GPA by daily-usage band (with and without late-night use), and
  how the usage coefficient changes once sleep and late-night use are controlled for.
- Social interactions: the dataset has no direct measure, so we use its only social
  variable, social comparison frequency, as an outcome: is it associated with usage,
  platform, late-night use, sleep or the wellbeing outcomes, and can it be predicted?
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.compose import make_column_transformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from notebooks.config import (  # noqa: E402
    CATEGORICAL_FEATURES,
    DEFAULT_DATASET_NAME,
    INPUT_FEATURES,
    RANDOM_SEED,
    SPLIT_DIR,
)
from notebooks.lib.data.loading import load_raw_dataset  # noqa: E402

OUT = ROOT / "report" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})

COMPARISON = ["Never", "Rarely", "Sometimes", "Frequently", "Always"]
BANDS = [0, 2, 4, 6, 8, 15]
BAND_LABELS = ["≤2", "2–4", "4–6", "6–8", ">8"]
results = {}

raw = load_raw_dataset(DEFAULT_DATASET_NAME)
train = raw.iloc[np.load(SPLIT_DIR / "train_idx.npy")].copy()
train["usage_band"] = pd.cut(train["daily_usage_hours"], BANDS, labels=BAND_LABELS)
train["comparison_level"] = train["social_comparison_frequency"].map(
    {level: i for i, level in enumerate(COMPARISON)})

# ---- academic performance ----------------------------------------------------------
gpa = train.dropna(subset=["academic_performance_gpa"])
by_band = gpa.groupby("usage_band", observed=True)["academic_performance_gpa"].agg(
    ["mean", "std", "count"])
results["gpa_by_usage_band"] = by_band.round(3).to_dict(orient="index")
results["gpa_spearman_by_level"] = {
    level: round(stats.spearmanr(g["daily_usage_hours"], g["academic_performance_gpa"])[0], 3)
    for level, g in gpa.groupby("academic_level")
}
results["gpa_late_night_raw_gap"] = round(
    gpa.groupby("late_night_usage")["academic_performance_gpa"].mean().diff().iloc[-1], 3)


def usage_coefficients(columns):
    X = gpa[columns].astype(float)
    model = LinearRegression().fit(X, gpa["academic_performance_gpa"])
    return dict(zip(columns, np.round(model.coef_, 4)))


results["gpa_coef_usage_only"] = usage_coefficients(["daily_usage_hours"])
results["gpa_coef_with_sleep"] = usage_coefficients(
    ["daily_usage_hours", "sleep_duration_hours", "sleep_quality_score"])
results["gpa_coef_with_sleep_and_late_night"] = usage_coefficients(
    ["daily_usage_hours", "sleep_duration_hours", "sleep_quality_score", "late_night_usage"])

# ---- social interactions: social comparison as the outcome --------------------------
assoc = {}
for column in ["daily_usage_hours", "weekend_extra_hours", "sleep_duration_hours",
               "sleep_quality_score", "mental_health_index", "perceived_stress_score",
               "academic_performance_gpa"]:
    rho, p = stats.spearmanr(train[column], train["comparison_level"], nan_policy="omit")
    assoc[column] = {"spearman": round(rho, 3), "p": round(p, 3)}
for column in ["primary_platform", "late_night_usage", "gender", "academic_level", "device_type"]:
    table = pd.crosstab(train[column], train["social_comparison_frequency"])
    chi2, p, _, _ = stats.chi2_contingency(table)
    cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    assoc[column] = {"cramers_v": round(cramers_v, 3), "p": round(p, 3)}
results["comparison_associations"] = assoc
results["comparison_distribution"] = (
    train["social_comparison_frequency"].value_counts(normalize=True).reindex(COMPARISON)
    .round(3).to_dict())

features = [f for f in INPUT_FEATURES if f != "social_comparison_frequency"]
categorical = [f for f in features if f in CATEGORICAL_FEATURES]
numeric = [f for f in features if f not in categorical]
X = train[features].copy()
X["late_night_usage"] = X["late_night_usage"].astype(int)
y = train["social_comparison_frequency"]


def encoder():
    return make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), categorical), (StandardScaler(), numeric))


cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)
candidates = {
    "Random guessing (class frequencies)":
        DummyClassifier(strategy="stratified", random_state=RANDOM_SEED),
    "Logistic regression": make_pipeline(
        encoder(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Random forest": make_pipeline(encoder(), RandomForestClassifier(
        300, max_depth=8, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)),
}
results["comparison_prediction_cv"] = {
    name: {metric: [round(s.mean(), 3), round(s.std(), 3)]
           for metric in ["balanced_accuracy", "f1_macro"]
           for s in [cross_val_score(model, X, y, cv=cv, scoring=metric)]}
    for name, model in candidates.items()
}

# ---- figure -------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.7), gridspec_kw={"wspace": 0.35})
x = np.arange(len(BAND_LABELS))
for late, color, label in [(False, BLUE, "no late-night use"), (True, ORANGE, "late-night use")]:
    g = gpa[gpa["late_night_usage"] == late].groupby("usage_band", observed=False)[
        "academic_performance_gpa"].agg(["mean", "sem"])
    ax1.errorbar(x + (0.08 if late else -0.08), g["mean"], yerr=1.96 * g["sem"], fmt="o-",
                 color=color, ms=4, lw=1.4, capsize=2, label=label)
ax1.set_xticks(x, BAND_LABELS)
ax1.set_xlabel("Daily social media use (hours)")
ax1.set_ylabel("Mean GPA (95% CI)")
ax1.set_title("(a) Academic performance", loc="left")
ax1.legend(fontsize=8, loc="lower left")

shares = pd.crosstab(train["usage_band"], train["social_comparison_frequency"],
                     normalize="index")[COMPARISON]
blues = ["#d6e6fa", "#a3c8f3", "#6aa7ea", "#257de0", "#0f4f99"]
left = np.zeros(len(shares))
for level, color in zip(COMPARISON, blues):
    ax2.barh(x, shares[level], left=left, color=color, height=0.65, label=level)
    left += shares[level].values
ax2.set_yticks(x, BAND_LABELS)
ax2.set_ylabel("Daily social media use (hours)")
ax2.set_xlabel("Share of students")
ax2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax2.set_xlim(0, 1)
ax2.grid(False)
ax2.set_title("(b) Social comparison frequency", loc="left")
ax2.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.22),
           handlelength=1, columnspacing=0.8)
fig.savefig(OUT / "research_question.pdf")
print("wrote research_question.pdf")

# ---- social wellbeing proxy: mental health index and self-reported overall impact ------
# The data has no direct measure of social interactions, so we use the wellbeing outcomes
# that social media is thought to affect through social channels as a proxy.
results["mental_health_by_usage_band"] = (
    train.groupby("usage_band", observed=True)["mental_health_index"].mean().round(1).to_dict())
results["stress_by_usage_band"] = (
    train.groupby("usage_band", observed=True)["perceived_stress_score"].mean().round(1).to_dict())
results["mental_health_spearman_by_level"] = {
    level: round(stats.spearmanr(g["daily_usage_hours"], g["mental_health_index"])[0], 3)
    for level, g in train.groupby("academic_level")
}
mh_columns = ["daily_usage_hours", "sleep_duration_hours", "sleep_quality_score"]
results["mental_health_coef_usage_only"] = round(LinearRegression().fit(
    train[["daily_usage_hours"]], train["mental_health_index"]).coef_[0], 3)
results["mental_health_coef_with_sleep"] = round(LinearRegression().fit(
    train[mh_columns], train["mental_health_index"]).coef_[0], 3)
impact = pd.crosstab(train["usage_band"], train["overall_impact"], normalize="index")[
    ["Beneficial", "Neutral", "Negative"]]
results["overall_impact_by_usage_band"] = impact.round(3).to_dict(orient="index")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.7), gridspec_kw={"wspace": 0.35})
for late, color, label in [(False, BLUE, "no late-night use"), (True, ORANGE, "late-night use")]:
    g = train[train["late_night_usage"] == late].groupby("usage_band", observed=False)[
        "mental_health_index"].agg(["mean", "sem"])
    ax1.errorbar(x + (0.08 if late else -0.08), g["mean"], yerr=1.96 * g["sem"], fmt="o-",
                 color=color, ms=4, lw=1.4, capsize=2, label=label)
ax1.set_xticks(x, BAND_LABELS)
ax1.set_xlabel("Daily social media use (hours)")
ax1.set_ylabel("Mean mental health index (95% CI)")
ax1.set_title("(a) Mental health", loc="left")
ax1.legend(fontsize=8, loc="lower left")

impact_colors = {"Beneficial": BLUE, "Neutral": "#f2a600", "Negative": ORANGE}
left = np.zeros(len(impact))
for level in ["Beneficial", "Neutral", "Negative"]:
    ax2.barh(x, impact[level], left=left, color=impact_colors[level], height=0.65, label=level)
    left += impact[level].values
ax2.set_yticks(x, BAND_LABELS)
ax2.set_ylabel("Daily social media use (hours)")
ax2.set_xlabel("Share of students")
ax2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax2.set_xlim(0, 1)
ax2.grid(False)
ax2.set_title("(b) Self-reported overall impact", loc="left")
ax2.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.22),
           handlelength=1, columnspacing=0.8)
fig.savefig(OUT / "research_question_proxy.pdf")
print("wrote research_question_proxy.pdf")


def to_builtin(o):
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


(OUT / "research_question.json").write_text(json.dumps(to_builtin(results), indent=2))
print(json.dumps(to_builtin(results), indent=1))
