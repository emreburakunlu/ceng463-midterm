# %% [markdown]
# # Q5e - Final one-shot evaluation on the untouched test split
# Run only after `outputs/frozen/selection.json` was committed. Every frozen candidate is refitted on the train+validation
# rows with its frozen hyperparameters and evaluated once on the test split at threshold 0.5. Nothing is tuned or reselected here.
# A second block evaluates the Q3 regression models once, with the settings stored in `q3_best_params.json`.

# %%
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_recall_fscore_support, r2_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from classifiers import CANDIDATES, make_candidate
from common import FIGURES, ROOT, SEED, TABLES, load_split, make_preprocessor
from regression import REG_DISPLAY, build_reg, load_reg_split

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"logreg": "Logistic regression", "nb": "Naive Bayes", "knn": "k-NN", "tree": "Decision tree",
         "rf": "Random forest", "ada": "AdaBoost", "gb": "Gradient boosting", "dummy": "Majority dummy"}
frozen = json.loads((ROOT / "outputs" / "frozen" / "selection.json").read_text())
selected = frozen["selected_model"]
now = {n: {k: v for k, v in make_candidate(n).get_params().items() if k in frozen["hyperparameters"][n]} for n in CANDIDATES}
assert all(json.loads(json.dumps(now[n], default=str)) == json.loads(json.dumps(frozen["hyperparameters"][n], default=str)) for n in CANDIDATES), "hyperparameters differ from the frozen record"
print("selected (frozen):", frozen["selected_model_name"])

# %%
Xtr, ytr, Xva, yva, Xte, yte = load_split()
Xfit, yfit = pd.concat([Xtr, Xva]).reset_index(drop=True), pd.concat([ytr, yva]).reset_index(drop=True)
print("fit rows", len(Xfit), "test rows", len(Xte), "test churn rate", round(yte.mean(), 4))
models = {n: make_candidate(n).fit(Xfit, yfit) for n in CANDIDATES}
models["dummy"] = Pipeline([("pre", make_preprocessor("linear")), ("clf", DummyClassifier(strategy="most_frequent"))]).fit(Xfit, yfit)
P = {n: m.predict_proba(Xte)[:, 1] for n, m in models.items()}
y = yte.values

rows = []
for n, p in P.items():
    pred = (p >= 0.5).astype(int); pr, rc, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    rows.append({"model": NAMES[n], "key": n, "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
                 "p_stay": pr[0], "r_stay": rc[0], "f1_stay": f[0], "p_churn": pr[1], "r_churn": rc[1], "f1_churn": f[1],
                 "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "tn": tn, "fp": fp, "fn": fn, "tp": tp})
res = pd.DataFrame(rows); print(res.drop(columns="key").round(4).to_string(index=False))

# bootstrap CIs (customers as sampling unit, 5000 resamples shared by all models)
B = 5000; r = np.random.default_rng(SEED + 2); idx = r.integers(0, len(y), (B, len(y))); yb = y[idx]
def stats_b(p):
    pb = p[idx]; pred = pb >= 0.5; f = []
    for cls in (1, 0):
        tp = ((yb == cls) & (pred == bool(cls))).sum(1); fp = ((yb != cls) & (pred == bool(cls))).sum(1); fn = ((yb == cls) & (pred != bool(cls))).sum(1)
        f.append(np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0))
    ranks = rankdata(pb, axis=1); n1 = yb.sum(1); n0 = len(y) - n1
    return (f[0] + f[1]) / 2, ((ranks * yb).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
BS = {n: stats_b(p) for n, p in P.items()}
ci = []
for n in P:
    lo_f, hi_f = np.percentile(BS[n][0], [2.5, 97.5]); lo_a, hi_a = np.percentile(BS[n][1], [2.5, 97.5])
    ci.append({"key": n, "macro_f1_lo": lo_f, "macro_f1_hi": hi_f, "auc_lo": lo_a, "auc_hi": hi_a})
res = res.merge(pd.DataFrame(ci), on="key"); res.to_csv(TABLES / "q5_test_classification.csv", index=False)

diff = []
for ref in (selected, "logreg"):
    for n in CANDIDATES:
        if n == ref: continue
        d_f, d_a = BS[n][0] - BS[ref][0], BS[n][1] - BS[ref][1]
        diff.append({"reference": NAMES[ref], "model": NAMES[n],
                     "delta_macro_f1": float(res.set_index("key").loc[n, "macro_f1"] - res.set_index("key").loc[ref, "macro_f1"]),
                     "f1_lo": np.percentile(d_f, 2.5), "f1_hi": np.percentile(d_f, 97.5),
                     "delta_auc": float(res.set_index("key").loc[n, "roc_auc"] - res.set_index("key").loc[ref, "roc_auc"]),
                     "auc_lo": np.percentile(d_a, 2.5), "auc_hi": np.percentile(d_a, 97.5)})
pd.DataFrame(diff).to_csv(TABLES / "q5_test_paired_bootstrap.csv", index=False)
pd.DataFrame({"y": y, **P}).to_csv(ROOT / "outputs" / "predictions" / "q5_test_proba.csv", index=False)

fig, ax = plt.subplots(1, 4, figsize=(11, 2.9))
for a, n in zip(ax, ["logreg", selected, "gb", "rf"]):
    ConfusionMatrixDisplay(confusion_matrix(y, (P[n] >= .5).astype(int)), display_labels=["stay", "churn"]).plot(ax=a, colorbar=False, cmap="Blues"); a.set_title(NAMES[n], fontsize=8.5)
fig.tight_layout(); fig.savefig(FIGURES / "q5_test_confusion.png"); plt.close(fig)

# %% [markdown]
# ## Q3 regression models: one test evaluation (settings from q3_best_params.json, refit on train+validation)

# %%
import json as _j
Xr_tr, yr_tr, Xr_va, yr_va, Xr_te, yr_te = load_reg_split()
Xr_fit, yr_fit = pd.concat([Xr_tr, Xr_va]).reset_index(drop=True), pd.concat([yr_tr, yr_va]).reset_index(drop=True)
bp = _j.loads((TABLES / "q3_best_params.json").read_text())
rrows = []
for n in ("dummy", "ols", "ridge", "lasso", "tree", "rf"):
    m = build_reg(n)
    if n in bp:
        m.set_params(**{f"model__{k}": (int(v) if k in ("max_depth", "min_samples_leaf") else v) for k, v in bp[n].items()})
    m.fit(Xr_fit, yr_fit); p = m.predict(Xr_te)
    rrows.append({"model": REG_DISPLAY[n], "test_mae": mean_absolute_error(yr_te, p), "test_rmse": float(np.sqrt(mean_squared_error(yr_te, p))), "test_r2": r2_score(yr_te, p)})
reg = pd.DataFrame(rrows); reg.to_csv(TABLES / "q3_test_metrics.csv", index=False); print(reg.round(4).to_string(index=False))
