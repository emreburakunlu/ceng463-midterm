# %% [markdown]
# # Q2 - Classification algorithms and error analysis
# Same data and frozen split as Q1. Hyperparameters are chosen by 5-fold stratified CV on the training split
# (selection metric: Macro-F1). The validation split is used for reporting and error analysis; the test split is not read.

# %%
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_recall_fscore_support, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.utils import resample

from classifiers import DISPLAY, GRIDS, build
from common import FIGURES, ROOT, SEED, TABLES, load_split

warnings.filterwarnings("ignore")
PRED = ROOT / "outputs" / "predictions"
PRED.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

Xtr, ytr, Xva, yva, _Xte, _yte = load_split()   # test split is deliberately ignored in this script
print(len(Xtr), len(Xva), "train/val rows; train churn rate", round(ytr.mean(), 4))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# %% [markdown]
# ## Q2a/b - Train and tune (same protocol for every candidate)

# %%
tuned, best_params, grid_tables = {}, {}, {}
for name, grid in GRIDS.items():
    gs = GridSearchCV(build(name), grid, cv=cv, scoring={"macro_f1": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision"},
                      refit="macro_f1", n_jobs=1)
    gs.fit(Xtr, ytr)
    tuned[name] = gs.best_estimator_
    best_params[name] = {k: (None if v is None else (v if isinstance(v, (str, int, float)) else str(v))) for k, v in gs.best_params_.items()}
    res = pd.DataFrame(gs.cv_results_)
    cols = [c for c in res.columns if c.startswith("param_")] + ["mean_test_macro_f1", "std_test_macro_f1", "mean_test_roc_auc", "mean_test_pr_auc", "rank_test_macro_f1"]
    grid_tables[name] = res[cols].sort_values("rank_test_macro_f1")
    grid_tables[name].to_csv(TABLES / f"q2_cv_grid_{name}.csv", index=False)
    print(name, best_params[name], "CV macro-F1 = %.4f" % gs.best_score_)
dummy = build("dummy").fit(Xtr, ytr)
tuned = {"dummy": dummy, **tuned}
(TABLES / "q2_best_params.json").write_text(json.dumps(best_params, indent=2))

# CV summary of the selected configurations (mean +/- std over the 5 folds)
cv_rows = []
for name in ("dummy", "logreg", "nb", "knn"):
    from sklearn.model_selection import cross_validate
    r = cross_validate(clone(tuned[name]), Xtr, ytr, cv=cv, scoring={"macro_f1": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision"})
    cv_rows.append({"model": DISPLAY[name], **{f"cv_{m}": r[f"test_{m}"].mean() for m in ("macro_f1", "roc_auc", "pr_auc")},
                    **{f"cv_{m}_std": r[f"test_{m}"].std() for m in ("macro_f1", "roc_auc", "pr_auc")}})
cv_summary = pd.DataFrame(cv_rows)
cv_summary.to_csv(TABLES / "q2_cv_summary.csv", index=False)
print(cv_summary.round(4).to_string(index=False))

# %% [markdown]
# ## Q2c - Validation metrics

# %%
def evaluate(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return proba, pred, {
        "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
        "p_stay": p[0], "r_stay": r[0], "f1_stay": f[0], "p_churn": p[1], "r_churn": r[1], "f1_churn": f[1],
        "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
    }

val_rows, val_proba, val_pred = [], {}, {}
for name, model in tuned.items():
    proba, pred, m = evaluate(model, Xva, yva)
    val_proba[name], val_pred[name] = proba, pred
    val_rows.append({"model": DISPLAY[name], **m})
val_metrics = pd.DataFrame(val_rows)
val_metrics.to_csv(TABLES / "q2_val_metrics.csv", index=False)
print(val_metrics.round(4).to_string(index=False))
pd.DataFrame({"y": yva.values, **{k: v for k, v in val_proba.items()}}).to_csv(PRED / "q2_val_proba.csv", index=False)

fig, ax = plt.subplots(1, 4, figsize=(11, 2.9))
for a, name in zip(ax, tuned):
    ConfusionMatrixDisplay(confusion_matrix(yva, val_pred[name]), display_labels=["stay", "churn"]).plot(ax=a, colorbar=False, cmap="Blues")
    a.set_title(DISPLAY[name], fontsize=8.5)
fig.tight_layout(); fig.savefig(FIGURES / "q2_confusion_matrices.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for name in ("logreg", "nb", "knn", "dummy"):
    fpr, tpr, _ = roc_curve(yva, val_proba[name]); ax[0].plot(fpr, tpr, label=DISPLAY[name])
    p, r, _ = precision_recall_curve(yva, val_proba[name]); ax[1].plot(r, p, label=DISPLAY[name])
ax[0].plot([0, 1], [0, 1], "k:", lw=0.7); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("ROC (validation)")
ax[1].axhline(yva.mean(), color="k", ls=":", lw=0.7); ax[1].set_xlabel("Recall (churn)"); ax[1].set_ylabel("Precision (churn)"); ax[1].set_title("Precision-recall (validation)")
ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(FIGURES / "q2_roc_pr.png"); plt.close(fig)

# %% [markdown]
# ## Q2d - Class imbalance: controlled interventions
# Hyperparameters are fixed at the tuned values (class weight removed); only the imbalance handling changes.
# Oversampling is applied to the training rows only, never to validation data.

# %%
def oversample(X, y, seed=SEED):
    """Randomly duplicate minority rows (with replacement) until both classes have equal counts."""
    pos_idx = resample(np.where(y.values == 1)[0], replace=True, n_samples=int((y == 0).sum()), random_state=seed)
    idx = np.concatenate([np.where(y.values == 0)[0], pos_idx])
    idx = np.random.default_rng(seed).permutation(idx)
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)

Xos, yos = oversample(Xtr.reset_index(drop=True), ytr.reset_index(drop=True))
print("oversampled training class counts:", yos.value_counts().to_dict())

rows = []
for name in ("logreg", "nb", "knn"):
    base = clone(tuned[name])
    if name == "logreg":
        base.set_params(clf__class_weight=None)
    conditions = {"no intervention": (base, Xtr, ytr), "training-only oversampling": (clone(base), Xos, yos)}
    if name == "logreg":
        conditions["class_weight='balanced'"] = (clone(base).set_params(clf__class_weight="balanced"), Xtr, ytr)
    if name == "nb":
        conditions["uniform class prior (fit_prior=False)"] = (clone(base).set_params(clf__fit_prior=False), Xtr, ytr)
    for cond, (m, Xf, yf) in conditions.items():
        m.fit(Xf, yf)
        _, pred, met = evaluate(m, Xva, yva)
        tn, fp, fn, tp = confusion_matrix(yva, pred).ravel()
        rows.append({"model": DISPLAY[name], "condition": cond, **met, "churners_missed": fn, "false_alarms": fp})
interv = pd.DataFrame(rows)
interv.to_csv(TABLES / "q2_imbalance_interventions.csv", index=False)
print(interv[["model", "condition", "accuracy", "macro_f1", "r_stay", "r_churn", "p_churn", "pr_auc", "churners_missed", "false_alarms"]].round(3).to_string(index=False))

# %% [markdown]
# ## Q2e - Misclassified validation examples (finalised candidate)
# The candidate is the model with the best cross-validated Macro-F1 on the training split (chosen without validation labels).

# %%
cand = cv_summary[cv_summary["model"] != DISPLAY["dummy"]].sort_values("cv_macro_f1", ascending=False).iloc[0]["model"]
cand_key = [k for k, v in DISPLAY.items() if v == cand][0]
print("finalised candidate:", cand)
proba, pred = val_proba[cand_key], val_pred[cand_key]
V = Xva.copy().reset_index(drop=True)
V["y"] = yva.values; V["p_churn"] = proba; V["pred"] = pred
V["error"] = np.where((V.y == 1) & (V.pred == 0), "FN (missed churner)", np.where((V.y == 0) & (V.pred == 1), "FP (false alarm)", "ok"))
wrong = V[V.error != "ok"]
print(wrong.error.value_counts().to_dict(), "of", len(V))

wrong = wrong.assign(conf=(wrong.p_churn - wrong.y).abs())
top = pd.concat([wrong[wrong.error.str.startswith("FN")].nlargest(7, "conf"), wrong[wrong.error.str.startswith("FP")].nlargest(7, "conf")])
show_cols = ["error", "p_churn", "tenure", "Contract", "InternetService", "PaymentMethod", "MonthlyCharges", "OnlineSecurity", "TechSupport", "SeniorCitizen"]
top[show_cols].to_csv(TABLES / "q2_misclassified_top.csv", index=False)
wrong[show_cols].to_csv(TABLES / "q2_misclassified_all.csv", index=False)
print(top[show_cols].round(2).to_string(index=False))

V["tenure_group"] = pd.cut(V.tenure, [-1, 12, 24, 48, 100], labels=["0-12", "13-24", "25-48", "49+"])
seg_rows = []
for col in ("Contract", "tenure_group", "InternetService", "PaymentMethod", "TechSupport"):
    for lvl, g in V.groupby(col, observed=True):
        pos, neg = g[g.y == 1], g[g.y == 0]
        seg_rows.append({"feature": col, "level": lvl, "n": len(g), "churn_rate": g.y.mean(),
                         "fn_rate_among_churners": (pos.pred == 0).mean() if len(pos) else np.nan,
                         "fp_rate_among_stayers": (neg.pred == 1).mean() if len(neg) else np.nan,
                         "share_of_errors": (g.error != "ok").sum() / (V.error != "ok").sum()})
seg = pd.DataFrame(seg_rows)
seg.to_csv(TABLES / "q2_error_segments.csv", index=False)
print(seg.round(3).to_string(index=False))

# %% [markdown]
# ## Decision threshold (out-of-fold predictions on the training split only)

# %%
oof = cross_val_predict(clone(tuned[cand_key]), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
ths = np.round(np.arange(0.10, 0.91, 0.05), 2)
th_rows = [{"threshold": t, "oof_macro_f1": f1_score(ytr, (oof >= t).astype(int), average="macro"),
            "oof_recall_churn": ((oof >= t) & (ytr == 1)).sum() / (ytr == 1).sum(),
            "oof_precision_churn": ((oof >= t) & (ytr == 1)).sum() / max((oof >= t).sum(), 1)} for t in ths]
th = pd.DataFrame(th_rows); th.to_csv(TABLES / "q2_threshold_oof.csv", index=False)
t_best = float(th.loc[th.oof_macro_f1.idxmax(), "threshold"])
_, _, m_t = evaluate(tuned[cand_key], Xva, yva, threshold=t_best)
_, _, m_05 = evaluate(tuned[cand_key], Xva, yva, threshold=0.5)
pd.DataFrame([{"threshold": 0.5, **m_05}, {"threshold": t_best, **m_t}]).to_csv(TABLES / "q2_threshold_val.csv", index=False)
print("best OOF threshold", t_best, "val macro-F1 at 0.5 / best:", round(m_05["macro_f1"], 4), round(m_t["macro_f1"], 4))

fig, ax = plt.subplots(figsize=(5.2, 3))
ax.plot(th.threshold, th.oof_macro_f1, label="Macro-F1"); ax.plot(th.threshold, th.oof_recall_churn, label="churn recall")
ax.plot(th.threshold, th.oof_precision_churn, label="churn precision"); ax.axvline(0.5, color="k", ls=":", lw=0.7)
ax.set_xlabel("decision threshold"); ax.set_title(f"Out-of-fold, {cand} (training split)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIGURES / "q2_threshold.png"); plt.close(fig)
