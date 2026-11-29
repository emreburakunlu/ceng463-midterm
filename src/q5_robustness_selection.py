# %% [markdown]
# # Q5 - Robustness, statistical comparison and model selection (before the test set)
# Everything in this script uses the training and validation splits only. At the end it writes the frozen
# selection record (`outputs/frozen/selection.json`). The test split is evaluated afterwards by `q5_final_test.py`.

# %%
import json
import time
import warnings
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate

from classifiers import CANDIDATES, DISPLAY, make_candidate
from common import FIGURES, NUMERIC, ROOT, SEED, TABLES, load_split

warnings.filterwarnings("ignore")
FROZEN = ROOT / "outputs" / "frozen"; FROZEN.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"logreg": "Logistic regression", "nb": "Naive Bayes", "knn": "k-NN", "tree": "Decision tree",
         "rf": "Random forest", "ada": "AdaBoost", "gb": "Gradient boosting"}
COLORS = dict(zip(CANDIDATES, ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#9d755d", "#72b7b2"]))

Xtr, ytr, Xva, yva, _Xte, _yte = load_split()   # test split deliberately unused
models = {n: make_candidate(n).fit(Xtr, ytr) for n in CANDIDATES}
print({n: type(m.named_steps["clf"]).__name__ for n, m in models.items()})

# %% [markdown]
# ## Q5a - Cross-validation of the finalised candidates (5-fold stratified x 3 repeats, same folds for all)

# %%
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
scoring = {"macro_f1": "f1_macro", "accuracy": "accuracy", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
fold = {}
rows = []
for n in CANDIDATES:
    r = cross_validate(clone(make_candidate(n)), Xtr, ytr, cv=cv, scoring=scoring, n_jobs=1)
    fold[n] = {m: r[f"test_{m}"] for m in scoring}
    rows.append({"model": NAMES[n], **{f"{m}_mean": fold[n][m].mean() for m in scoring}, **{f"{m}_std": fold[n][m].std() for m in scoring},
                 "folds_better_than_logreg": int((fold[n]["macro_f1"] > fold["logreg"]["macro_f1"]).sum()) if n != "logreg" else np.nan})
cvt = pd.DataFrame(rows); cvt.to_csv(TABLES / "q5_cv_candidates.csv", index=False)
pd.DataFrame({NAMES[n]: fold[n]["macro_f1"] for n in CANDIDATES}).to_csv(TABLES / "q5_cv_fold_scores_macro_f1.csv", index=False)
print(cvt.round(4).to_string(index=False))

# %% [markdown]
# ## Q5b - Robustness on validation data: two corruption scenarios, five severities each
# Every model sees exactly the same corrupted copies of the same validation customers (10 independent draws per severity).

# %%
std_tr = Xtr[NUMERIC].std()
SEVERITIES = {"noise": [0.0, 0.25, 0.5, 1.0, 2.0], "missing": [0.0, 0.05, 0.10, 0.20, 0.40]}
DRAWS = 10

def corrupt(scenario, s, seed):
    r = np.random.default_rng(seed)
    Xp = Xva.copy()
    if s == 0:
        return Xp
    if scenario == "noise":      # Gaussian measurement noise on the three numeric columns, s x training std, clipped at 0
        for c in NUMERIC:
            Xp[c] = np.clip(Xva[c] + r.standard_normal(len(Xva)) * s * std_tr[c], 0, None)
    else:                        # each feature cell is missing with probability s (all 19 feature columns)
        for c in Xp.columns:
            mask = r.random(len(Xp)) < s
            col = Xp[c].astype(object) if not pd.api.types.is_numeric_dtype(Xp[c]) else Xp[c].astype(float)
            Xp[c] = col.where(~mask, np.nan)
    return Xp

rob_rows = []
for scenario, sevs in SEVERITIES.items():
    for si, s in enumerate(sevs):
        for d in range(DRAWS if s > 0 else 1):
            Xp = corrupt(scenario, s, seed=SEED * 1000 + si * 100 + d + (0 if scenario == "noise" else 50_000))
            for n, m in models.items():
                p = m.predict_proba(Xp)[:, 1]
                rob_rows.append({"scenario": scenario, "severity": s, "draw": d, "model": n,
                                 "macro_f1": f1_score(yva, (p >= .5).astype(int), average="macro"), "roc_auc": roc_auc_score(yva, p)})
rob = pd.DataFrame(rob_rows)
rob_sum = rob.groupby(["scenario", "severity", "model"]).agg(macro_f1=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                                                          roc_auc=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std")).reset_index()
rob_sum.to_csv(TABLES / "q5_robustness.csv", index=False)
print(rob_sum[rob_sum.severity.isin([0.0, 1.0, 0.2, 2.0, 0.4])].round(3).to_string(index=False))

for metric, label, fname in (("macro_f1", "Macro-F1", "q5_robustness_macro_f1.png"), ("roc_auc", "ROC-AUC", "q5_robustness_auc.png")):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for a, (scenario, xl) in zip(ax, (("noise", "noise level (multiples of training std of tenure, charges)"), ("missing", "share of feature cells missing"))):
        for n in CANDIDATES:
            d = rob_sum[(rob_sum.scenario == scenario) & (rob_sum.model == n)].sort_values("severity")
            a.plot(d.severity, d[metric], "o-", ms=3, color=COLORS[n], label=NAMES[n])
            a.fill_between(d.severity, d[metric] - d[metric + "_std"].fillna(0), d[metric] + d[metric + "_std"].fillna(0), color=COLORS[n], alpha=0.12)
        a.set_xlabel(xl, fontsize=8)
    ax[0].set_ylabel(f"validation {label}"); ax[1].legend(fontsize=6.5, ncol=1); fig.tight_layout(); fig.savefig(FIGURES / fname); plt.close(fig)

# Retention = mean Macro-F1 over corrupted settings / clean Macro-F1 (clean = severity 0, same models)
clean = rob_sum[rob_sum.severity == 0].set_index(["scenario", "model"]).macro_f1
clean_f1 = {n: float(clean.xs(n, level="model").iloc[0]) for n in CANDIDATES}
corrupted = rob_sum[rob_sum.severity > 0].groupby("model").macro_f1.mean()
retention = {n: float(corrupted[n] / clean_f1[n]) for n in CANDIDATES}
print("retention", {n: round(v, 3) for n, v in retention.items()})

# %% [markdown]
# ## Q5c - Paired bootstrap confidence intervals for model differences

# %%
B = 5000
def boot_stats(y, P, seed):
    """Macro-F1 (threshold 0.5) and ROC-AUC for the same B bootstrap resamples of the rows, for every model."""
    r = np.random.default_rng(seed); n = len(y); idx = r.integers(0, n, (B, n)); yb = y[idx]
    out = {}
    for name, p in P.items():
        pb = p[idx]; pred = pb >= 0.5; f1s = []
        for cls in (1, 0):
            tp = ((yb == cls) & (pred == bool(cls))).sum(1); fp = ((yb != cls) & (pred == bool(cls))).sum(1); fn = ((yb == cls) & (pred != bool(cls))).sum(1)
            f1s.append(np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0))
        ranks = rankdata(pb, axis=1); n1 = yb.sum(1); n0 = n - n1
        auc = ((ranks * yb).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
        out[name] = {"macro_f1": (f1s[0] + f1s[1]) / 2, "auc": auc}
    return out

yv = yva.values
P_val = {n: m.predict_proba(Xva)[:, 1] for n, m in models.items()}
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
P_oof = {n: cross_val_predict(clone(make_candidate(n)), Xtr, ytr, cv=skf, method="predict_proba")[:, 1] for n in CANDIDATES}
bs_val, bs_oof = boot_stats(yv, P_val, SEED), boot_stats(ytr.values, P_oof, SEED + 1)
point = lambda y, P: {n: (f1_score(y, (p >= .5).astype(int), average="macro"), roc_auc_score(y, p)) for n, p in P.items()}
pt_val, pt_oof = point(yv, P_val), point(ytr.values, P_oof)

pairs = [("logreg", n) for n in CANDIDATES if n != "logreg"] + [("gb", "ada"), ("gb", "rf")]
rows = []
for a, b in pairs:
    for src, bs, pt in (("validation (n=%d)" % len(yv), bs_val, pt_val), ("out-of-fold (n=%d)" % len(ytr), bs_oof, pt_oof)):
        row = {"model_A": NAMES[a], "model_B": NAMES[b], "data": src}
        for key, k in (("macro_f1", "macro_f1"), ("auc", "auc")):
            d = bs[b][k] - bs[a][k]; lo, hi = np.percentile(d, [2.5, 97.5])
            row.update({f"delta_{key}": pt[b][0 if key == "macro_f1" else 1] - pt[a][0 if key == "macro_f1" else 1], f"{key}_lo": lo, f"{key}_hi": hi, f"{key}_p_better": float((d > 0).mean())})
        rows.append(row)
boot = pd.DataFrame(rows); boot.to_csv(TABLES / "q5_paired_bootstrap.csv", index=False)
print(boot.round(4).to_string(index=False))

# %% [markdown]
# ## Q5d - Multi-criteria selection table and weight sensitivity

# %%
def timing(n):
    ft, it = [], []
    for _ in range(3):
        m = make_candidate(n, n_jobs=1); t0 = time.perf_counter(); m.fit(Xtr, ytr); ft.append(time.perf_counter() - t0)
    for _ in range(5):
        t0 = time.perf_counter(); m.predict_proba(Xva); it.append(time.perf_counter() - t0)
    return float(np.median(ft)), float(np.median(it)) * 1000
tm = {n: timing(n) for n in CANDIDATES}
interp = {"tree": 5, "logreg": 4, "nb": 4, "ada": 3, "gb": 2, "rf": 2, "knn": 2}           # expert judgement, 1 (opaque) to 5 (rules / coefficients)
n_tuned = {"logreg": 2, "nb": 2, "knn": 2, "tree": 4, "rf": 3, "ada": 3, "gb": 3}
n_prep = {"logreg": 3, "nb": 3, "knn": 3, "tree": 2, "rf": 2, "ada": 2, "gb": 2}           # impute+scale+one-hot, impute+bin+one-hot, impute+one-hot
raw = pd.DataFrame({
    "cv_macro_f1": {n: fold[n]["macro_f1"].mean() for n in CANDIDATES}, "cv_pr_auc": {n: fold[n]["pr_auc"].mean() for n in CANDIDATES},
    "retention": retention, "interpretability": interp,
    "train_s": {n: tm[n][0] for n in CANDIDATES}, "infer_ms": {n: tm[n][1] for n in CANDIDATES},
    "complexity_points": {n: n_tuned[n] + n_prep[n] for n in CANDIDATES}})
raw.to_csv(TABLES / "q5_criteria_raw.csv")
mm = lambda s: (s - s.min()) / (s.max() - s.min())
score = pd.DataFrame({
    "performance": (mm(raw.cv_macro_f1) + mm(raw.cv_pr_auc)) / 2,
    "robustness": mm(raw.retention),
    "interpretability": mm(raw.interpretability),
    "cost": 1 - (mm(np.log10(raw.train_s)) + mm(np.log10(raw.infer_ms))) / 2,
    "simplicity": 1 - mm(raw.complexity_points)})
CRIT = list(score.columns)
BASE_W = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.20, "cost": 0.10, "simplicity": 0.10}
w0 = np.array([BASE_W[c] for c in CRIT]); score["total"] = score[CRIT].values @ w0
score.to_csv(TABLES / "q5_criteria_scores.csv"); print(score.round(3).sort_values("total", ascending=False))

# one-at-a-time: weight of one criterion from 0 to 1, the others keep their relative proportions
grid = np.linspace(0, 1, 101); win_oat, curves = {}, {}
for j, c in enumerate(CRIT):
    others = np.delete(w0, j) / np.delete(w0, j).sum(); tot = {n: [] for n in CANDIDATES}; winners = []
    for w in grid:
        wv = np.insert(others * (1 - w), j, w); t = score[CRIT].values @ wv
        for n, v in zip(score.index, t): tot[n].append(v)
        winners.append(score.index[int(np.argmax(t))])
    curves[c] = tot; win_oat[c] = winners
sw = []
for c in CRIT:
    wins = pd.Series(win_oat[c]); ch = [(grid[i], wins[i - 1], wins[i]) for i in range(1, len(wins)) if wins[i] != wins[i - 1]]
    sw.append({"criterion": c, "base_weight": BASE_W[c], "winner_at_base": score.total.idxmax(),
               "winners_over_range": ", ".join(NAMES[w] for w in pd.unique(wins)), "switch_points": "; ".join(f"{g:.2f}: {NAMES[a]} -> {NAMES[b]}" for g, a, b in ch)})
pd.DataFrame(sw).to_csv(TABLES / "q5_sensitivity_oat.csv", index=False); print(pd.DataFrame(sw).to_string(index=False))

rng = np.random.default_rng(SEED)
W = rng.dirichlet(np.ones(len(CRIT)), 20_000); T = score[CRIT].values @ W.T
mc = pd.Series(np.bincount(T.argmax(0), minlength=len(CANDIDATES)) / W.shape[0], index=score.index)
# a more informative prior: weights within +/-50% of the base weights, renormalised
Wn = w0 * rng.uniform(0.5, 1.5, (20_000, len(CRIT))); Wn /= Wn.sum(1, keepdims=True)
mc_near = pd.Series(np.bincount((score[CRIT].values @ Wn.T).argmax(0), minlength=len(CANDIDATES)) / Wn.shape[0], index=score.index)
pd.DataFrame({"model": [NAMES[n] for n in score.index], "win_share_random_weights": mc.values, "win_share_near_base_weights": mc_near.values}).to_csv(TABLES / "q5_sensitivity_mc.csv", index=False)
print(pd.DataFrame({"random": mc, "near_base": mc_near}).round(3))

fig, ax = plt.subplots(1, 5, figsize=(14, 2.8), sharey=True)
for a, c in zip(ax, CRIT):
    for n in CANDIDATES: a.plot(grid, curves[c][n], color=COLORS[n], label=NAMES[n], lw=1.3)
    a.axvline(BASE_W[c], color="k", ls=":", lw=0.8); a.set_title(f"weight of {c}", fontsize=8.5); a.set_xlabel("weight")
ax[0].set_ylabel("weighted total score"); ax[-1].legend(fontsize=6, loc="lower right"); fig.tight_layout(); fig.savefig(FIGURES / "q5_weight_sensitivity.png"); plt.close(fig)

# %% [markdown]
# ## Freeze: hyperparameters and selection rule are written down before the test split is read

# %%
selected = score.total.idxmax()
frozen = {
    "date": str(date.today()), "seed": SEED,
    "selection_rule": "Highest weighted multi-criteria score (base weights below) computed from training-split CV, validation-split robustness and measured cost. No test metric is used.",
    "criteria_weights": BASE_W, "selected_model": selected, "selected_model_name": NAMES[selected],
    "scores": {n: float(score.total[n]) for n in CANDIDATES},
    "refit_rule": "Each candidate is refitted on train+validation rows with the frozen hyperparameters, then evaluated once on the test split.",
    "hyperparameters": {n: {k: (None if v is None else v) for k, v in make_candidate(n).get_params().items()
                            if k.startswith(("clf__", "pre__num__kbins")) and isinstance(v, (str, int, float, type(None), bool))} for n in CANDIDATES},
    "threshold": 0.5,
}
# The record used in the report is the committed outputs/frozen/selection.json; a re-run never overwrites it
# (timings are re-measured and can shift the weighted totals slightly).
target = FROZEN / "selection.json"
if target.exists():
    target = FROZEN / "selection_rerun.json"
target.write_text(json.dumps(frozen, indent=2, default=str))
print("frozen selection:", selected, {n: round(v, 3) for n, v in frozen["scores"].items()})
