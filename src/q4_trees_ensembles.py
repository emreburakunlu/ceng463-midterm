# %% [markdown]
# # Q4 - Decision trees, bagging and boosting
# Same data, frozen split and protocol as Q2: 5-fold stratified CV on the training split chooses hyperparameters
# (selection metric Macro-F1). The validation split is used for reporting, curves and importance checks.
# The test split is not read.

# %%
import json
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, log_loss, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, plot_tree

from classifiers import DISPLAY, GRIDS_Q4, build, build_tree_model
from common import CATEGORICAL, FIGURES, NUMERIC, ROOT, SEED, TABLES, load_split, make_preprocessor

warnings.filterwarnings("ignore")
PRED = ROOT / "outputs" / "predictions"; PRED.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(SEED)

Xtr, ytr, Xva, yva, _Xte, _yte = load_split()   # test split deliberately unused
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
RETUNE = os.environ.get("RETUNE", "1") == "1"
PARAMS_PATH = TABLES / "q4_best_params.json"
scoring = {"macro_f1": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision"}

# %% [markdown]
# ## Q4a - Tune the four tree-based models (plus the strongest non-tree model from Q2)

# %%
def jsonable(v):
    return v if (v is None or isinstance(v, (str, int, float, bool))) else float(v)

if RETUNE:
    best, grids = {}, {}
    for name, grid in GRIDS_Q4.items():
        t0 = time.perf_counter()
        gs = GridSearchCV(build_tree_model(name), grid, cv=cv, scoring=scoring, refit="macro_f1", n_jobs=1 if name == "rf" else -1)
        gs.fit(Xtr, ytr)
        best[name] = {k: jsonable(v) for k, v in gs.best_params_.items()}
        res = pd.DataFrame(gs.cv_results_)
        cols = [c for c in res.columns if c.startswith("param_")] + ["mean_test_macro_f1", "std_test_macro_f1", "mean_test_roc_auc", "mean_test_pr_auc", "rank_test_macro_f1"]
        res[cols].sort_values("rank_test_macro_f1").to_csv(TABLES / f"q4_cv_grid_{name}.csv", index=False)
        print(f"{name}: {best[name]} CV Macro-F1 {gs.best_score_:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    PARAMS_PATH.write_text(json.dumps(best, indent=2))
best = json.loads(PARAMS_PATH.read_text())

def make(name, n_jobs=-1):
    m = build_tree_model(name, n_jobs=n_jobs)
    m.set_params(**best[name])
    return m

# Reference: strongest non-tree classifier from Q2 (logistic regression, tuned values from q2_best_params.json)
q2 = json.loads((TABLES / "q2_best_params.json").read_text())["logreg"]
def make_lr():
    m = build("logreg"); m.set_params(clf__C=q2["clf__C"], clf__class_weight=q2["clf__class_weight"]); return m

models = {"logreg": make_lr(), "tree": make("tree"), "rf": make("rf"), "ada": make("ada"), "gb": make("gb")}
DISPLAY["logreg"] = "Logistic regression (Q2 reference)"

# %% [markdown]
# ## Q4b - Single tree: Gini vs entropy, tuning, a small tree and three decision paths

# %%
g = pd.read_csv(TABLES / "q4_cv_grid_tree.csv")
crit_rows = []
for crit, d in g.groupby("param_clf__criterion"):
    top = d.sort_values("mean_test_macro_f1", ascending=False).iloc[0]
    m = clone(models["tree"]).set_params(clf__criterion=crit, clf__max_depth=None if pd.isna(top.param_clf__max_depth) else int(top.param_clf__max_depth),
                                         clf__min_samples_leaf=int(top.param_clf__min_samples_leaf), clf__ccp_alpha=float(top.param_clf__ccp_alpha)).fit(Xtr, ytr)
    p = m.predict_proba(Xva)[:, 1]
    crit_rows.append({"criterion": crit, "max_depth": top.param_clf__max_depth, "min_samples_leaf": int(top.param_clf__min_samples_leaf),
                      "ccp_alpha": float(top.param_clf__ccp_alpha), "cv_macro_f1": top.mean_test_macro_f1, "cv_std": top.std_test_macro_f1,
                      "val_macro_f1": f1_score(yva, (p >= .5).astype(int), average="macro"), "val_roc_auc": roc_auc_score(yva, p)})
# paired comparison at fixed settings (everything equal except the criterion), mean CV Macro-F1 over the whole grid
paired = g.groupby("param_clf__criterion").mean_test_macro_f1.agg(["mean", "max"]).reset_index()
crit = pd.DataFrame(crit_rows); crit.to_csv(TABLES / "q4_tree_criterion.csv", index=False); paired.to_csv(TABLES / "q4_tree_criterion_grid_mean.csv", index=False)
print(crit.round(4).to_string(index=False)); print(paired.round(4))

# tuning effect of depth / leaf / ccp: CV Macro-F1 summary of the grid (best per value)
sens = []
for par in ("param_clf__max_depth", "param_clf__min_samples_leaf", "param_clf__ccp_alpha"):
    d = g.assign(**{par: g[par].fillna('None').astype(str)}).groupby(par).mean_test_macro_f1.max().reset_index()
    d.columns = ["value", "best_cv_macro_f1"]; d.insert(0, "parameter", par.replace("param_clf__", "")); sens.append(d)
pd.concat(sens).to_csv(TABLES / "q4_tree_sensitivity.csv", index=False)

# Small, readable tree (depth 3) with the better criterion and the tuned leaf size
best_crit = crit.sort_values("cv_macro_f1", ascending=False).iloc[0]["criterion"]
small = clone(models["tree"]).set_params(clf__criterion=best_crit, clf__max_depth=3, clf__min_samples_leaf=best["tree"]["clf__min_samples_leaf"], clf__ccp_alpha=0.0).fit(Xtr, ytr)
pre, tree = small.named_steps["pre"], small.named_steps["clf"]
fn = list(pre.get_feature_names_out())
fig, ax = plt.subplots(figsize=(13, 5.2))
plot_tree(tree, feature_names=fn, class_names=["stay", "churn"], filled=True, impurity=False, proportion=False, rounded=True, fontsize=7, ax=ax)
fig.savefig(FIGURES / "q4_small_tree.png", bbox_inches="tight"); plt.close(fig)
ps = small.predict_proba(Xva)[:, 1]
small_m = {"criterion": best_crit, "val_macro_f1": f1_score(yva, (ps >= .5).astype(int), average="macro"), "val_accuracy": accuracy_score(yva, (ps >= .5).astype(int)),
           "val_roc_auc": roc_auc_score(yva, ps), "leaf_min": best["tree"]["clf__min_samples_leaf"]}
print("small tree:", small_m)

# decision paths (leaves) with training and validation statistics
Ztr_t, Zva_t = pre.transform(Xtr), pre.transform(Xva)
leaf_tr, leaf_va = tree.apply(Ztr_t), tree.apply(Zva_t)
t = tree.tree_
def paths(node=0, conds=()):
    if t.children_left[node] == -1:
        yield node, conds; return
    name, thr = fn[t.feature[node]], t.threshold[node]
    binary = name not in NUMERIC and name != "SeniorCitizen" or name == "SeniorCitizen"
    is_dummy = "_" in name and name.split("_")[0] in CATEGORICAL or any(name.startswith(c + "_") for c in CATEGORICAL)
    left = f"NOT {name}" if is_dummy else f"{name} <= {thr:.1f}" if name != "SeniorCitizen" else "SeniorCitizen = 0"
    right = f"{name}" if is_dummy else f"{name} > {thr:.1f}" if name != "SeniorCitizen" else "SeniorCitizen = 1"
    yield from paths(t.children_left[node], conds + (left,)); yield from paths(t.children_right[node], conds + (right,))
rows = []
for leaf, conds in paths():
    mtr, mva = leaf_tr == leaf, leaf_va == leaf
    rows.append({"leaf": leaf, "rule": " AND ".join(conds), "n_train": int(mtr.sum()), "train_churn_rate": float(ytr[mtr].mean()),
                 "n_val": int(mva.sum()), "val_churn_rate": float(yva[mva].mean()) if mva.sum() else np.nan,
                 "prediction": "churn" if ytr[mtr].mean() >= 0.5 else "stay"})
leaves = pd.DataFrame(rows).sort_values("train_churn_rate", ascending=False)
leaves.to_csv(TABLES / "q4_small_tree_leaves.csv", index=False); print(leaves.round(3).to_string(index=False))

# %% [markdown]
# ## Q4c - Random forest: trees, depth, features; variance and tree correlation

# %%
bp = best["rf"]
def rf_with(**kw):
    p = dict(n_estimators=300, max_depth=bp["clf__max_depth"], max_features=bp["clf__max_features"], min_samples_leaf=bp["clf__min_samples_leaf"],
             random_state=SEED, n_jobs=-1); p.update(kw)
    return p
Ztr_f, Zva_f = make_preprocessor("tree").fit(Xtr).transform(Xtr), make_preprocessor("tree").fit(Xtr).transform(Xva)   # fit on training rows only
def scores(m):
    ptr, pva = m.predict_proba(Ztr_f)[:, 1], m.predict_proba(Zva_f)[:, 1]
    return {"train_macro_f1": f1_score(ytr, (ptr >= .5).astype(int), average="macro"), "val_macro_f1": f1_score(yva, (pva >= .5).astype(int), average="macro"),
            "train_auc": roc_auc_score(ytr, ptr), "val_auc": roc_auc_score(yva, pva)}
def tree_corr(m):
    P = np.array([e.predict_proba(Zva_f)[:, 1] for e in m.estimators_]); C = np.corrcoef(P); off = C[~np.eye(len(C), dtype=bool)]
    single = np.mean([roc_auc_score(yva, p) for p in P])
    return float(np.nanmean(off)), float(single)

rf_rows = []
for n in (1, 5, 10, 25, 50, 100, 200, 400, 800):
    m = RandomForestClassifier(**rf_with(n_estimators=n)).fit(Ztr_f, ytr); rf_rows.append({"study": "n_trees", "value": n, **scores(m)})
for d in (1, 2, 3, 5, 8, 12, 16, None):
    m = RandomForestClassifier(**rf_with(max_depth=d)).fit(Ztr_f, ytr); rf_rows.append({"study": "max_depth", "value": "None" if d is None else d, **scores(m)})
n_feat = Ztr_f.shape[1]
for k in (1, 2, 4, 7, 12, 22, n_feat):
    m = RandomForestClassifier(**rf_with(max_features=k)).fit(Ztr_f, ytr); c, s = tree_corr(m)
    rf_rows.append({"study": "max_features", "value": k, **scores(m), "mean_tree_correlation": c, "single_tree_val_auc": s})
rf_study = pd.DataFrame(rf_rows); rf_study.to_csv(TABLES / "q4_rf_studies.csv", index=False); print(rf_study.round(4).to_string(index=False))

# one deep tree vs bagged forest (variance): validation AUC over 30 bootstrap refits of the single tree
single_auc = []
for b in range(30):
    ii = rng.integers(0, len(Ztr_f), len(Ztr_f))
    d = DecisionTreeClassifier(random_state=b, min_samples_leaf=1).fit(Ztr_f[ii], ytr.values[ii]); single_auc.append(roc_auc_score(yva, d.predict_proba(Zva_f)[:, 1]))
print("fully grown single tree: bootstrap val AUC mean %.4f std %.4f" % (np.mean(single_auc), np.std(single_auc)))
pd.DataFrame([{"mean_val_auc_single_tree": np.mean(single_auc), "std_val_auc_single_tree": np.std(single_auc)}]).to_csv(TABLES / "q4_single_tree_variance.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(11.5, 3))
for a, study, xl in zip(ax, ("n_trees", "max_depth", "max_features"), ("number of trees (log)", "max depth", "max features per split")):
    d = rf_study[rf_study.study == study]; x = range(len(d)) if study == "max_depth" else d.value.astype(float)
    a.plot(x, d.train_macro_f1, "o--", label="train Macro-F1", ms=3); a.plot(x, d.val_macro_f1, "o-", label="validation Macro-F1", ms=3)
    a.plot(x, d.val_auc, "s-", label="validation ROC-AUC", ms=3, color="#59a14f"); a.set_xlabel(xl)
    if study == "n_trees": a.set_xscale("log")
    if study == "max_features": a.set_xscale("log")
    if study == "max_depth": a.set_xticks(list(x)); a.set_xticklabels(d.value.astype(str))
ax[0].legend(fontsize=6.5); fig.tight_layout(); fig.savefig(FIGURES / "q4_rf_studies.png"); plt.close(fig)

# %% [markdown]
# ## Q4d - Boosting: estimators and learning rate (sequential error correction)

# %%
def staged_curves(est, name, lrs):
    rows = []
    for lr in lrs:
        m = clone(est).set_params(learning_rate=lr, n_estimators=400).fit(Ztr_f, ytr)
        for i, (ptr, pva) in enumerate(zip(m.staged_predict_proba(Ztr_f), m.staged_predict_proba(Zva_f)), 1):
            if i in (1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400):
                rows.append({"model": name, "learning_rate": lr, "n_estimators": i, "train_logloss": log_loss(ytr, ptr), "val_logloss": log_loss(yva, pva),
                             "val_macro_f1": f1_score(yva, (pva[:, 1] >= .5).astype(int), average="macro"), "val_auc": roc_auc_score(yva, pva[:, 1])})
    return rows
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
ada_est = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=best["ada"]["clf__estimator__max_depth"], random_state=SEED), random_state=SEED)
gb_est = GradientBoostingClassifier(max_depth=best["gb"]["clf__max_depth"], random_state=SEED)
boost = pd.DataFrame(staged_curves(ada_est, "AdaBoost", (0.03, 0.1, 0.3, 1.0)) + staged_curves(gb_est, "Gradient boosting", (0.01, 0.03, 0.1, 0.3)))
boost.to_csv(TABLES / "q4_boosting_curves.csv", index=False)
print(boost[boost.n_estimators.isin([50, 100, 400])].round(4).to_string(index=False))

fig, ax = plt.subplots(2, 2, figsize=(9.5, 6))
for c, mname in enumerate(("AdaBoost", "Gradient boosting")):
    d = boost[boost.model == mname]
    for lr, dd in d.groupby("learning_rate"):
        ax[0, c].plot(dd.n_estimators, dd.val_auc, label=f"lr={lr}"); ax[1, c].plot(dd.n_estimators, dd.val_macro_f1, label=f"lr={lr}")
    ax[0, c].set_title(f"{mname}: validation ROC-AUC"); ax[1, c].set_title(f"{mname}: validation Macro-F1 (threshold 0.5)")
    for r in (0, 1): ax[r, c].set_xscale("log"); ax[r, c].set_xlabel("number of estimators")
    ax[0, c].set_ylim(0.74, 0.85); ax[1, c].set_ylim(0.4, 0.78); ax[0, c].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIGURES / "q4_boosting_curves.png"); plt.close(fig)

# Gradient boosting log-loss (a proper score for its probabilities): training vs validation
fig, ax = plt.subplots(1, 4, figsize=(11.5, 2.8), sharey=True)
d = boost[boost.model == "Gradient boosting"]
for a_, (lr, dd) in zip(ax, d.groupby("learning_rate")):
    a_.plot(dd.n_estimators, dd.train_logloss, "--", label="train"); a_.plot(dd.n_estimators, dd.val_logloss, label="validation")
    a_.set_xscale("log"); a_.set_title(f"learning rate {lr}", fontsize=8.5); a_.set_xlabel("number of estimators")
ax[0].set_ylabel("log-loss"); ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(FIGURES / "q4_gb_logloss.png"); plt.close(fig)

# %% [markdown]
# ## Q4e - Comparison: accuracy, Macro-F1, time, importance

# %%
rows, proba = [], {}
for name, model in models.items():
    r = cross_validate(clone(model), Xtr, ytr, cv=cv, scoring=scoring, n_jobs=1)
    fit_t, inf_t = [], []
    for _ in range(3):
        mm = clone(model)
        if name == "rf": mm.set_params(clf__n_jobs=1)          # single-thread timing for a fair comparison
        t0 = time.perf_counter(); mm.fit(Xtr, ytr); fit_t.append(time.perf_counter() - t0)
    for _ in range(5):
        t0 = time.perf_counter(); p = mm.predict_proba(Xva)[:, 1]; inf_t.append(time.perf_counter() - t0)
    proba[name] = p; pred = (p >= .5).astype(int); pr, rc, f, _ = precision_recall_fscore_support(yva, pred, labels=[0, 1], zero_division=0)
    rows.append({"model": DISPLAY[name], "cv_macro_f1": r["test_macro_f1"].mean(), "cv_macro_f1_std": r["test_macro_f1"].std(),
                 "cv_roc_auc": r["test_roc_auc"].mean(), "val_accuracy": accuracy_score(yva, pred), "val_macro_f1": f1_score(yva, pred, average="macro"),
                 "val_roc_auc": roc_auc_score(yva, p), "val_pr_auc": average_precision_score(yva, p), "p_churn": pr[1], "r_churn": rc[1],
                 "train_time_s": float(np.median(fit_t)), "inference_ms": float(np.median(inf_t)) * 1000})
comp = pd.DataFrame(rows); comp.to_csv(TABLES / "q4_comparison.csv", index=False); print(comp.round(4).to_string(index=False))
pd.DataFrame({"y": yva.values, **proba}).to_csv(PRED / "q4_val_proba.csv", index=False)

# %%
# Built-in (impurity) importance aggregated to the original columns vs permutation importance on held-out validation data
raw_cols = list(Xtr.columns)
def group_of(feat):
    for c in sorted(CATEGORICAL, key=len, reverse=True):
        if feat.startswith(c + "_"): return c
    return feat
imp_rows = {}
perm_all = {}
for name in ("tree", "rf", "ada", "gb"):
    m = clone(models[name]).fit(Xtr, ytr)
    fi = pd.Series(m.named_steps["clf"].feature_importances_, index=m.named_steps["pre"].get_feature_names_out())
    imp_rows[name] = fi.groupby(group_of).sum().reindex(raw_cols)
    pi = permutation_importance(m, Xva, yva, scoring="roc_auc", n_repeats=20, random_state=SEED, n_jobs=1)   # permutes the original columns
    perm_all[name] = pd.Series(pi.importances_mean, index=raw_cols)
imp = pd.concat({f"builtin_{k}": v for k, v in imp_rows.items()} | {f"perm_{k}": v for k, v in perm_all.items()}, axis=1)
imp.to_csv(TABLES / "q4_importance.csv");
agree = {n: float(stats.spearmanr(imp_rows[n], perm_all[n]).statistic) for n in imp_rows}
print(imp.round(4).sort_values("perm_rf", ascending=False).head(10)); print("Spearman built-in vs permutation:", agree)
pd.Series(agree).to_csv(TABLES / "q4_importance_agreement.csv")

top = imp.sort_values("perm_rf", ascending=False).head(10)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
y_pos = np.arange(len(top))
ax[0].barh(y_pos, top.builtin_rf, color="#4c78a8"); ax[0].set_yticks(y_pos); ax[0].set_yticklabels(top.index); ax[0].invert_yaxis(); ax[0].set_title("Random forest: built-in (impurity) importance")
ax[1].barh(y_pos, top.perm_rf, color="#e45756"); ax[1].set_yticks(y_pos); ax[1].set_yticklabels(top.index); ax[1].invert_yaxis(); ax[1].set_title("Random forest: permutation importance (validation AUC drop)")
fig.tight_layout(); fig.savefig(FIGURES / "q4_importance.png"); plt.close(fig)

# %% [markdown]
# ### When importance misleads
# Case 1: impurity importance favours high-cardinality columns. Add one pure-noise numeric column and one pure-noise binary column.
# Case 2: correlated predictors share credit. Permuting `tenure`, `MonthlyCharges`, `TotalCharges` one at a time vs together.

# %%
pre_f = make_preprocessor("tree").fit(Xtr); names_f = list(pre_f.get_feature_names_out())
noise_tr = np.column_stack([rng.standard_normal(len(Ztr_f)), rng.integers(0, 2, len(Ztr_f))])
noise_va = np.column_stack([rng.standard_normal(len(Zva_f)), rng.integers(0, 2, len(Zva_f))])
A_tr, A_va = np.hstack([Ztr_f, noise_tr]), np.hstack([Zva_f, noise_va]); names_n = names_f + ["NOISE_numeric", "NOISE_binary"]
rfn = RandomForestClassifier(**rf_with()).fit(A_tr, ytr)
imp_n = pd.Series(rfn.feature_importances_, index=names_n)
pi_n = permutation_importance(rfn, A_va, yva, scoring="roc_auc", n_repeats=20, random_state=SEED, n_jobs=1)
perm_n = pd.Series(pi_n.importances_mean, index=names_n)
case1 = pd.DataFrame({"impurity_importance": imp_n, "impurity_rank": imp_n.rank(ascending=False), "permutation_auc_drop": perm_n, "permutation_rank": perm_n.rank(ascending=False)})
case1.loc[["NOISE_numeric", "NOISE_binary"]].to_csv(TABLES / "q4_case1_noise.csv")
print(case1.loc[["NOISE_numeric", "NOISE_binary"]].round(4), "\nof", len(names_n), "columns; real columns ranked below the noise column by impurity:",
      int((imp_n.drop(["NOISE_numeric", "NOISE_binary"]) < imp_n["NOISE_numeric"]).sum()))
case1_extra = {"n_columns": len(names_n), "real_below_noise_numeric_impurity": int((imp_n.drop(["NOISE_numeric", "NOISE_binary"]) < imp_n["NOISE_numeric"]).sum()),
               "real_below_noise_numeric_permutation": int((perm_n.drop(["NOISE_numeric", "NOISE_binary"]) < perm_n["NOISE_numeric"]).sum())}
(TABLES / "q4_case1_summary.json").write_text(json.dumps(case1_extra, indent=2))

rf_pipe = clone(models["rf"]).fit(Xtr, ytr)
grp = ["tenure", "MonthlyCharges", "TotalCharges"]
base_auc = roc_auc_score(yva, rf_pipe.predict_proba(Xva)[:, 1])
def perm_auc(cols, reps=30):
    out = []
    for r in range(reps):
        Xp = Xva.copy(); order = rng.permutation(len(Xp)); Xp[cols] = Xva[cols].values[order]   # same permutation for all listed columns
        out.append(base_auc - roc_auc_score(yva, rf_pipe.predict_proba(Xp)[:, 1]))
    return float(np.mean(out)), float(np.std(out))
c2 = [{"permuted columns": c, "auc_drop": perm_auc([c])[0], "std": perm_auc([c])[1]} for c in grp]
c2.append({"permuted columns": "tenure+MonthlyCharges+TotalCharges (jointly)", "auc_drop": perm_auc(grp)[0], "std": perm_auc(grp)[1]})
c2.append({"permuted columns": "Contract", "auc_drop": perm_auc(["Contract"])[0], "std": perm_auc(["Contract"])[1]})
c2 = pd.DataFrame(c2); c2["sum_of_individual_drops"] = c2.loc[:2, "auc_drop"].sum(); c2.to_csv(TABLES / "q4_case2_correlated.csv", index=False)
print(c2.round(4)); print("baseline val AUC", round(base_auc, 4))
