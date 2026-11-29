# %% [markdown]
# # Q3 - Numerical regression, regularisation and generalisation
# Dataset: California Housing (20,640 census block groups, target = median house value in units of 100,000 USD).
# Hyperparameters are chosen by 5-fold CV on the training split (metric: RMSE). The validation split is used for
# curves, reporting and residual analysis. The test split is not read.

# %%
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import FIGURES, SEED, TABLES
from regression import (FEATURES_R, REG_DISPLAY, REG_SPLIT, TARGET_R, build_reg, load_reg, make_reg_split,
                        load_reg_split, pipe, prep_steps)

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(SEED)

# %% [markdown]
# ## Q3a - Audit and leakage-safe partitions

# %%
df = load_reg()
y_all = df[TARGET_R]
def iqr_out(s):
    q1, q3 = s.quantile([.25, .75]); k = 1.5 * (q3 - q1)
    return int(((s < q1 - k) | (s > q3 + k)).sum())
audit = {
    "rows": len(df), "missing_cells": int(df.isna().sum().sum()), "duplicate_rows": int(df.duplicated().sum()),
    "target_mean": y_all.mean(), "target_median": y_all.median(), "target_std": y_all.std(),
    "target_skew": float(stats.skew(y_all)), "target_min": y_all.min(), "target_max": y_all.max(),
    "target_capped_at_5": int((y_all >= 5.0).sum()), "target_capped_share": float((y_all >= 5.0).mean()),
    "houseage_capped_52": int((df.HouseAge >= 52).sum()),
    "iqr_outliers": {c: iqr_out(df[c]) for c in FEATURES_R},
    "feature_max": {c: float(df[c].max()) for c in ("AveRooms", "AveBedrms", "AveOccup", "Population")},
    "feature_p99": {c: float(df[c].quantile(.99)) for c in ("AveRooms", "AveBedrms", "AveOccup", "Population")},
}
corr = df.corr()
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(FEATURES_R) for b in FEATURES_R[i + 1:]]
audit["top_correlated_pairs"] = [(a, b, round(float(r), 3)) for a, b, r in sorted(pairs, key=lambda t: -abs(t[2]))[:4]]
audit["corr_with_target"] = {c: round(float(corr.loc[c, TARGET_R]), 3) for c in FEATURES_R}

# Variance inflation factors: VIF_j = 1 / (1 - R^2 of feature j regressed on the others)
X_std = (df[FEATURES_R] - df[FEATURES_R].mean()) / df[FEATURES_R].std()
vif = {}
for c in FEATURES_R:
    others = X_std.drop(columns=c).values
    r2 = LinearRegression().fit(others, X_std[c]).score(others, X_std[c])
    vif[c] = 1 / (1 - r2)
audit["vif"] = {k: round(v, 2) for k, v in vif.items()}
print(json.dumps(audit, indent=2, default=float))
(TABLES / "q3_audit.json").write_text(json.dumps(audit, indent=2, default=float))

split = make_reg_split(df)
REG_SPLIT.write_text(json.dumps({k: v.tolist() for k, v in split.items()} | {"seed": SEED}))
sizes = pd.DataFrame({"split": list(split), "n": [len(v) for v in split.values()],
                      "target_mean": [y_all.iloc[v].mean() for v in split.values()],
                      "target_std": [y_all.iloc[v].std() for v in split.values()],
                      "share_capped": [(y_all.iloc[v] >= 5).mean() for v in split.values()]})
sizes.to_csv(TABLES / "q3_split_sizes.csv", index=False); print(sizes)

fig, ax = plt.subplots(1, 3, figsize=(11, 3))
ax[0].hist(y_all, bins=50, color="#4c78a8"); ax[0].set_xlabel("MedHouseVal (100k USD)"); ax[0].set_title("Target (capped at 5.0)")
im = ax[1].imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax[1].set_xticks(range(9)); ax[1].set_yticks(range(9)); ax[1].set_xticklabels(corr.columns, rotation=90, fontsize=6); ax[1].set_yticklabels(corr.columns, fontsize=6)
ax[1].set_title("Correlation"); fig.colorbar(im, ax=ax[1], fraction=0.046)
sc = ax[2].scatter(df.Longitude, df.Latitude, c=y_all, s=2, cmap="viridis"); ax[2].set_title("Location, coloured by target")
ax[2].set_xlabel("Longitude"); ax[2].set_ylabel("Latitude"); fig.colorbar(sc, ax=ax[2], fraction=0.046)
fig.tight_layout(); fig.savefig(FIGURES / "q3_audit_overview.png"); plt.close(fig)

Xtr, ytr, Xva, yva, _Xte, _yte = load_reg_split()   # test split deliberately unused
print(len(Xtr), len(Xva))
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

# %% [markdown]
# ## Q3b/d - Fit and tune Dummy, OLS, Ridge, Lasso, tree, random forest

# %%
def regression_metrics(y, p):
    return {"mae": mean_absolute_error(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))), "r2": r2_score(y, p)}

grids = {
    "ridge": {"model__alpha": np.logspace(-3, 3, 13)},
    "lasso": {"model__alpha": np.logspace(-5, 0, 21)},
    "tree": {"model__max_depth": [3, 5, 7, 9, 12, 16], "model__min_samples_leaf": [1, 5, 20]},
    "rf": {"model__min_samples_leaf": [1, 3, 8], "model__max_features": [0.33, 0.6, 1.0]},
}
tuned, best, cvres = {}, {}, {}
for name in ("dummy", "ols"):
    tuned[name] = build_reg(name).fit(Xtr, ytr)
for name, g in grids.items():
    gs = GridSearchCV(build_reg(name), g, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1, refit=True)
    gs.fit(Xtr, ytr)
    tuned[name] = gs.best_estimator_
    best[name] = {k.replace("model__", ""): (float(v) if not isinstance(v, (int, str)) else v) for k, v in gs.best_params_.items()}
    r = pd.DataFrame(gs.cv_results_); r["cv_rmse"] = -r["mean_test_score"]; r["cv_rmse_std"] = r["std_test_score"]
    cvres[name] = r
    r[[c for c in r.columns if c.startswith("param_")] + ["cv_rmse", "cv_rmse_std"]].sort_values("cv_rmse").to_csv(TABLES / f"q3_cv_grid_{name}.csv", index=False)
    print(name, best[name], "CV RMSE = %.4f (std %.4f)" % (-gs.best_score_, r.loc[gs.best_index_, "cv_rmse_std"]))
(TABLES / "q3_best_params.json").write_text(json.dumps(best, indent=2))

rows, preds = [], {}
for name in ("dummy", "ols", "ridge", "lasso", "tree", "rf"):
    m = tuned[name]
    preds[name] = m.predict(Xva)
    tr = regression_metrics(ytr, m.predict(Xtr)); va = regression_metrics(yva, preds[name])
    rows.append({"model": REG_DISPLAY[name], "train_rmse": tr["rmse"], "val_mae": va["mae"], "val_rmse": va["rmse"], "val_r2": va["r2"]})
val = pd.DataFrame(rows)
val.to_csv(TABLES / "q3_val_metrics.csv", index=False)
print(val.round(4).to_string(index=False))
pd.DataFrame({"y": yva.values, **preds}).to_csv(TABLES.parent / "predictions" / "q3_val_pred.csv", index=False) if (TABLES.parent / "predictions").exists() else None

# %% [markdown]
# ## Q3c - Under/overfitting: complexity and learning curves

# %%
# 1) polynomial degree with OLS, 2) decision-tree depth. Training vs validation RMSE.
def rmse(y, p): return float(np.sqrt(mean_squared_error(y, p)))
deg_rows = []
for d in (1, 2, 3, 4):
    m = Pipeline(prep_steps(True) + [("poly", PolynomialFeatures(d, include_bias=False)), ("scale2", StandardScaler()),
                                      ("model", LinearRegression())]).fit(Xtr, ytr)
    deg_rows.append({"degree": d, "n_features": m.named_steps["poly"].n_output_features_,
                     "train_rmse": rmse(ytr, m.predict(Xtr)), "val_rmse": rmse(yva, m.predict(Xva))})
deg = pd.DataFrame(deg_rows); deg.to_csv(TABLES / "q3_poly_degree.csv", index=False); print(deg.round(4))

depth_rows = []
for d in range(1, 21):
    m = pipe(DecisionTreeRegressor(max_depth=d, random_state=SEED), scale=False).fit(Xtr, ytr)
    depth_rows.append({"depth": d, "train_rmse": rmse(ytr, m.predict(Xtr)), "val_rmse": rmse(yva, m.predict(Xva))})
dep = pd.DataFrame(depth_rows); dep.to_csv(TABLES / "q3_tree_depth.csv", index=False)
print(dep.round(4).to_string(index=False))

# Empirical bias/variance on validation points: refit the tree on 60 bootstrap samples of the training split.
bv_rows, Xv = [], Xva.reset_index(drop=True)
for d in (1, 2, 3, 5, 8, 12, 20):
    P = []
    for b in range(60):
        ii = rng.integers(0, len(Xtr), len(Xtr))
        m = pipe(DecisionTreeRegressor(max_depth=d, random_state=SEED), scale=False).fit(Xtr.iloc[ii], ytr.iloc[ii])
        P.append(m.predict(Xv))
    P = np.array(P)
    bv_rows.append({"depth": d, "bias2_plus_noise": float(((P.mean(0) - yva.values) ** 2).mean()), "variance": float(P.var(0).mean()),
                    "expected_mse": float(((P - yva.values) ** 2).mean())})
bv = pd.DataFrame(bv_rows); bv.to_csv(TABLES / "q3_bias_variance.csv", index=False); print(bv.round(4))

# 3) learning curves (5-fold CV inside the training split)
sizes_frac = np.linspace(0.1, 1.0, 7)
lc = {}
for name in ("ols", "rf"):
    ts, tr_s, va_s = learning_curve(build_reg(name), Xtr, ytr, train_sizes=sizes_frac, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1, random_state=SEED, shuffle=True)
    lc[name] = (ts, -tr_s.mean(1), -va_s.mean(1))
pd.DataFrame({"n_train": lc["ols"][0], "ols_train": lc["ols"][1], "ols_cv": lc["ols"][2], "rf_train": lc["rf"][1], "rf_cv": lc["rf"][2]}).to_csv(TABLES / "q3_learning_curve.csv", index=False)

fig, ax = plt.subplots(1, 4, figsize=(13, 3))
ax[0].plot(deg.degree, deg.train_rmse, "o-", label="train"); ax[0].plot(deg.degree, deg.val_rmse, "o-", label="validation")
ax[0].set_yscale("log"); ax[0].set_xlabel("polynomial degree (OLS)"); ax[0].set_ylabel("RMSE (100k USD)"); ax[0].legend(fontsize=7)
ax[1].plot(dep.depth, dep.train_rmse, label="train"); ax[1].plot(dep.depth, dep.val_rmse, label="validation")
ax[1].set_xlabel("tree max depth"); ax[1].legend(fontsize=7)
ax[2].plot(bv.depth, bv.bias2_plus_noise, "o-", label="bias$^2$ + noise"); ax[2].plot(bv.depth, bv.variance, "o-", label="variance")
ax[2].set_xlabel("tree max depth"); ax[2].set_ylabel("validation MSE part"); ax[2].legend(fontsize=7)
for name, col in (("ols", "#4c78a8"), ("rf", "#e45756")):
    ts, a, b = lc[name]; ax[3].plot(ts, a, "--", color=col); ax[3].plot(ts, b, "-", color=col, label=REG_DISPLAY[name])
ax[3].set_xlabel("training rows"); ax[3].set_title("learning curves (dashed: train)", fontsize=8); ax[3].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIGURES / "q3_complexity_curves.png"); plt.close(fig)

# %% [markdown]
# ## Q3d - Ridge vs Lasso: shrinkage, sparsity, correlated predictors

# %%
Xs = Pipeline(prep_steps(True)).fit(Xtr); Ztr = Xs.transform(Xtr)
alphas_r = np.logspace(-3, 4, 40); alphas_l = np.logspace(-5, 0.3, 40)
coef_r = np.array([Ridge(alpha=a).fit(Ztr, ytr).coef_ for a in alphas_r])
coef_l = np.array([Lasso(alpha=a, max_iter=50_000).fit(Ztr, ytr).coef_ for a in alphas_l])
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
for j, f in enumerate(FEATURES_R):
    ax[0].plot(alphas_r, coef_r[:, j], label=f); ax[1].plot(alphas_l, coef_l[:, j], label=f)
ax[0].set_xscale("log"); ax[0].set_title("Ridge coefficient path"); ax[0].set_xlabel("alpha")
ax[1].set_xscale("log"); ax[1].set_title("Lasso coefficient path"); ax[1].set_xlabel("alpha"); ax[1].legend(fontsize=6, ncol=2)
r_l = cvres["lasso"].sort_values("param_model__alpha"); r_r = cvres["ridge"].sort_values("param_model__alpha")
ax[2].errorbar(r_r.param_model__alpha.astype(float), r_r.cv_rmse, r_r.cv_rmse_std, fmt="o-", ms=3, label="Ridge", capsize=2)
ax[2].errorbar(r_l.param_model__alpha.astype(float), r_l.cv_rmse, r_l.cv_rmse_std, fmt="o-", ms=3, label="Lasso", capsize=2)
ax[2].set_xscale("log"); ax[2].set_xlabel("alpha"); ax[2].set_ylabel("CV RMSE"); ax[2].set_title("CV curve for alpha"); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIGURES / "q3_regularisation_paths.png"); plt.close(fig)

# coefficients (standardised features), at tuned alpha, and Lasso at the 1-SE alpha
a_r, a_l = best["ridge"]["alpha"], best["lasso"]["alpha"]
rl = cvres["lasso"]; k = rl.cv_rmse.idxmin(); thr = rl.loc[k, "cv_rmse"] + rl.loc[k, "cv_rmse_std"]
a_l_1se = float(rl.loc[rl.cv_rmse <= thr, "param_model__alpha"].astype(float).max())
m_ols = LinearRegression().fit(Ztr, ytr); m_r = Ridge(alpha=a_r).fit(Ztr, ytr)
m_l = Lasso(alpha=a_l, max_iter=50_000).fit(Ztr, ytr); m_l1 = Lasso(alpha=a_l_1se, max_iter=50_000).fit(Ztr, ytr)
Zva = Xs.transform(Xva)
coef_tab = pd.DataFrame({"feature": FEATURES_R, "VIF": [vif[c] for c in FEATURES_R], "OLS": m_ols.coef_, "Ridge": m_r.coef_,
                         "Lasso (CV best)": m_l.coef_, "Lasso (1-SE)": m_l1.coef_})
coef_tab.to_csv(TABLES / "q3_coefficients.csv", index=False)
extra = pd.DataFrame([{"model": "Lasso (CV best)", "alpha": a_l, "nonzero": int((m_l.coef_ != 0).sum()), "val_rmse": rmse(yva, m_l.predict(Zva))},
                      {"model": "Lasso (1-SE)", "alpha": a_l_1se, "nonzero": int((m_l1.coef_ != 0).sum()), "val_rmse": rmse(yva, m_l1.predict(Zva))},
                      {"model": "Ridge", "alpha": a_r, "nonzero": 8, "val_rmse": rmse(yva, m_r.predict(Zva))},
                      {"model": "OLS", "alpha": 0.0, "nonzero": 8, "val_rmse": rmse(yva, m_ols.predict(Zva))}])
extra.to_csv(TABLES / "q3_shrinkage_summary.csv", index=False)
print(coef_tab.round(3).to_string(index=False)); print(extra.round(4)); print("Lasso 1-SE alpha", a_l_1se)

# Stability of coefficients under resampling (200 bootstrap fits on the training split)
B = 200; store = {"OLS": [], "Ridge": [], "Lasso": []}
for b in range(B):
    ii = rng.integers(0, len(Xtr), len(Xtr))
    Zb = Ztr[ii]; yb = ytr.values[ii]
    store["OLS"].append(LinearRegression().fit(Zb, yb).coef_)
    store["Ridge"].append(Ridge(alpha=a_r).fit(Zb, yb).coef_)
    store["Lasso"].append(Lasso(alpha=a_l, max_iter=50_000).fit(Zb, yb).coef_)
stab = pd.DataFrame({"feature": FEATURES_R, **{f"{k}_std": np.array(v).std(0) for k, v in store.items()}})
stab.to_csv(TABLES / "q3_coef_stability.csv", index=False); print(stab.round(4).to_string(index=False))

# %% [markdown]
# ## Q3e - Metrics, plots and large residuals

# %%
# Model for residual analysis is chosen by CV RMSE (training split only), not by validation
from sklearn.model_selection import cross_val_score
cv_best = {n: float(cvres[n].cv_rmse.min()) for n in grids}
cv_best["ols"] = float(-cross_val_score(build_reg("ols"), Xtr, ytr, cv=cv, scoring="neg_root_mean_squared_error").mean())
cand = min(cv_best, key=cv_best.get)
print("CV RMSE by model:", {k: round(v, 4) for k, v in cv_best.items()}, "-> residual analysis on", cand)
pd.DataFrame([{"model": REG_DISPLAY[k], "cv_rmse": v} for k, v in cv_best.items()]).to_csv(TABLES / "q3_cv_rmse.csv", index=False)

fig, ax = plt.subplots(2, 2, figsize=(8, 6.4))
for r, name in enumerate(("ols", cand)):
    p = preds[name]; res = yva.values - p
    ax[r, 0].scatter(p, yva, s=3, alpha=0.3); lim = [0, 5.5]; ax[r, 0].plot(lim, lim, "r-", lw=0.8)
    ax[r, 0].set_xlabel("predicted"); ax[r, 0].set_ylabel("actual"); ax[r, 0].set_title(f"{REG_DISPLAY[name]}: predicted vs actual")
    ax[r, 1].scatter(p, res, s=3, alpha=0.3); ax[r, 1].axhline(0, color="r", lw=0.8)
    ax[r, 1].set_xlabel("predicted"); ax[r, 1].set_ylabel("residual (actual - predicted)"); ax[r, 1].set_title(f"{REG_DISPLAY[name]}: residuals vs predicted")
fig.tight_layout(); fig.savefig(FIGURES / "q3_pred_vs_actual_residuals.png"); plt.close(fig)

Vv = Xva.reset_index(drop=True).copy(); Vv["actual"] = yva.values; Vv["pred"] = preds[cand]; Vv["residual"] = Vv.actual - Vv.pred
top5 = Vv.reindex(Vv.residual.abs().sort_values(ascending=False).index).head(10)
top5.to_csv(TABLES / "q3_top_residuals.csv", index=False)
print(top5.round(2).to_string(index=False))
big = Vv[Vv.residual.abs() > 2 * Vv.residual.std()]
res_sum = {"model": cand, "n_val": len(Vv), "resid_std": float(Vv.residual.std()), "n_large_(>2sd)": len(big),
           "share_large_capped_actual5": float((big.actual >= 5).mean()), "share_all_capped": float((Vv.actual >= 5).mean()),
           "share_large_underpredicted": float((big.residual > 0).mean()),
           "resid_mean_when_actual_capped": float(Vv.loc[Vv.actual >= 5, "residual"].mean()),
           "resid_std_low_pred(<1.5)": float(Vv.loc[Vv.pred < 1.5, "residual"].std()), "resid_std_high_pred(>3)": float(Vv.loc[Vv.pred > 3, "residual"].std()),
           "median_abs_resid_by_pred_bin": Vv.groupby(pd.cut(Vv.pred, [0, 1, 2, 3, 6]), observed=True).residual.apply(lambda s: float(s.abs().median())).round(3).to_dict().__repr__()}
print(res_sum)
(TABLES / "q3_residual_summary.json").write_text(json.dumps(res_sum, indent=2, default=str))
# Spearman correlation between |residual| and predicted value (heteroscedasticity check)
print("spearman |res| vs pred:", stats.spearmanr(Vv.residual.abs(), Vv.pred))
