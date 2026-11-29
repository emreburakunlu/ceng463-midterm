# %% [markdown]
# # Q1 - Data preparation, leakage and experimental design
# Dataset: IBM Telco Customer Churn (binary target `Churn`). Seed and split are defined in `common.py`.

# %%
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, roc_auc_score

from common import (CATEGORICAL, FIGURES, ID_COL, NUMERIC, SEED, SPLIT_PATH, TABLES, TARGET,
                    environment_summary, get_xy, load_clean, load_raw, make_preprocessor,
                    split_indices)

warnings.filterwarnings("ignore", category=FutureWarning)
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(SEED)

# %% [markdown]
# ## Q1a - Dataset description and audit

# %%
raw = load_raw()
df = load_clean()
feature_cols = [c for c in raw.columns if c not in (ID_COL, TARGET)]

blank_total = int((raw["TotalCharges"].str.strip() == "").sum())
dup_all = int(raw.duplicated(subset=feature_cols).sum())
dup_id = int(raw.duplicated(subset=ID_COL).sum())
dup_pairs = raw[raw.duplicated(subset=feature_cols, keep=False)].sort_values(feature_cols)
conflict = int((dup_pairs.groupby(feature_cols)[TARGET].nunique() > 1).sum())

tc = pd.to_numeric(raw["TotalCharges"].str.strip().replace("", np.nan))
expected = raw["tenure"] * raw["MonthlyCharges"]
mask = raw["tenure"] > 0
rel_gap = ((tc - expected).abs() / expected)[mask]

internet_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
no_int = raw["InternetService"] == "No"
redundant_internet = bool(all(((raw[c] == "No internet service") == no_int).all() for c in internet_cols))
redundant_phone = bool(((raw["MultipleLines"] == "No phone service") == (raw["PhoneService"] == "No")).all())

def iqr_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return int(((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).sum())

summary = {
    "rows_raw": len(raw), "columns_raw": raw.shape[1], "rows_after_dedup": len(df),
    "blank_TotalCharges": blank_total, "blank_TotalCharges_tenure0": int(((raw["TotalCharges"].str.strip() == "") & (raw["tenure"] == 0)).sum()),
    "tenure0_rows": int((raw["tenure"] == 0).sum()),
    "duplicate_customerID": dup_id, "duplicate_feature_rows": dup_all,
    "duplicate_groups_with_conflicting_label": conflict,
    "class_counts_raw": raw[TARGET].value_counts().to_dict(),
    "churn_rate_raw": float((raw[TARGET] == "Yes").mean()),
    "class_counts_clean": df[TARGET].value_counts().to_dict(),
    "churn_rate_clean": float((df[TARGET] == "Yes").mean()),
    "TotalCharges_vs_tenure_x_Monthly_median_rel_gap": float(rel_gap.median()),
    "TotalCharges_vs_tenure_x_Monthly_share_gap_gt_20pct": float((rel_gap > 0.2).mean()),
    "corr_tenure_TotalCharges": float(df[["tenure", "TotalCharges"]].corr().iloc[0, 1]),
    "corr_Monthly_TotalCharges": float(df[["MonthlyCharges", "TotalCharges"]].corr().iloc[0, 1]),
    "iqr_outliers": {c: iqr_outliers(df[c].dropna()) for c in NUMERIC},
    "no_internet_service_redundant": redundant_internet, "no_phone_service_redundant": redundant_phone,
}
print(json.dumps(summary, indent=2, default=str))
(TABLES / "q1_audit_summary.json").write_text(json.dumps(summary, indent=2, default=str))

# %%
# Single-feature signal check: which predictors are suspiciously strong or empty?
X_all, y_all = get_xy(df)
signal = []
for c in NUMERIC:
    v = X_all[c].fillna(X_all[c].median())
    signal.append((c, "numeric", roc_auc_score(y_all, v)))
for c in CATEGORICAL + ["SeniorCitizen"]:
    ct = pd.crosstab(X_all[c], y_all)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    signal.append((c, "categorical", cramers_v))
sig = pd.DataFrame(signal, columns=["feature", "type", "strength"])
sig.to_csv(TABLES / "q1_feature_signal.csv", index=False)
print(sig.sort_values("strength", ascending=False).head(8))

# %%
# Audit table (one row per column)
notes = {
    ID_COL: "Unique identifier, no predictive meaning; drop (memorisation / leakage risk).",
    "gender": "Almost no association with the target (Cramer's V ~ 0).",
    "SeniorCitizen": "Coded 0/1 while other binary columns use Yes/No; treated as binary.",
    "Partner": "Binary.", "Dependents": "Binary.", "PhoneService": "Binary; redundant with MultipleLines level.",
    "tenure": "0 for 11 new customers; strongly tied to TotalCharges.",
    "MultipleLines": "'No phone service' repeats PhoneService=No.",
    "InternetService": "Three levels; fibre has the highest churn.",
    "OnlineSecurity": "'No internet service' repeats InternetService=No.",
    "OnlineBackup": "As OnlineSecurity.", "DeviceProtection": "As OnlineSecurity.", "TechSupport": "As OnlineSecurity.",
    "StreamingTV": "As OnlineSecurity.", "StreamingMovies": "As OnlineSecurity.",
    "Contract": "Strong predictor (month-to-month churns most).",
    "PaperlessBilling": "Binary.", "PaymentMethod": "Four levels.",
    "MonthlyCharges": "Range 18-119, no IQR outliers; correlated with TotalCharges.",
    "TotalCharges": "Stored as text; 11 blank values (all tenure 0); ~ tenure x MonthlyCharges, so highly collinear.",
    TARGET: "Target; 'Yes' = churned (positive class).",
}
rows = []
for c in raw.columns:
    s = raw[c]
    if c == "TotalCharges":
        miss = blank_total
        rng_txt = f"{tc.min():.2f} to {tc.max():.2f}"
        dtype = "numeric (read as text)"
    elif c in NUMERIC or c == "SeniorCitizen":
        miss = int(s.isna().sum())
        rng_txt = f"{s.min():g} to {s.max():g}"
        dtype = "numeric" if c in NUMERIC else "binary (0/1)"
    else:
        miss = int(s.isna().sum())
        rng_txt = "; ".join(f"{k} {v}" for k, v in s.value_counts().head(4).items()) if s.nunique() <= 4 else f"{s.nunique()} unique"
        dtype = "identifier" if c == ID_COL else ("target" if c == TARGET else "categorical")
    rows.append({"column": c, "type": dtype, "unique": int(s.nunique()), "missing": miss, "values / range": rng_txt, "audit note": notes[c]})
audit = pd.DataFrame(rows)
audit.to_csv(TABLES / "q1_audit_table.csv", index=False)
print(audit[["column", "type", "unique", "missing"]].to_string(index=False))

# %%
# Audit figure: class balance, numeric distributions, TotalCharges vs tenure x MonthlyCharges
fig, ax = plt.subplots(1, 4, figsize=(11, 2.8))
vc = df[TARGET].value_counts()
ax[0].bar(vc.index, vc.values, color=["#4c78a8", "#e45756"])
for i, v in enumerate(vc.values):
    ax[0].text(i, v, f"{v}\n({v / len(df):.1%})", ha="center", va="bottom", fontsize=8)
ax[0].set_title("Class distribution"); ax[0].set_ylim(0, vc.max() * 1.25)
for a, c in zip(ax[1:3], ["tenure", "MonthlyCharges"]):
    a.hist(df[c], bins=30, color="#4c78a8"); a.set_title(c)
m = df["tenure"] > 0
ax[3].scatter((df["tenure"] * df["MonthlyCharges"])[m], df["TotalCharges"][m], s=3, alpha=0.4, color="#4c78a8")
lim = [0, df["TotalCharges"].max()]
ax[3].plot(lim, lim, color="#e45756", lw=1)
ax[3].set_xlabel("tenure x MonthlyCharges"); ax[3].set_ylabel("TotalCharges"); ax[3].set_title("TotalCharges is derived")
fig.tight_layout(); fig.savefig(FIGURES / "q1_audit_overview.png"); plt.close(fig)

# %% [markdown]
# ## Q1b - Split: stratified vs ordinary random sampling

# %%
y = (df[TARGET] == "Yes").astype(int)
overall = y.mean()
split = split_indices(y, stratify=True)
sizes = {k: len(v) for k, v in split.items()}
split_table = pd.DataFrame({
    "split": list(split), "n": [len(v) for v in split.values()],
    "n_churn": [int(y.iloc[v].sum()) for v in split.values()],
    "churn_rate": [y.iloc[v].mean() for v in split.values()],
})
split_table["deviation_pp"] = (split_table["churn_rate"] - overall) * 100
split_table.to_csv(TABLES / "q1_split_sizes.csv", index=False)
print(split_table)
SPLIT_PATH.write_text(json.dumps({k: v.tolist() for k, v in split.items()} | {"seed": SEED, "n_total": len(df)}))

# Duplicates of training rows inside val/test (feature-wise), as a quick leakage check on the final split
feat = df.drop(columns=[TARGET, ID_COL])
key = feat.apply(lambda r: "|".join(map(str, r)), axis=1)
train_keys = set(key.iloc[split["train"]])
cross_dup = {k: int(key.iloc[v].isin(train_keys).sum()) for k, v in split.items() if k != "train"}
print("rows in val/test whose features also appear in train:", cross_dup)

# %%
# Repeated-split experiment: how far do class proportions drift from the full-data rate?
def deviations(y_s, stratify, reps, seed0):
    out = {"train": [], "val": [], "test": []}
    for r in range(reps):
        s = split_indices(y_s, seed=seed0 + r, stratify=stratify)
        for k, v in s.items():
            out[k].append(abs(y_s.iloc[v].mean() - y_s.mean()) * 100)
    return {k: np.array(v) for k, v in out.items()}

REPS = 1000
dev_full = {m: deviations(y, m == "stratified", REPS, 10_000) for m in ("random", "stratified")}

# Stress scenario A: small sample (n=200) of the same data.
small = y.sample(n=200, random_state=SEED).reset_index(drop=True)
dev_small = {m: deviations(small, m == "stratified", REPS, 20_000) for m in ("random", "stratified")}

# Stress scenario B: rare positive class (10 positives among 500 rows, 2%), built by subsampling.
pos = y[y == 1].sample(n=10, random_state=SEED); neg = y[y == 0].sample(n=490, random_state=SEED)
rare = pd.concat([pos, neg]).sample(frac=1, random_state=SEED).reset_index(drop=True)
rare_counts = {}
for m in ("random", "stratified"):
    zero_val = zero_test = 0
    for r in range(REPS):
        try:
            s = split_indices(rare, seed=30_000 + r, stratify=(m == "stratified"))
        except ValueError:
            continue
        zero_val += int(rare.iloc[s["val"]].sum() == 0)
        zero_test += int(rare.iloc[s["test"]].sum() == 0)
    rare_counts[m] = {"val_without_positives": zero_val / REPS, "test_without_positives": zero_test / REPS}
print(rare_counts)

rows = []
for scen, d in (("full data (n=%d)" % len(y), dev_full), ("subsample n=200", dev_small)):
    for m in ("random", "stratified"):
        for part in ("train", "val", "test"):
            a = d[m][part]
            rows.append({"scenario": scen, "method": m, "split": part, "mean_abs_dev_pp": a.mean(),
                         "p95_abs_dev_pp": np.percentile(a, 95), "max_abs_dev_pp": a.max()})
dev_table = pd.DataFrame(rows)
dev_table.to_csv(TABLES / "q1_split_deviation.csv", index=False)
pd.DataFrame(rare_counts).T.to_csv(TABLES / "q1_rare_class_split.csv")
print(dev_table.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3), sharey=False)
for a, (title, d) in zip(ax, (("Full data", dev_full), ("n = 200 subsample", dev_small))):
    data = [d["random"]["test"], d["stratified"]["test"], d["random"]["val"], d["stratified"]["val"]]
    bp = a.boxplot(data, tick_labels=["random\ntest", "stratified\ntest", "random\nval", "stratified\nval"], patch_artist=True)
    for patch, col in zip(bp["boxes"], ["#e45756", "#4c78a8", "#e45756", "#4c78a8"]):
        patch.set_facecolor(col); patch.set_alpha(0.6)
    a.set_title(title); a.set_ylabel("|churn rate - overall| (pp)")
fig.tight_layout(); fig.savefig(FIGURES / "q1_split_deviation.png"); plt.close(fig)

# %% [markdown]
# ## Q1c - Leakage-safe pipeline
# `make_preprocessor` in `common.py` is a `ColumnTransformer` that is always placed inside a `Pipeline`,
# so every fit (imputer medians, scaler mean/std, one-hot categories) sees training rows only.

# %%
X, _ = get_xy(df)
Xtr, ytr = X.iloc[split["train"]].reset_index(drop=True), y.iloc[split["train"]].reset_index(drop=True)
Xva, yva = X.iloc[split["val"]].reset_index(drop=True), y.iloc[split["val"]].reset_index(drop=True)
pre = make_preprocessor("linear").fit(Xtr)
print("features after preprocessing:", len(pre.get_feature_names_out()))
unseen = Xva.copy(); unseen.loc[unseen.index[:5], "PaymentMethod"] = "Crypto (unseen level)"
print("unknown category handled:", pre.transform(unseen).shape)

# %% [markdown]
# ## Q1d - Controlled leakage demonstration
# INVALID procedures below are labelled and used only to show the problem. They never feed a reported model.

# %%
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
scoring = {"macro_f1": "f1_macro", "roc_auc": "roc_auc"}
lr = lambda: LogisticRegression(max_iter=2000, random_state=SEED)

def cv_scores(model, X_, y_):
    r = cross_validate(model, X_, y_, cv=cv, scoring=scoring, n_jobs=1)
    return {m: (r[f"test_{m}"].mean(), r[f"test_{m}"].std()) for m in scoring}

results = []
def record(name, status, sc, val=None):
    results.append({"experiment": name, "pipeline": status,
                    "cv_macro_f1": sc["macro_f1"][0], "cv_macro_f1_std": sc["macro_f1"][1],
                    "cv_roc_auc": sc["roc_auc"][0], "cv_roc_auc_std": sc["roc_auc"][1],
                    "val_macro_f1": None if val is None else val[0], "val_roc_auc": None if val is None else val[1]})

def val_scores(model, Xt, yt, Xv, yv):
    model.fit(Xt, yt)
    p = model.predict_proba(Xv)[:, 1]
    return f1_score(yv, (p >= 0.5).astype(int), average="macro"), roc_auc_score(yv, p)

# Demo A: imputation + scaling fitted on all rows (INVALID) vs inside each fold (valid)
valid_a = Pipeline([("pre", make_preprocessor("linear")), ("clf", lr())])
record("A. imputation + scaling", "valid (fit inside fold)", cv_scores(valid_a, Xtr, ytr), val_scores(valid_a, Xtr, ytr, Xva, yva))
Z_all = make_preprocessor("linear").fit_transform(Xtr)             # INVALID: statistics from every training row, incl. held-out folds
record("A. imputation + scaling", "INVALID (fit on all rows)", cv_scores(lr(), Z_all, ytr))

# Demo B1: supervised feature selection on all rows, real features + 1000 synthetic noise columns
Z = make_preprocessor("linear").fit_transform(Xtr)
noise = rng.standard_normal((len(Z), 1000))
Zn = np.hstack([Z, noise])
valid_b = Pipeline([("sel", SelectKBest(f_classif, k=20)), ("clf", lr())])
record("B1. top-20 selection, real + 1000 noise columns", "valid (selection inside fold)", cv_scores(valid_b, Zn, ytr))
sel_all = SelectKBest(f_classif, k=20).fit(Zn, ytr)               # INVALID: labels of held-out folds used for selection
record("B1. top-20 selection, real + 1000 noise columns", "INVALID (selection on all rows)", cv_scores(lr(), sel_all.transform(Zn), ytr))

# Demo B2: pure-noise stress test, n=300, true AUC is 0.5 by construction
idx300 = rng.choice(len(ytr), 300, replace=False)
Xn, yn = rng.standard_normal((300, 1000)), ytr.iloc[idx300].values
record("B2. pure noise, n=300, 1000 columns (true AUC = 0.5)", "valid (selection inside fold)", cv_scores(valid_b, Xn, yn))
sel_n = SelectKBest(f_classif, k=20).fit(Xn, yn)
record("B2. pure noise, n=300, 1000 columns (true AUC = 0.5)", "INVALID (selection on all rows)", cv_scores(lr(), sel_n.transform(Xn), yn))

# Demo C: target-derived feature - customerID target-encoded with its own label (INVALID) vs nothing useful (valid: ID dropped)
ids = df[ID_COL].iloc[split["train"]].reset_index(drop=True)
te_leak = ytr.groupby(ids).transform("mean").values.reshape(-1, 1)   # each unique ID maps to its own label
record("C. target-encoded customerID", "valid (ID dropped, 1 constant column)", cv_scores(lr(), np.zeros((len(ytr), 1)), ytr))
record("C. target-encoded customerID", "INVALID (encoded with own label)", cv_scores(lr(), np.hstack([Z, te_leak]), ytr))

leak = pd.DataFrame(results)
leak.to_csv(TABLES / "q1_leakage_demo.csv", index=False)
print(leak.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 3.2))
labels = [f"{r.experiment.split('.')[0]}" + ("\nINVALID" if r.pipeline.startswith("INVALID") else "\nvalid") for r in leak.itertuples()]
colors = ["#e45756" if p.startswith("INVALID") else "#4c78a8" for p in leak["pipeline"]]
ax.bar(range(len(leak)), leak["cv_roc_auc"], yerr=leak["cv_roc_auc_std"], color=colors, capsize=2)
ax.set_xticks(range(len(leak))); ax.set_xticklabels(labels, fontsize=7)
ax.axhline(0.5, color="grey", lw=0.8, ls="--"); ax.set_ylabel("CV ROC-AUC (train rows)"); ax.set_ylim(0.4, 1.05)
fig.tight_layout(); fig.savefig(FIGURES / "q1_leakage_demo.png"); plt.close(fig)

# %% [markdown]
# ## Q1e - Protocol diagram and environment

# %%
fig, ax = plt.subplots(figsize=(10, 4.4)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 44)
def box(x, y_, w, h, text, fc="#dce6f2"):
    ax.add_patch(FancyBboxPatch((x, y_), w, h, boxstyle="round,pad=0.3,rounding_size=1", fc=fc, ec="#34495e", lw=1))
    ax.text(x + w / 2, y_ + h / 2, text, ha="center", va="center", fontsize=7.5)
def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#34495e"))
box(1, 18, 15, 10, f"Telco churn\n{len(raw)} rows\nremove {len(raw) - len(df)} duplicate\nfeature rows\n-> {len(df)}")
box(21, 18, 15, 10, f"Stratified split\nseed {SEED}\n60 / 20 / 20", "#fdebd0")
box(44, 32, 26, 9, f"TRAIN n={sizes['train']}\nfit imputer, scaler, encoder\nCV tuning (5-fold)", "#d5f5e3")
box(44, 17, 26, 9, f"VALIDATION n={sizes['val']}\nmodel choice, robustness,\nerror analysis", "#d6eaf8")
box(44, 2, 26, 9, f"TEST n={sizes['test']}\nlocked until the end\none evaluation", "#f5b7b1")
box(76, 17, 22, 10, "Frozen candidates\n+ selection rules\n(no test metrics used)", "#e8daef")
box(76, 2, 22, 9, "Final report:\ntest metrics once", "#f5b7b1")
arrow(16, 23, 21, 23); arrow(36, 25, 44, 35); arrow(36, 23, 44, 22); arrow(36, 21, 44, 6)
arrow(70, 36, 76, 24); arrow(70, 22, 76, 22); arrow(87, 17, 87, 11); arrow(70, 6.5, 76, 6.5)
ax.text(50, 43.2, "Transforms are fit on training rows only (inside each CV fold); test labels never touch tuning", ha="center", fontsize=8, style="italic")
fig.savefig(FIGURES / "q1_protocol_diagram.png", bbox_inches="tight"); plt.close(fig)

(TABLES / "environment.json").write_text(json.dumps(environment_summary(), indent=2))
print(environment_summary())
