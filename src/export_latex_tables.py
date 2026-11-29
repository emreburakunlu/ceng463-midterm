"""Turn the CSV tables in outputs/tables into LaTeX snippets that report/main.tex \\input{}s."""
import pandas as pd
from common import CATEGORICAL, TABLES

def esc(x):
    s = "" if pd.isna(x) else str(x)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("~", "\\textasciitilde{}"), ("->", "$\\to$")):
        s = s.replace(a, b)
    return s

def write(name, header, rows, colspec, longtable=False, caption=""):
    body = " \\\\\n".join(" & ".join(esc(c) for c in r) for r in rows)
    head = " & ".join(f"\\textbf{{{h}}}" for h in header)
    if longtable:
        txt = f"\\begin{{longtable}}{{{colspec}}}\n\\caption{{{caption}}}\\label{{tab:audit}}\\\\\n\\toprule\n{head} \\\\\n\\midrule\n\\endhead\n{body} \\\\\n\\bottomrule\n\\end{{longtable}}\n"
    else:
        txt = f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\n\\end{{tabular}}\n"
    (TABLES / f"{name}.tex").write_text(txt)

a = pd.read_csv(TABLES / "q1_audit_table.csv")
write("q1_audit_table", ["Column", "Type", "Unique", "Missing", "Audit note"],
      [[r["column"], r["type"], r["unique"], r["missing"], r["audit note"]] for _, r in a.iterrows()],
      "p{2.6cm}p{2.2cm}rrp{6.4cm}", longtable=True, caption="Dataset audit table (raw file, 7{,}043 rows).")

s = pd.read_csv(TABLES / "q1_split_sizes.csv")
write("q1_split_sizes", ["Split", "n", "Churners", "Churn rate", "Deviation (pp)"],
      [[r.split, r.n, r.n_churn, f"{r.churn_rate:.4f}", f"{r.deviation_pp:+.3f}"] for r in s.itertuples()], "lrrrr")

d = pd.read_csv(TABLES / "q1_split_deviation.csv")
write("q1_split_deviation", ["Scenario", "Method", "Split", "Mean abs. dev. (pp)", "95th pct (pp)", "Max (pp)"],
      [[r.scenario, r.method, r.split, f"{r.mean_abs_dev_pp:.3f}", f"{r.p95_abs_dev_pp:.3f}", f"{r.max_abs_dev_pp:.3f}"]
       for r in d.itertuples() if r.split != "train"], "llrrrr")

l = pd.read_csv(TABLES / "q1_leakage_demo.csv")
write("q1_leakage_demo", ["Experiment", "Pipeline", "CV Macro-F1", "CV ROC-AUC"],
      [[r.experiment, r.pipeline, f"{r.cv_macro_f1:.3f} $\\pm$ {r.cv_macro_f1_std:.3f}".replace("$\\pm$", "+/-"),
        f"{r.cv_roc_auc:.3f} +/- {r.cv_roc_auc_std:.3f}"]
       for r in l.itertuples()], "p{4.6cm}p{4.2cm}cc")
print("ok")

# ---------------- Q2 ----------------
import json
bp = json.loads((TABLES / "q2_best_params.json").read_text())
cvs = pd.read_csv(TABLES / "q2_cv_summary.csv")
def params_txt(key):
    p = bp[key]
    names = {"clf__C": "C", "clf__class_weight": "class weight", "pre__num__kbins__n_bins": "bins", "clf__alpha": "alpha",
             "clf__n_neighbors": "k", "clf__weights": "weights"}
    return ", ".join(f"{names[k]}={v}" for k, v in p.items())
keys = {"Logistic regression": "logreg", "Naive Bayes (Bernoulli)": "nb", "k-NN": "knn"}
rows = []
for r in cvs.itertuples():
    rows.append([r.model, "-" if r.model not in keys else params_txt(keys[r.model]),
                 f"{r.cv_macro_f1:.3f} +/- {r.cv_macro_f1_std:.3f}", f"{r.cv_roc_auc:.3f} +/- {r.cv_roc_auc_std:.3f}",
                 f"{r.cv_pr_auc:.3f} +/- {r.cv_pr_auc_std:.3f}"])
write("q2_tuning", ["Model", "Selected hyperparameters", "CV Macro-F1", "CV ROC-AUC", "CV PR-AUC"], rows, "p{3.2cm}p{4.2cm}ccc")

v = pd.read_csv(TABLES / "q2_val_metrics.csv")
write("q2_val", ["Model", "Accuracy", "Macro-F1", "ROC-AUC", "PR-AUC"],
      [[r.model, f"{r.accuracy:.3f}", f"{r.macro_f1:.3f}", f"{r.roc_auc:.3f}", f"{r.pr_auc:.3f}"] for r in v.itertuples()], "lcccc")
write("q2_perclass", ["Model", "P stay", "R stay", "F1 stay", "P churn", "R churn", "F1 churn"],
      [[r.model] + [f"{x:.3f}" for x in (r.p_stay, r.r_stay, r.f1_stay, r.p_churn, r.r_churn, r.f1_churn)] for r in v.itertuples()], "lcccccc")

iv = pd.read_csv(TABLES / "q2_imbalance_interventions.csv")
write("q2_interv", ["Model", "Condition", "Acc.", "Macro-F1", "Churn recall", "Churn prec.", "Missed churners", "False alarms"],
      [[r.model, r.condition, f"{r.accuracy:.3f}", f"{r.macro_f1:.3f}", f"{r.r_churn:.3f}", f"{r.p_churn:.3f}", r.churners_missed, r.false_alarms]
       for r in iv.itertuples()], "p{2.6cm}p{4.2cm}ccccrr")

m = pd.read_csv(TABLES / "q2_misclassified_top.csv")
write("q2_errors", ["\\#", "Error", "p(churn)", "Tenure", "Contract", "Internet", "Payment", "Monthly"],
      [[i + 1, r.error.split(" ")[0], f"{r.p_churn:.2f}", r.tenure, r.Contract, r.InternetService,
        r.PaymentMethod.replace(" (automatic)", " (auto)"), f"{r.MonthlyCharges:.0f}"] for i, r in enumerate(m.itertuples())],
      "rlcrllll")

sg = pd.read_csv(TABLES / "q2_error_segments.csv")
sg = sg[sg.feature.isin(["Contract", "tenure_group", "InternetService", "PaymentMethod"])]
write("q2_segments", ["Feature", "Level", "n", "Churn rate", "Missed (of churners)", "False alarm (of stayers)", "Share of errors"],
      [[r.feature.replace("tenure_group", "tenure (months)"), r.level, r.n, f"{r.churn_rate:.2f}", f"{r.fn_rate_among_churners:.2f}",
        f"{r.fp_rate_among_stayers:.2f}", f"{r.share_of_errors:.2f}"] for r in sg.itertuples()], "llrcccc")

th = pd.read_csv(TABLES / "q2_threshold_val.csv")
write("q2_threshold_val", ["Threshold", "Accuracy", "Macro-F1", "Churn recall", "Churn precision"],
      [[f"{r.threshold:.2f}", f"{r.accuracy:.3f}", f"{r.macro_f1:.3f}", f"{r.r_churn:.3f}", f"{r.p_churn:.3f}"] for r in th.itertuples()], "lcccc")
print("q2 ok")

# ---------------- Q3 ----------------
import numpy as np
from regression import FEATURES_R, load_reg
aud = json.loads((TABLES / "q3_audit.json").read_text())
reg = load_reg()
write("q3_features", ["Feature", "Mean", "Max", "99th pct", "IQR outliers", "Corr. with target", "VIF"],
      [[f, f"{reg[f].mean():.2f}", f"{reg[f].max():.1f}", f"{reg[f].quantile(.99):.1f}", aud["iqr_outliers"][f],
        f"{aud['corr_with_target'][f]:+.2f}", f"{aud['vif'][f]:.1f}"] for f in FEATURES_R], "lrrrrrr")

cvr = pd.read_csv(TABLES / "q3_cv_rmse.csv").set_index("model")["cv_rmse"].to_dict()
bpr = json.loads((TABLES / "q3_best_params.json").read_text())
vm = pd.read_csv(TABLES / "q3_val_metrics.csv")
ptxt = {"Ridge": f"alpha={bpr['ridge']['alpha']:g}", "Lasso": f"alpha={bpr['lasso']['alpha']:.2g}",
        "Decision tree": f"depth={bpr['tree']['max_depth']}, min leaf={bpr['tree']['min_samples_leaf']}",
        "Random forest": f"max features={bpr['rf']['max_features']}, min leaf={bpr['rf']['min_samples_leaf']}"}
write("q3_val", ["Model", "Selected setting", "CV RMSE", "Train RMSE", "Val MAE", "Val RMSE", "Val R$^2$"],
      [[r.model, ptxt.get(r.model, "-"), "-" if r.model == "Dummy (mean)" else f"{cvr[r.model]:.3f}", f"{r.train_rmse:.3f}",
        f"{r.val_mae:.3f}", f"{r.val_rmse:.3f}", f"{r.val_r2:.3f}"] for r in vm.itertuples()], "p{2.6cm}p{4cm}rrrrr")

bvt = pd.read_csv(TABLES / "q3_bias_variance.csv")
write("q3_bias_variance", ["Tree depth", "Bias$^2$ + noise", "Variance", "Expected MSE"],
      [[int(r.depth), f"{r.bias2_plus_noise:.3f}", f"{r.variance:.3f}", f"{r.expected_mse:.3f}"] for r in bvt.itertuples()], "rrrr")

ct = pd.read_csv(TABLES / "q3_coefficients.csv")
write("q3_coefficients", ["Feature", "VIF", "OLS", "Ridge", "Lasso (CV best)", "Lasso (1-SE)"],
      [[r.feature, f"{r.VIF:.1f}", f"{r.OLS:+.3f}", f"{r.Ridge:+.3f}", f"{r._5:+.3f}", f"{r._6:+.3f}"] for r in ct.rename(columns={"Lasso (CV best)": "_5", "Lasso (1-SE)": "_6"}).itertuples()], "lrrrrr")

ss = pd.read_csv(TABLES / "q3_small_sample.csv")
write("q3_small_sample", ["n train", "Model", "Val RMSE (mean +/- std)", "Coef. std (correlated four)", "Lasso non-zero"],
      [[int(r.n_train), r.model, f"{r.val_rmse_mean:.3f} +/- {r.val_rmse_std:.3f}", f"{r.coef_std_correlated:.3f}",
        f"{r.mean_nonzero:.1f}" if r.model == "Lasso" else "8"] for r in ss.itertuples()], "rlccc")

tr = pd.read_csv(TABLES / "q3_top_residuals.csv")
write("q3_residuals", ["\\#", "MedInc", "Age", "Rooms", "Occup.", "Lat.", "Long.", "Actual", "Pred.", "Resid."],
      [[i + 1, f"{r.MedInc:.2f}", f"{r.HouseAge:.0f}", f"{r.AveRooms:.1f}", f"{r.AveOccup:.1f}", f"{r.Latitude:.2f}", f"{r.Longitude:.2f}",
        f"{r.actual:.2f}", f"{r.pred:.2f}", f"{r.residual:+.2f}"] for i, r in enumerate(tr.itertuples())], "rrrrrrrrrr")
print("q3 ok")

# ---------------- Q4 ----------------
b4 = json.loads((TABLES / "q4_best_params.json").read_text())
cmp4 = pd.read_csv(TABLES / "q4_comparison.csv")
def p4(k):
    names = {"clf__criterion": "criterion", "clf__max_depth": "max depth", "clf__min_samples_leaf": "min leaf", "clf__ccp_alpha": "ccp alpha",
             "clf__max_features": "max features", "clf__n_estimators": "trees/rounds", "clf__learning_rate": "learning rate",
             "clf__estimator__max_depth": "base-tree depth"}
    return ", ".join(f"{names[a]}={v}" for a, v in b4[k].items())
grid_sizes = {"tree": 320, "rf": 24, "ada": 32, "gb": 48}
disp = {"tree": "Decision tree", "rf": "Random forest", "ada": "AdaBoost", "gb": "Gradient boosting"}
write("q4_tuning", ["Model", "Grid size", "Selected hyperparameters"],
      [[disp[k], grid_sizes[k], p4(k)] for k in disp], "lrp{9cm}")

crit4 = pd.read_csv(TABLES / "q4_tree_criterion.csv")
write("q4_criterion", ["Criterion", "Best settings", "CV Macro-F1", "Val Macro-F1", "Val ROC-AUC"],
      [[r.criterion, f"depth={int(r.max_depth)}, leaf={r.min_samples_leaf}, ccp={r.ccp_alpha:g}", f"{r.cv_macro_f1:.3f} +/- {r.cv_std:.3f}",
        f"{r.val_macro_f1:.3f}", f"{r.val_roc_auc:.3f}"] for r in crit4.itertuples()], "lp{4.5cm}ccc")

lv = pd.read_csv(TABLES / "q4_small_tree_leaves.csv")
def nice(rule):
    for c in CATEGORICAL:
        rule = rule.replace(c + "_", c + "=")
    return rule
write("q4_leaves", ["Decision path (conditions joined by AND)", "n train", "Churn (train)", "n val", "Churn (val)", "Predicts"],
      [[nice(r.rule), r.n_train, f"{r.train_churn_rate:.3f}", r.n_val, f"{r.val_churn_rate:.3f}", r.prediction] for r in lv.itertuples()], "p{7.2cm}rrrrl")

rfs = pd.read_csv(TABLES / "q4_rf_studies.csv")
mf = rfs[rfs.study == "max_features"]
write("q4_rf_maxfeat", ["Max features", "Train Macro-F1", "Val Macro-F1", "Val ROC-AUC", "Single-tree val AUC", "Mean tree correlation"],
      [[int(r.value), f"{r.train_macro_f1:.3f}", f"{r.val_macro_f1:.3f}", f"{r.val_auc:.3f}", f"{r.single_tree_val_auc:.3f}", f"{r.mean_tree_correlation:.3f}"] for r in mf.itertuples()], "rccccc")

write("q4_comparison", ["Model", "CV Macro-F1", "Val acc.", "Val Macro-F1", "Val ROC-AUC", "Val PR-AUC", "Churn P / R", "Train time (s)", "Inference (ms)"],
      [[r.model, f"{r.cv_macro_f1:.3f} +/- {r.cv_macro_f1_std:.3f}", f"{r.val_accuracy:.3f}", f"{r.val_macro_f1:.3f}", f"{r.val_roc_auc:.3f}", f"{r.val_pr_auc:.3f}",
        f"{r.p_churn:.2f} / {r.r_churn:.2f}", f"{r.train_time_s:.3f}", f"{r.inference_ms:.1f}"] for r in cmp4.itertuples()], "p{3.1cm}ccccccrr")

im = pd.read_csv(TABLES / "q4_importance.csv", index_col=0).sort_values("perm_rf", ascending=False).head(8)
write("q4_importance", ["Feature", "RF built-in", "RF permutation", "GB built-in", "GB permutation", "AdaBoost built-in", "AdaBoost permutation"],
      [[i, f"{r.builtin_rf:.3f}", f"{r.perm_rf:.3f}", f"{r.builtin_gb:.3f}", f"{r.perm_gb:.3f}", f"{r.builtin_ada:.3f}", f"{r.perm_ada:.3f}"] for i, r in im.iterrows()], "lcccccc")

c1 = pd.read_csv(TABLES / "q4_case1_noise.csv", index_col=0)
write("q4_case1", ["Added column", "Impurity importance", "Impurity rank (of 47)", "Permutation AUC drop", "Permutation rank (of 47)"],
      [[i, f"{r.impurity_importance:.4f}", int(r.impurity_rank), f"{r.permutation_auc_drop:+.4f}", int(r.permutation_rank)] for i, r in c1.iterrows()], "lcccc")
c2t = pd.read_csv(TABLES / "q4_case2_correlated.csv")
write("q4_case2", ["Permuted column(s)", "Validation AUC drop (mean +/- std, 30 repeats)"],
      [[r["permuted columns"], f"{r.auc_drop:.4f} +/- {r['std']:.4f}"] for _, r in c2t.iterrows()], "p{7cm}c")
print("q4 ok")

# ---------------- Q5 ----------------
N5 = {"logreg": "Logistic regression", "nb": "Naive Bayes", "knn": "k-NN", "tree": "Decision tree", "rf": "Random forest", "ada": "AdaBoost", "gb": "Gradient boosting"}
c5 = pd.read_csv(TABLES / "q5_cv_candidates.csv")
write("q5_cv", ["Model", "Macro-F1", "Accuracy", "ROC-AUC", "PR-AUC", "Folds better than LR (of 15)"],
      [[r.model, f"{r.macro_f1_mean:.3f} +/- {r.macro_f1_std:.3f}", f"{r.accuracy_mean:.3f} +/- {r.accuracy_std:.3f}", f"{r.roc_auc_mean:.3f} +/- {r.roc_auc_std:.3f}",
        f"{r.pr_auc_mean:.3f} +/- {r.pr_auc_std:.3f}", "-" if pd.isna(r.folds_better_than_logreg) else int(r.folds_better_than_logreg)] for r in c5.itertuples()], "lccccc")

rb = pd.read_csv(TABLES / "q5_robustness.csv")
def rob_table(metric, name):
    cols = [("noise", 0.0), ("noise", 0.5), ("noise", 1.0), ("noise", 2.0), ("missing", 0.1), ("missing", 0.2), ("missing", 0.4)]
    rows = []
    for k, nm in N5.items():
        d = rb[rb.model == k]
        rows.append([nm] + [f"{d[(d.scenario == s) & (d.severity == v)][metric].iloc[0]:.3f}" for s, v in cols])
    write(name, ["Model", "Clean", "Noise 0.5", "Noise 1", "Noise 2", "Missing 10\\%", "Missing 20\\%", "Missing 40\\%"], rows, "lccccccc")
rob_table("macro_f1", "q5_robust_f1"); rob_table("roc_auc", "q5_robust_auc")

bt = pd.read_csv(TABLES / "q5_paired_bootstrap.csv")
rows = []
for (a, b), g in bt.groupby(["model_A", "model_B"], sort=False):
    v, o = g[g.data.str.startswith("validation")].iloc[0], g[g.data.str.startswith("out-of-fold")].iloc[0]
    fmt = lambda r, k: f"{r['delta_' + k]:+.3f} [{r[k + '_lo']:+.3f}, {r[k + '_hi']:+.3f}]"
    rows.append([f"{a} vs {b}", fmt(v, "macro_f1"), fmt(o, "macro_f1"), fmt(v, "auc"), fmt(o, "auc")])
write("q5_bootstrap", ["Pair (A vs B), difference = B $-$ A", "$\\Delta$ Macro-F1, validation", "$\\Delta$ Macro-F1, out-of-fold", "$\\Delta$ ROC-AUC, validation", "$\\Delta$ ROC-AUC, out-of-fold"], rows, "p{3.9cm}cccc")

raw5 = pd.read_csv(TABLES / "q5_criteria_raw.csv", index_col=0); sc5 = pd.read_csv(TABLES / "q5_criteria_scores.csv", index_col=0)
write("q5_criteria_raw", ["Model", "CV Macro-F1", "CV PR-AUC", "Macro-F1 retention", "Interpretability (1--5)", "Train time (s)", "Inference (ms)", "Complexity points"],
      [[N5[k], f"{r.cv_macro_f1:.3f}", f"{r.cv_pr_auc:.3f}", f"{r.retention:.3f}", int(r.interpretability), f"{r.train_s:.3f}", f"{r.infer_ms:.1f}", int(r.complexity_points)] for k, r in raw5.iterrows()], "lccccccc")
order = sc5.sort_values("total", ascending=False)
write("q5_criteria_scores", ["Model", "Performance", "Robustness", "Interpretability", "Cost", "Simplicity", "Weighted total"],
      [[N5[k], f"{r.performance:.3f}", f"{r.robustness:.3f}", f"{r.interpretability:.3f}", f"{r.cost:.3f}", f"{r.simplicity:.3f}", f"{r.total:.3f}"] for k, r in order.iterrows()], "lcccccc")

al = pd.read_csv(TABLES / "q5_alt_scorings.csv")
write("q5_alt", ["Scoring", "First", "Second", "Third"], [[r.scenario, r.first, r.second, r.third] for r in al.itertuples()], "p{4.4cm}p{3.1cm}p{3.1cm}p{3.1cm}")
oat = pd.read_csv(TABLES / "q5_sensitivity_oat.csv")
write("q5_oat", ["Criterion", "Base weight", "Winners as the weight goes from 0 to 1 (switch points)"],
      [[r.criterion, f"{r.base_weight:.2f}", r.switch_points if isinstance(r.switch_points, str) else "no switch"] for r in oat.itertuples()], "llp{11cm}")
mc5 = pd.read_csv(TABLES / "q5_sensitivity_mc.csv"); mcb = pd.read_csv(TABLES / "q5_alt_mc_near_base.csv", index_col=0)
write("q5_mc", ["Model", "Wins, random weights", "Wins, weights within $\\pm$50\\% of base", "Wins, same, effort ratings for simplicity"],
      [[r.model, f"{r.win_share_random_weights:.1%}", f"{r.win_share_near_base_weights:.1%}", f"{mcb.loc[r.model].iloc[0]:.1%}"] for r in mc5.itertuples()], "lccc")

t5 = pd.read_csv(TABLES / "q5_test_classification.csv")
write("q5_test", ["Model", "Accuracy", "Macro-F1 [95\\% CI]", "Churn P", "Churn R", "Churn F1", "ROC-AUC [95\\% CI]", "PR-AUC"],
      [[r.model, f"{r.accuracy:.3f}", f"{r.macro_f1:.3f} [{r.macro_f1_lo:.3f}, {r.macro_f1_hi:.3f}]", f"{r.p_churn:.3f}", f"{r.r_churn:.3f}", f"{r.f1_churn:.3f}",
        f"{r.roc_auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}]", f"{r.pr_auc:.3f}"] for r in t5.itertuples()], "lccccccc")
td = pd.read_csv(TABLES / "q5_test_paired_bootstrap.csv"); td = td[td.reference == "AdaBoost"]
write("q5_test_diff", ["Model (vs AdaBoost)", "$\\Delta$ Macro-F1 [95\\% CI]", "$\\Delta$ ROC-AUC [95\\% CI]"],
      [[r.model, f"{r.delta_macro_f1:+.3f} [{r.f1_lo:+.3f}, {r.f1_hi:+.3f}]", f"{r.delta_auc:+.3f} [{r.auc_lo:+.3f}, {r.auc_hi:+.3f}]"] for r in td.itertuples()], "lcc")
q3t = pd.read_csv(TABLES / "q3_test_metrics.csv"); q3v = pd.read_csv(TABLES / "q3_val_metrics.csv").set_index("model")
write("q3_test", ["Model", "Test MAE", "Test RMSE", "Test R$^2$", "Val RMSE (train-only fit)"],
      [[r.model, f"{r.test_mae:.3f}", f"{r.test_rmse:.3f}", f"{r.test_r2:.3f}", f"{q3v.loc[r.model, 'val_rmse']:.3f}"] for r in q3t.itertuples()], "lcccc")
print("q5 ok")
