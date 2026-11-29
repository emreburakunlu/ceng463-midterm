"""Turn the CSV tables in outputs/tables into LaTeX snippets that report/main.tex \\input{}s."""
import pandas as pd
from common import TABLES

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
write("q2_errors", ["#", "Error", "p(churn)", "Tenure", "Contract", "Internet", "Payment", "Monthly"],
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
write("q3_residuals", ["#", "MedInc", "Age", "Rooms", "Occup.", "Lat.", "Long.", "Actual", "Pred.", "Resid."],
      [[i + 1, f"{r.MedInc:.2f}", f"{r.HouseAge:.0f}", f"{r.AveRooms:.1f}", f"{r.AveOccup:.1f}", f"{r.Latitude:.2f}", f"{r.Longitude:.2f}",
        f"{r.actual:.2f}", f"{r.pred:.2f}", f"{r.residual:+.2f}"] for i, r in enumerate(tr.itertuples())], "rrrrrrrrrr")
print("q3 ok")
