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
