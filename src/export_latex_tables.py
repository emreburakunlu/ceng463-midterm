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
