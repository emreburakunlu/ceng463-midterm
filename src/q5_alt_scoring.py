# %% [markdown]
# # Q5d (supplement) - Alternative scorings, added after the first selection run
# The pre-specified rule (frozen in `outputs/frozen/selection.json`) is not changed here. In the first run the count-based
# "simplicity" proxy gave 1.0 to six of seven models, so I add judgement-based ratings and a few other scorings to show
# how the winner depends on the scoring choices. The raw criteria are read from `q5_criteria_raw.csv`; nothing is re-measured.

# %%
import json

import numpy as np
import pandas as pd

from common import SEED, TABLES

NAMES = {"logreg": "Logistic regression", "nb": "Naive Bayes", "knn": "k-NN", "tree": "Decision tree",
         "rf": "Random forest", "ada": "AdaBoost", "gb": "Gradient boosting"}
raw = pd.read_csv(TABLES / "q5_criteria_raw.csv", index_col=0)
score = pd.read_csv(TABLES / "q5_criteria_scores.csv", index_col=0)
CRIT = ["performance", "robustness", "interpretability", "cost", "simplicity"]
w0 = np.array([0.40, 0.20, 0.20, 0.10, 0.10])
mm = lambda s: (s - s.min()) / (s.max() - s.min())

# judgement of implementation effort from what Q2-Q4 showed (1 = fiddly, 5 = trivial)
effort = pd.Series({"logreg": 5, "nb": 4, "knn": 3, "tree": 4, "rf": 4, "ada": 2, "gb": 2})
why = {"logreg": "standard; CV score flat in C", "nb": "needs discretisation, insensitive to smoothing", "knn": "needs scaling, k matters, stores all data",
       "tree": "few steps, pruning needed", "rf": "robust defaults, few sensitive settings",
       "ada": "learning rate x rounds interplay, best setting at grid edge, threshold-sensitive probabilities",
       "gb": "learning rate x rounds x depth interplay, overfits without early stopping"}
alt = score.copy(); alt["simplicity"] = mm(effort.reindex(alt.index))

scenarios = {
    "A. pre-specified (frozen) scoring": score,
    "B. simplicity from effort ratings": alt,
    "C. equal weights (0.2 each)": score,
    "D. performance only": score,
    "E. performance + robustness only (0.6 / 0.4)": score,
}
W = {"A. pre-specified (frozen) scoring": w0, "B. simplicity from effort ratings": w0, "C. equal weights (0.2 each)": np.full(5, 0.2),
     "D. performance only": np.array([1, 0, 0, 0, 0.0]), "E. performance + robustness only (0.6 / 0.4)": np.array([0.6, 0.4, 0, 0, 0])}
rows = []
for name, sc in scenarios.items():
    t = pd.Series(sc[CRIT].values @ W[name], index=sc.index).sort_values(ascending=False)
    rows.append({"scenario": name, "first": f"{NAMES[t.index[0]]} ({t.iloc[0]:.3f})", "second": f"{NAMES[t.index[1]]} ({t.iloc[1]:.3f})",
                 "third": f"{NAMES[t.index[2]]} ({t.iloc[2]:.3f})", "margin_first_second": float(t.iloc[0] - t.iloc[1])})
out = pd.DataFrame(rows); out.to_csv(TABLES / "q5_alt_scorings.csv", index=False); print(out.to_string(index=False))
pd.DataFrame({"effort_rating": effort, "reason": pd.Series(why)}).rename(index=NAMES).to_csv(TABLES / "q5_effort_ratings.csv")

# Monte Carlo under scoring B (random weights near the base weights)
rng = np.random.default_rng(SEED)
Wn = w0 * rng.uniform(0.5, 1.5, (20_000, 5)); Wn /= Wn.sum(1, keepdims=True)
sh = pd.Series(np.bincount((alt[CRIT].values @ Wn.T).argmax(0), minlength=len(alt)) / len(Wn), index=alt.index)
sh.rename(index=NAMES).to_csv(TABLES / "q5_alt_mc_near_base.csv"); print(sh.rename(index=NAMES).round(3))
