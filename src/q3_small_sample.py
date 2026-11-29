# %% [markdown]
# # Q3d (supplement) - Does regularisation help when training data is scarce?
# With 12,384 training rows and 8 features, OLS, Ridge and Lasso are almost identical. This supplement repeats the
# comparison on small random subsets of the training split (clipping and scaling learnt on the full training split,
# regularisation strength tuned by 5-fold CV inside each subset) and scores on the untouched validation split.

# %%
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from common import SEED, TABLES
from regression import FEATURES_R, load_reg_split, prep_steps

warnings.filterwarnings("ignore")
Xtr, ytr, Xva, yva, _Xte, _yte = load_reg_split()   # test split unused
prep = Pipeline(prep_steps(True)).fit(Xtr)
Ztr, Zva = prep.transform(Xtr), prep.transform(Xva)
rng = np.random.default_rng(SEED)
cv = KFold(5, shuffle=True, random_state=SEED)
REPEATS = 30
corr_idx = [FEATURES_R.index(c) for c in ("AveRooms", "AveBedrms", "Latitude", "Longitude")]

# %%
rows = []
for n in (30, 100, 300, 1000):
    res = {"OLS": [], "Ridge": [], "Lasso": []}; coefs = {k: [] for k in res}; alphas = {"Ridge": [], "Lasso": []}; nz = []
    for r in range(REPEATS):
        ii = rng.choice(len(Ztr), n, replace=False)
        models = {"OLS": LinearRegression(), "Ridge": RidgeCV(alphas=np.logspace(-3, 3, 13), cv=cv),
                  "Lasso": LassoCV(alphas=np.logspace(-4, 0.5, 25), cv=cv, max_iter=50_000)}
        for k, m in models.items():
            m.fit(Ztr[ii], ytr.values[ii])
            res[k].append(float(np.sqrt(mean_squared_error(yva, m.predict(Zva))))); coefs[k].append(m.coef_)
        alphas["Ridge"].append(models["Ridge"].alpha_); alphas["Lasso"].append(models["Lasso"].alpha_)
        nz.append(int((models["Lasso"].coef_ != 0).sum()))
    for k in res:
        c = np.array(coefs[k])
        rows.append({"n_train": n, "model": k, "val_rmse_mean": np.mean(res[k]), "val_rmse_std": np.std(res[k]),
                     "coef_std_correlated": float(c[:, corr_idx].std(0).mean()),
                     "median_alpha": float(np.median(alphas[k])) if k in alphas else np.nan,
                     "mean_nonzero": float(np.mean(nz)) if k == "Lasso" else (8.0)})
small = pd.DataFrame(rows)
small.to_csv(TABLES / "q3_small_sample.csv", index=False)
print(small.round(4).to_string(index=False))
