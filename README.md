# CENG463 Take-Home Midterm (Telco churn + California housing)

Student ID 310201035. Seed 463 everywhere (`src/common.py`).

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd src
python q1_data_prep.py          # Q1: audit, split (writes data/splits.json), leakage demo, figures, tables
python q2_classification.py       # Q2: tuning, validation metrics, imbalance study, error analysis
python q3_regression.py           # Q3: regression, curves, Ridge/Lasso, residuals (about 10 min)
python q3_small_sample.py         # Q3 supplement: regularisation on small subsets
python q4_trees_ensembles.py     # Q4: trees, forests, boosting, importance (about 4 min)
python q5_robustness_selection.py # Q5a-d: CV, robustness, paired bootstrap, multi-criteria selection; writes the frozen record
python q5_alt_scoring.py          # Q5d supplement: alternative scorings (reads the saved criteria)
python q5_final_test.py           # Q5e: one-shot test evaluation of the frozen candidates (run only after the freeze commit)
python export_latex_tables.py   # CSV tables -> LaTeX snippets used by report/main.tex
python make_notebooks.py        # builds the notebooks in notebooks/ from the scripts
```
Data: `data/Telco-Customer-Churn.csv` (IBM sample dataset, https://github.com/IBM/telco-customer-churn-on-icp4d) and `data/california_housing.csv` (scikit-learn `fetch_california_housing`).
The frozen split lives in `data/splits.json` and is reused by Q2, Q4 and Q5. The test split is not read before the final evaluation.

## Layout
- `src/common.py` data loading, fixed split, leakage-safe preprocessors
- `src/q1_data_prep.py` Question 1
- `src/classifiers.py` pipelines and grids; `src/q2_classification.py` Question 2
- `src/q4_trees_ensembles.py` Question 4
- `src/q5_robustness_selection.py`, `src/q5_alt_scoring.py`, `src/q5_final_test.py` Question 5; the frozen selection is `outputs/frozen/selection.json` (commit 6ab3e9a, before the test split was read)
- `src/regression.py` data, split and pipelines for Q3; `src/q3_regression.py`, `src/q3_small_sample.py` Question 3
- `outputs/tables`, `outputs/figures` saved results
- `report/main.tex` LaTeX report
