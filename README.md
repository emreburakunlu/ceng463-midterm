# CENG463 Take-Home Midterm (Telco churn + California housing)

Student ID 310201035. Seed 463 everywhere (`src/common.py`).

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd src
python q1_data_prep.py          # Q1: audit, split (writes data/splits.json), leakage demo, figures, tables
python q2_classification.py       # Q2: tuning, validation metrics, imbalance study, error analysis
python export_latex_tables.py   # CSV tables -> LaTeX snippets used by report/main.tex
python make_notebooks.py        # builds the notebooks in notebooks/ from the scripts
```
Data: `data/Telco-Customer-Churn.csv` (IBM sample dataset, https://github.com/IBM/telco-customer-churn-on-icp4d).
The frozen split lives in `data/splits.json` and is reused by Q2, Q4 and Q5. The test split is not read before the final evaluation.

## Layout
- `src/common.py` data loading, fixed split, leakage-safe preprocessors
- `src/q1_data_prep.py` Question 1
- `src/classifiers.py` pipelines and grids; `src/q2_classification.py` Question 2
- `outputs/tables`, `outputs/figures` saved results
- `report/main.tex` LaTeX report
