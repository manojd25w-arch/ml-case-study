# Loan Approval Prediction System – Case Study Notebook (`case_study_demo.ipynb`)

Interactive Jupyter Notebook accompanying the **Loan Approval Prediction System** case study (Course: Machine Learning – **BAI503**).  
The notebook implements the end-to-end machine learning workflow on the [Kaggle Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset), comparing **Feature Sets A, B, and C** under both a **direct 80/20 stratified train/test split** and **5-Fold Stratified Cross-Validation**, evaluating **algorithmic bias & fairness**, and demonstrating real-time underwriting predictions.

---

## 1. Quick Start

### Prerequisites
- **Python 3.10+** (verified on Python 3.14.6)
- Required libraries: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`

### Install Dependencies (if needed)
```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
```
*(In `case_study_demo.ipynb`, you can also uncomment `# !pip install -q numpy pandas matplotlib seaborn scikit-learn` in Cell 1 when running in Google Colab or a fresh kernel.)*

### Launch the Notebook
1. **In VS Code / Cursor / Antigravity**: Open `case_study_demo.ipynb`, choose your Python kernel (`.venv` or base Python with `scikit-learn`), and click **Run All**.
2. **In Classic Jupyter / JupyterLab**:
   ```bash
   cd path/to/loan_approval_prediction
   python -m notebook case_study_demo.ipynb
   ```
3. **Dataset Auto-Loading**: If `loan_data.csv` is not present locally, **Cell 2** automatically downloads the Kaggle dataset CSV (`614` rows × `13` columns) from the GitHub mirror.

---

## 2. Notebook Structure (Cell-by-Cell Guide)

| Code Cell | Section | Description |
| :--- | :--- | :--- |
| **Cell 1** | **Environment & Imports** | Imports `numpy`, `pandas`, `matplotlib`, `seaborn`, and `scikit-learn` estimators/metrics. |
| **Cell 2** | **Data Ingestion & Missingness** | Loads `loan_data.csv` (`614 × 13`), checks duplicates (`0`), and profiles missing values (`149` cells across 7 features). |
| **Cell 3** | **EDA & Distribution Analysis** | Plots target distribution (`68.7%` Approved / `31.3%` Rejected), missing counts, `Credit_History` approval rates, raw right-skewed monetary distributions vs. near-normal log transforms, `1.5 × IQR` outlier summaries, and the Pearson correlation heatmap. |
| **Cell 4** | **Cleaning, Engineering & 80/20 Split** | Cleans `Dependents` (`3+ → 3`), maps `Loan_Status` (`Y→1, N→0`), builds `LoanFeatureEngineer` (`TotalIncome`, `EMI`, `Loan_to_TotalIncome_Ratio`, `EMI_to_TotalIncome_Ratio`, `Log_TotalIncome`, `Log_LoanAmount`), and creates a single stratified `80/20` split (`491` train / `123` test). |
| **Cell 5** | **Set A, Set B & Set C (80/20 Split)** | Evaluates Logistic Regression, KNN, Decision Tree, SVM, and Random Forest directly on the `80/20` split (no 5-fold CV) using leak-free `ColumnTransformer` pipelines. |
| **Cell 6** | **5-Fold Stratified CV** | Runs `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` across all 15 `(Set, Model)` pairs on all `614` rows. |
| **Cell 7** | **Holdout vs. 5-Fold CV Comparison** | Merges Cell 5 and Cell 6 results side-by-side (`F1_Gap`, `AUC_Gap`) and plots Set C comparison bar charts. |
| **Cell 8** | **Threshold & Class-Weight Sensitivity** | Runs Set A Youden J-index threshold sweeps and compares default vs. `class_weight="balanced"`. |
| **Cell 9** | **Visual Diagnostics & Attributions** | Plots Set C ROC curves, Test F1 across Sets A/B/C, Set A vs. Set C Random Forest confusion matrices, Gini feature importances, and Logistic Regression odds ratios. |
| **Cell 10** | **Fairness Audit & Mitigation** | Evaluates Disparate Impact Ratio (`80%` Rule), Statistical Parity Difference (`SPD`), Equal Opportunity Difference (`EOD`), intersectional bias (`Married Male` vs. `Single Female`), and post-processing female threshold tuning ($\tau_{\text{Female}} = 0.40$). |
| **Cells 11–12** | **Interactive Underwriting Demo** | Defines `predict_loan_application(...)` returning styled decision cards (`APPROVED`/`REJECTED`, probability, EMI, DTI, and underwriting factors) for 3 sample profiles plus an editable custom playground cell. |

---

## 3. Feature Sets Evaluated

| Set | Predictors Included | Purpose |
| :--- | :--- | :--- |
| **Set A (6)** | `ApplicantIncome`, `LoanAmount`, `Credit_History`, `Education`, `Self_Employed`, `Property_Area` | Primary problem-specified baseline |
| **Set B (11)** | All 11 raw inputs (adds `Gender`, `Married`, `Dependents`, `CoapplicantIncome`, `Loan_Amount_Term`) | Full raw-feature comparison |
| **Set C (9)** | `TotalIncome`, `EMI`, `Loan_to_TotalIncome_Ratio`, `Log_TotalIncome`, `Credit_History`, `Education`, `Property_Area`, `Married`, `Gender` | Domain-engineered banking ratios + selected demographics |

---

## 4. Key Experimental Results (Verified from `case_study_demo.ipynb`)

### A. Single `80/20` Holdout Split vs. 5-Fold Stratified CV

| Set | Model | Holdout Acc | Holdout F1 | Holdout AUC | 5-Fold CV Acc | 5-Fold CV F1 | 5-Fold CV AUC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| A | Logistic Regression | 0.8537 | 0.9032 | 0.8310 | 0.8079 | 0.8753 | 0.7430 |
| A | KNN | 0.8455 | 0.8973 | 0.7715 | 0.7948 | 0.8648 | 0.7209 |
| A | Decision Tree | 0.8455 | 0.8984 | 0.7384 | 0.8013 | 0.8710 | 0.6968 |
| A | SVM | 0.8537 | 0.9032 | 0.8437 | 0.8095 | 0.8765 | 0.7177 |
| A | Random Forest | 0.8537 | 0.9032 | 0.8133 | 0.8095 | 0.8765 | 0.7469 |
| B | Logistic Regression | 0.8537 | 0.9032 | 0.8307 | **0.8111** | **0.8774** | 0.7455 |
| B | KNN | 0.8374 | 0.8901 | 0.8268 | 0.7997 | 0.8693 | 0.7553 |
| B | Decision Tree | 0.8537 | 0.9032 | 0.7633 | 0.8046 | 0.8737 | 0.6907 |
| B | SVM | 0.8537 | 0.9032 | 0.7870 | 0.8095 | 0.8765 | 0.6975 |
| B | Random Forest | 0.8537 | 0.9032 | 0.8090 | 0.8095 | 0.8762 | 0.7499 |
| C | Logistic Regression | 0.8537 | 0.9032 | 0.8167 | 0.8095 | 0.8765 | 0.7382 |
| C | KNN | 0.8618 | 0.9061 | 0.8573 | 0.7899 | 0.8605 | 0.7225 |
| C | Decision Tree | 0.8537 | 0.8989 | 0.7650 | 0.7932 | 0.8616 | 0.7001 |
| C | SVM | 0.8374 | 0.8936 | 0.8715 | 0.8078 | 0.8758 | **0.7800** |
| **C** | **Random Forest** | **0.8699** | **0.9111** | **0.8960** | 0.8095 | 0.8738 | **0.7800** |

> **Why `80/20` (`random_state=42`) scores higher than 5-Fold CV:** Because the holdout partition contains only `123` rows (`38` rejected cases), single-split metrics carry high sampling variance (across 10 random seeds, Set C Random Forest ROC-AUC ranges from `0.7015` to `0.8960`). **5-Fold Stratified CV** evaluates all `614` records out-of-fold, providing the lower-variance generalization benchmark.

### B. Holdout Fairness Audit & Mitigation (Set C Random Forest)

| Comparison | Priv. Rate | Unpriv. Rate | Disparate Impact Ratio | 80% Rule | EOD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gender (Male vs Female)** | 81.2% | 60.0% | 0.739 | **FAIL** | -0.129 |
| **Marital Status (Married vs Single)** | 82.3% | 68.2% | 0.829 | **PASS** | -0.063 |
| **Education (Graduate vs Non-Grad)** | 80.0% | 65.2% | 0.815 | **PASS** | -0.043 |
| **Location (Semiurban vs Rural)** | 73.5% | 79.4% | 1.081 | **PASS** | +0.010 |
| **Intersectional (Married Male vs Single Female)** | 83.8% | 56.2% | **0.671** | **FAIL** | -0.125 |
| **Gender Mitigated ($\tau_{\text{Female}} = 0.40$)** | 81.2% | **72.0%** | **0.886** | **PASS** | **+0.014** |

---

## 5. Related Project Files
- **[case_study_demo.ipynb](case_study_demo.ipynb)** — Main interactive notebook documented here
- **[build_case_study_notebook.py](build_case_study_notebook.py)** — Python generator script that builds `case_study_demo.ipynb`
- **[Loan_Approval_Prediction_Case_Study.pdf](Loan_Approval_Prediction_Case_Study.pdf)** — Complete 17-page VTU / BMSIT formatted Case Study report
- **[README.md](README.md)** — Full modular Python repository documentation (`main.py`, `models.py`, `fairness_audit.py`, `app_cli.py`)
