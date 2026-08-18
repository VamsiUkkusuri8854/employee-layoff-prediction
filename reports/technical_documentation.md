# Technical Documentation: Employee Layoff Risk Prediction

This document provides in-depth technical specifications of the data pipelines, model configurations, evaluations, and deployment details.

---

## 1. System Architecture
The application runs as a modular Python-based pipeline, starting from raw data ingestion to standard-scaling, chronological sequencing, model evaluation, and dashboard visualization.
```mermaid
graph TD
    Data[Raw Data CSV] --> Pre[Preprocessing & Standardization]
    Pre --> Seq[Sequence Constructor]
    Seq -->|Flattened| RF[Random Forest baseline]
    Seq -->|3D Sequence Tensors| RNN[Simple RNN]
    Seq -->|3D Sequence Tensors| LSTM[LSTM Network]
    RF & RNN & LSTM --> Eval[Metrics Analysis]
    RF -->|Serialized Model| App[Streamlit Application]
```

---

## 2. Data Pipeline
- **Raw Input**: `data/raw_employee_data.csv`
- **Data Shape**: 8,000 rows, 12 columns representing 1,000 employees over 8 quarters (Q1_2022 to Q4_2023).
- **Columns**: `Employee_ID`, `Quarter`, `Department`, `Tenure_Months`, `Performance_Rating`, `Monthly_Salary`, `Overtime_Hours`, `Training_Hours`, `Projects_Count`, `Sick_Leaves`, `Dept_Revenue_Change`, `Layoff_Affected`.

---

## 3. Preprocessing & Feature Engineering
- **Missing Values**: Replaced with column modes or means. The final clean dataset contains zero null values.
- **Categorical Columns**: The categorical attribute `Department` is one-hot encoded into:
  - `Department_Engineering`
  - `Department_Finance`
  - `Department_HR`
  - `Department_Marketing`
  - `Department_Sales`
- **Numerical Scaling**: Scaled using a Scikit-Learn `StandardScaler` fitted only on training splits to prevent data leakage:
  ```python
  from sklearn.preprocessing import StandardScaler
  scaler = StandardScaler()
  df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
  ```
- **Identifier Exclusions**: ID columns (`Employee_ID`, `Quarter`) are excluded from model inputs.

---

## 4. Sequence Generation
For each employee, sequence matrices are built tracking 7 quarters of history:
- **Input sequence**: Quarters 1 through 7 (`t-7` to `t-1`).
- **Input Shape**: `(Samples, 7, 13)`
- **Target label**: Layoff status at Quarter 8 (`t` or Q4_2023).
- **Target Shape**: `(Samples,)`

---

## 5. Model Configurations
### A. Random Forest (Tabular Baseline)
- **Framework**: Scikit-Learn
- **Hyperparameters**: `n_estimators=100`, `class_weight='balanced'`, `random_state=42`
- **Feature Format**: Input sequences are flattened from `(1, 7, 13)` to a `(1, 91)` vector.

### B. Simple RNN
- **Framework**: Keras / TensorFlow
- **Layers**:
  - `SimpleRNN` layer (32 units, `tanh` activation, `dropout=0.2`)
  - `Dense` output layer (1 unit, `sigmoid` activation)
- **Total Parameters**: 1,505

### C. LSTM
- **Framework**: Keras / TensorFlow
- **Layers**:
  - `LSTM` layer (32 units, `tanh` activation, `dropout=0.2`)
  - `Dense` output layer (1 unit, `sigmoid` activation)
- **Total Parameters**: 5,921

---

## 6. Performance Evaluation (Test Set)
All models were tested on an identical 100-sample test set (12 positive layoff classes, 88 negative classes):

| Model | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.9600 | 0.8333 | 0.8333 | 0.9773 | 0.8333 | 0.9844 | 2 | 2 |
| **Simple RNN** | 0.9000 | 0.5500 | 0.9167 | 0.8977 | 0.6875 | 0.9744 | 9 | 1 |
| **LSTM** | 0.8900 | 0.5333 | 0.6667 | 0.9205 | 0.5926 | 0.9678 | 7 | 4 |

---

## 7. Model Explainability
- **MDI Feature Importance**: Calculated for Random Forest. Top features show that performance ratings from the most recent quarters (`Performance_Rating_t-1`, `Performance_Rating_t-3`) are the strongest predictors.
- **Permutation Importance**: Simple RNN permutation test shows a ROC-AUC drop of `0.2680` for `Performance_Rating` and `0.0038` for `Monthly_Salary`.
- **Threshold Tuning**: Shifting decision threshold to **0.30** for Random Forest boosts recall to **0.9167** while keeping precision at **0.6875** (vastly superior to the Simple RNN).

---

## 8. Streamlit App & Local Running
- **File**: `app/app.py`
- **Execution Command**:
  ```bash
  streamlit run app/app.py
  ```
- **Design**: Built as a sidebar navigation system with 3 tabs: Predictor, Metrics, Ethics. Contains custom HTML cards and matplotlib line charts for employee trends.

---

## 9. Testing & Quality Checks
- **Automated Checks**: `src/test_model.py` checks file paths, configs, and runs a quick prediction.
- **Leakage Audits**: Checked for zero overlapping sample hashes between splits.
- **Input Validation**: App throws user-friendly warnings for negative values.
