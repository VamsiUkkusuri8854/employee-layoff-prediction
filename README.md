# Employee Layoff Risk Prediction Using Recurrent Neural Network

## Overview
This project presents an end-to-end machine learning and deep learning research pipeline designed to predict employee layoff risks based on multi-quarter sequential employment indicators. By modeling employee metrics over time, we investigate whether recurrent architectures (Simple RNN and LSTM) can capture chronological performance and operational trends better than static models to support strategic decision-making.

> [!IMPORTANT]  
> **Responsible AI Advisory**: This system is a research/decision-support prototype. Layoff risk estimates are mathematical simulations based on synthetic data. This system must **never** be used as the sole or automated basis for employment, termination, or promotion decisions. Workforce restructuring represents a sensitive event requiring human empathy, qualitative context, and legal oversight.

## Problem Statement
Traditional workforce analytics often rely on static or aggregated snapshots of employee performance, ignoring chronological progression. During organizational restructuring, identifying vulnerable employee trajectories early is crucial for providing transition support or retraining. The challenge lies in building a sequence-aware predictive system that tracks multi-period indicators (e.g., performance declines, rising overtime, and department-level revenue changes) while maintaining strict ethical safeguards and preventing demographic bias.

## Objectives
1. **Develop a Sequential Data Pipeline**: Create a robust panel data framework tracking employees chronologically over 8 quarters.
2. **Train and Compare Models**: Build a Random Forest baseline (tabular representation) and compare it against Simple RNN and LSTM models.
3. **Implement Explainability**: Provide feature importance mapping to identify the primary drivers of layoff risk.
4. **Deploy a Decision-Support Dashboard**: Create an interactive Streamlit application allowing users to run predictions and view trends.
5. **Enforce Safety & Fairness**: Exclude protected personal attributes to prevent demographic bias and integrate ethical advisories.

## Proposed Solution
The project implements a time-series sequence framework. For each employee, the system collects 13 behavioral and financial features across the first 7 quarters (inputs) to predict the layoff status in the 8th quarter (target). The best-performing model is serialized and deployed within a Streamlit dashboard that translates sequential inputs into visual risk assessments.

## System Architecture
Below is the system data flow and architecture:

```mermaid
graph TD
    A[Raw Panel Dataset] --> B[Data Cleaning & Verification]
    B --> C[Feature Engineering & Scaling]
    C --> D[Chronological Sequencing]
    D -->|Flattened Sequence| E[Random Forest Baseline]
    D -->|3D Sequence Tensor| F[Simple RNN]
    D -->|3D Sequence Tensor| G[LSTM]
    E & F & G --> H[Model Evaluation & Comparison]
    H -->|Selected Model| I[Streamlit Web App]
```

## Dataset
- **Type**: Synthetically simulated panel dataset representing a 1,000-employee workforce tracked over 8 quarters (Q1_2022 to Q4_2023), resulting in 8,000 rows.
- **Features**: Tenure, Performance Rating, Monthly Salary, Overtime, Training Hours, Projects, Sick Leaves, and Department Revenue Change.
- **Target**: `Layoff_Affected` (1 if affected in Q4_2023, 0 otherwise).
- **Limitations**: The labels are entirely simulated based on structural rules (e.g., negative revenue change coupled with performance drop). It does not reflect macro-economic complexities or qualitative human elements.

## Data Preprocessing
- **Missing Values**: Handled in preprocessing to guarantee zero null values.
- **Encoding**: Categorical feature `Department` is one-hot encoded into 5 binary indicators.
- **Scaling**: Continuous variables are standardized using `StandardScaler` fitted *exclusively* on the training split to prevent test-time leakage.
- **Leakage Prevention**: An employee-aware, chronological split (80% Train, 10% Val, 10% Test) ensures sequence segments of the same employee never cross partitions.

## Sequence Generation
- **Sequence Length**: Fixed at 7 quarters (`t-7` to `t-1`).
- **Input Shape**: `(Samples, 7, 13)` representing the timesteps and encoded features.
- **Target Construction**: Evaluated solely at the final timestep (`t` or Q4_2023) to represent next-period prediction.

## Models
### Random Forest
- **Purpose**: Establishes the tabular baseline. 
- **Configuration**: Trained with 100 estimators and `class_weight='balanced'`. The input sequence is flattened to a `(1, 91)` vector.

### Simple RNN
- **Purpose**: Capture temporal changes using simple recurrence.
- **Configuration**: 32 hidden units with `tanh` activation, 0.2 dropout, and Dense Sigmoid output. Fits on the 3D tensor.

### LSTM
- **Purpose**: Prevent vanishing gradients over time and capture long-term dependencies.
- **Configuration**: 32 hidden units, 0.2 dropout, Dense Sigmoid output.

## Model Evaluation
All models were evaluated on the identical 100-sample test set (12 actual layoff cases, 88 retained cases):

| Model | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.9600 | 0.8333 | 0.8333 | 0.9773 | 0.8333 | 0.9844 |
| **Simple RNN** | 0.9000 | 0.5500 | 0.9167 | 0.8977 | 0.6875 | 0.9744 |
| **LSTM** | 0.8900 | 0.5333 | 0.6667 | 0.9205 | 0.5926 | 0.9678 |

## Results
- **Best Model**: **Random Forest** was selected for production deployment.
- **Rationalization**: While Simple RNN achieved a slightly higher raw Recall (0.9167 vs 0.8333), it generated 9 False Positives (Precision of 0.5500). Random Forest demonstrated the highest F1-Score (0.8333) and ROC-AUC (0.9844) with only 2 False Positives.
- **Deep Learning Trade-off**: Given the small dataset size (1,000 employees), the highly parameterized LSTM (5,921 weights) suffered from overfitting, failing to outperform the robust tree-based baseline.

## Explainability
- **Random Forest Importance**: Calculated using Mean Decrease in Impurity. The top contributors are performance ratings from recent quarters (`Performance_Rating_t-1`, `Performance_Rating_t-3`), indicating that individual trajectory is the primary predictor.
- **RNN Permutation Importance**: Measures ROC-AUC drop when a sequence feature is shuffled. Shuffling `Performance_Rating` caused a major drop (0.2680), confirming performance as the strongest temporal signal.
- **Limitations**: Feature importances indicate correlation, not direct causal relationships.

## Streamlit Application
The web app (`app/app.py`) provides:
- **Layoff Risk Predictor**: Input quarterly history manually or load demo scenario profiles (Low, Medium, High risk).
- **Historical Trend Charting**: Displays performance and financial curves over 7 quarters.
- **Model Performance Tab**: Visualizes validation curves, ROC charts, and confusion matrices.
- **AI Ethics Safeguards**: Integrates a permanent responsible use warning.

## Testing
We performed comprehensive validation:
- **Data Audits**: Check for nulls, duplicates, and boundary limits.
- **Split Isolation**: Confirmed zero overlapping sequence hashes between datasets (no data leakage).
- **Robustness Checks**: The application checks inputs and throws user-friendly warnings for negative values.
- **Automated Tests**: Script `src/test_model.py` checks file paths, configs, and executes mock inferences.

## Responsible AI
- **Bias Mitigation**: Sensitive demographic attributes (gender, age, race, religion) are excluded.
- **Interpretation**: Predictions must be treated as mathematical advisory estimates, not causal facts.
- **Human Oversight**: A human HR specialist must verify any advisory flag, taking into account qualitative context not visible to the algorithm.

## Project Structure
```
employee-layoff-prediction/
├── app/
│   └── app.py
├── data/
│   ├── X_sequences.npy
│   ├── cleaned_employee_data.csv
│   ├── raw_employee_data.csv
│   └── y_sequences.npy
├── models/
│   ├── lstm_model.keras
│   ├── lstm_training_history.pkl
│   ├── model_config.json
│   ├── random_forest.pkl
│   ├── rnn_model.keras
│   ├── rnn_training_history.pkl
│   └── scaler.pkl
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_random_forest_baseline.ipynb
│   ├── 04_rnn_model.ipynb
│   ├── 05_lstm_model.ipynb
│   ├── 06_model_comparison.ipynb
│   └── 07_testing_validation.ipynb
├── reports/
│   ├── comparison_confusion_matrices.png
│   ├── comparison_metrics.png
│   ├── comparison_roc_curves.png
│   ├── deployment_checklist.md
│   ├── deployment_report.md
│   ├── model_comparison_report.md
│   └── testing_validation_report.md
├── src/
│   ├── clean_and_build_notebook.py
│   ├── compare_models.py
│   ├── feature_engineering.py
│   ├── generate_data.py
│   ├── run_testing_pipeline.py
│   ├── save_scaler.py
│   ├── test_model.py
│   ├── train_lstm.py
│   ├── train_random_forest.py
│   └── train_rnn.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation
1. Clone this repository to your local environment:
   ```bash
   git clone https://github.com/your-username/employee-layoff-prediction.git
   ```
2. Navigate into the project root directory:
   ```bash
   cd employee-layoff-prediction
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running Locally
Start the Streamlit application server by running the following command:
```bash
streamlit run app/app.py
```
This launches the app locally at `http://localhost:8501`.

## Deployment
Host the dashboard live on **Streamlit Community Cloud**:
1. Push this project folder to a GitHub repository.
2. Log in at [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **New App**, select your repository, branch `main`, and set the main file path to `app/app.py`.
4. Click **Deploy**. Dependencies from `requirements.txt` will install automatically.

## Limitations
- **Synthetic Panel Data**: The model is trained on simulated data. The patterns represent structural rules set during data creation and may not reflect real organizational transitions.
- **Short Sequences**: The model is bound to sequences of exactly 7 quarters. Changes happening before that window are ignored.
- **No Causal Relationships**: Feature importance reflects predictive correlations only. High risk prediction does not mean a performance dip directly causes layoffs, only that it correlates under restructuring.
- **Not Automated Decision Maker**: The prototype estimates risk for decision-support and must never make automated workforce decisions.

## Future Enhancements
- **Multi-Source Datasets**: Incorporate public employment metrics or real corporate anonymized records.
- **Variable-Length RNNs**: Train models to support employees with varying quarters of employment histories.
- **Expanded Explainability**: Integrate SHAP or LIME for local sequence timestep feature attributions.

## License
This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
