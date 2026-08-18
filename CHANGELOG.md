# Changelog

All notable changes to this project will be documented in this file.

## Phase 1 - Project Setup & Strategy
- Initialized workspace structure.
- Created dataset simulation planning.
- Excluded protected demographics to prevent bias.
- Drafted README project goals.

## Phase 2 - Dataset Analysis
- Simulated raw panel dataset of 1,000 employees over 8 quarters.
- Cleaned missing values and created `data/cleaned_employee_data.csv`.
- Visualized department features and target correlations.

## Phase 3 - Feature Engineering
- Scaled numerical features using `StandardScaler`.
- One-hot encoded department variables.
- Constructed historical input sequences of shape `(Samples, 7, 13)` and target labels in `data/X_sequences.npy` and `data/y_sequences.npy`.
- Formulated an employee-aware, chronological train/validation/test split.

## Phase 4 - Random Forest Baseline
- Flattened the sequences into a wide `(1, 91)` vector format.
- Trained a Scikit-Learn `RandomForestClassifier` with balanced class weights.
- Calculated test performance (Accuracy: 0.9600, F1-Score: 0.8333) and plotted the baseline confusion matrix.

## Phase 5 - Simple RNN
- Built a Keras `SimpleRNN` sequential classifier (32 units, tanh, dropout, dense sigmoid output).
- Fits on 3D sequence tensors `(1, 7, 13)`.
- Reached test Accuracy: 0.9000 and Recall: 0.9167.

## Phase 6 - LSTM Network
- Developed a Gated `LSTM` network (32 units, dropout, dense sigmoid).
- Analyzed learning curves and resolved early stopping checkpoints.
- Reached test Accuracy: 0.8900 and Recall: 0.6667.

## Phase 7 - Model Comparison & Explainability
- Evaluated all models side-by-side on an identical test set.
- Performed threshold tuning (recommended 0.30 to optimize Random Forest recall).
- Run permutation feature importance to identify performance ratings as the primary signal.

## Phase 8 - Streamlit Dashboard
- Created `app/app.py` as an interactive user interface.
- Programmed sample scenario profile loaders (Low/Medium/High risk profiles) and manual entry forms.
- Added custom styling and trend visualizations.

## Phase 9 - Testing & Validation
- Executed unit tests for data range validation, data leakage checks, and metric consistency.
- Built a verification test script `src/test_model.py`.
- Compiled `reports/testing_validation_report.md` proving 17/17 tests passed.

## Phase 10 - Deployment Preparation
- Audited repository for secrets and verified zero hardcoded credentials.
- Configured `.gitignore` for python, checkpoints, and IDE environments.
- Drafted deployment instructions for Streamlit Community Cloud.

## Phase 11 - Final Documentation
- Polished `README.md` with system design and evaluation tables.
- Wrote academic-grade project description and detailed technical docs.
- Created project report screenshot guides.
