# Project Report Screenshot Guide

This guide highlights the **13 recommended screenshots** to capture from the notebooks and running application for inclusion in your B.Tech final-year AIML project report.

---

## List of Recommended Screenshots

### 1. Dataset Preview
- **Source**: `notebooks/01_data_understanding.ipynb`
- **Focus**: The first/last 5 rows of `raw_employee_data.csv` showing the multi-period tracking structure of employee IDs across quarters.

### 2. Exploratory Data Analysis (EDA)
- **Source**: `reports/target_relationships.png` (or correlation matrix notebook cell)
- **Focus**: The correlation heatmap and pairplots showing target relationships.

### 3. Sequence Generation
- **Source**: `notebooks/02_feature_engineering.ipynb`
- **Focus**: The output log demonstrating the sequence shape `(Samples, 7, 13)` and `y` sequence target array shape.

### 4. Random Forest Results
- **Source**: `notebooks/03_random_forest_baseline.ipynb`
- **Focus**: The baseline test set classification report (F1 score of 0.8333 and confusion matrix table).

### 5. RNN Training
- **Source**: `reports/rnn_loss_curves.png`
- **Focus**: Simple RNN training and validation loss curves showing convergence.

### 6. LSTM Training
- **Source**: `reports/lstm_loss_curves.png`
- **Focus**: LSTM loss and accuracy curves displaying convergence.

### 7. Model Comparison
- **Source**: `reports/comparison_metrics.png`
- **Focus**: The comparative bar chart matching accuracy, precision, recall, and F1-score across all 3 models.

### 8. Confusion Matrix Comparison
- **Source**: `reports/comparison_confusion_matrices.png`
- **Focus**: Side-by-side heatmaps of the confusion matrices for Random Forest, Simple RNN, and LSTM.

### 9. Streamlit Dashboard Home Page
- **Source**: Running Streamlit App (`http://localhost:8501`)
- **Focus**: The primary input interface showing numerical sliders, sidebar navigation, and the default "Scenario 1: Low Risk" pre-population option.

### 10. Prediction Results
- **Source**: Running Streamlit App (Layoff Risk Predictor)
- **Focus**: The resulting dashboard output for a high-risk employee (e.g., Scenario 2), displaying the red-bordered alert card with risk percentage and the advisory disclaimer.

### 11. Model Performance Tab
- **Source**: Running Streamlit App (Model Performance menu page)
- **Focus**: The comparison metrics table and embedded ROC curves displayed in the UI.

### 12. GitHub Repository
- **Source**: Web Browser (GitHub interface)
- **Focus**: The polished GitHub repository main page showing the complete directory tree, README structure, and file layouts.

### 13. Live Deployed Application
- **Source**: Web Browser (Streamlit Cloud URL)
- **Focus**: The application running live on Streamlit Community Cloud.
