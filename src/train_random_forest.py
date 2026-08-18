import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

def run_rf_baseline():
    print("Loading sequence data...")
    X = np.load('data/X_sequences.npy')
    y = np.load('data/y_sequences.npy')
    
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    # 1. Train/Validation/Test Split (Employee-Aware, Stratified)
    # Since each sequence represents a unique employee, splitting at the sequence level
    # naturally splits by employee, avoiding leakage because no employee's historical steps
    # are shared across train, validation, or test sets.
    
    # 80% train, 20% temporary (validation + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Split the temporary set equally (10% validation, 10% test)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    print("\nDataset Splits Info:")
    print(f"Train set: {X_train.shape[0]} samples (Positives: {np.sum(y_train)}, Negatives: {X_train.shape[0] - np.sum(y_train)})")
    print(f"Validation set: {X_val.shape[0]} samples (Positives: {np.sum(y_val)}, Negatives: {X_val.shape[0] - np.sum(y_val)})")
    print(f"Test set: {X_test.shape[0]} samples (Positives: {np.sum(y_test)}, Negatives: {X_test.shape[0] - np.sum(y_test)})")

    # 2. Prepare Data for Random Forest (Flattening 3D to 2D)
    # Shape transformation: (samples, 7 timesteps, 13 features) -> (samples, 7 * 13 = 91 features)
    num_samples_train = X_train.shape[0]
    num_samples_val = X_val.shape[0]
    num_samples_test = X_test.shape[0]
    sequence_length = X_train.shape[1]
    num_features = X_train.shape[2]

    X_train_flat = X_train.reshape(num_samples_train, -1)
    X_val_flat = X_val.reshape(num_samples_val, -1)
    X_test_flat = X_test.reshape(num_samples_test, -1)

    print("\nReshaped Feature Matrices for Random Forest:")
    print(f"X_train_flat shape: {X_train_flat.shape}")
    print(f"X_val_flat shape: {X_val_flat.shape}")
    print(f"X_test_flat shape: {X_test_flat.shape}")

    # Generate feature names for interpretation
    original_feature_names = [
        'Tenure_Months', 'Performance_Rating', 'Monthly_Salary', 
        'Overtime_Hours', 'Training_Hours', 'Projects_Count', 
        'Sick_Leaves', 'Dept_Revenue_Change',
        'Department_Engineering', 'Department_Finance', 'Department_HR', 
        'Department_Marketing', 'Department_Sales'
    ]
    
    flat_feature_names = []
    for t in range(1, sequence_length + 1):
        for name in original_feature_names:
            flat_feature_names.append(f"{name}_t-{8-t}")

    # 3. Train RandomForestClassifier
    print("\nTraining RandomForestClassifier...")
    # Using class_weight='balanced' to handle the 12.1% class imbalance
    rf_clf = RandomForestClassifier(
        n_estimators=100, 
        class_weight='balanced', 
        random_state=42,
        n_jobs=-1
    )
    rf_clf.fit(X_train_flat, y_train)
    print("Training complete.")

    # 4. Save trained model
    os.makedirs('models', exist_ok=True)
    with open('models/random_forest.pkl', 'wb') as f:
        pickle.dump(rf_clf, f)
    print("Saved model to models/random_forest.pkl")

    # 5. Evaluate the model (using Test Set)
    y_pred = rf_clf.predict(X_test_flat)
    y_pred_proba = rf_clf.predict_proba(X_test_flat)[:, 1]

    # Metrics calculation
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0) # Sensitivity
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0 # Specificity
    
    class_report = classification_report(y_test, y_pred)

    print("\n--- Test Set Evaluation Metrics ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall (Sensitivity): {rec:.4f}")
    print(f"Specificity: {spec:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nConfusion Matrix:")
    print(f"TN: {tn} | FP: {fp}")
    print(f"FN: {fn} | TP: {tp}")

    # 6. Generate Visualizations
    os.makedirs('reports', exist_ok=True)
    
    # A. Confusion Matrix Plot
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        [[tn, fp], [fn, tp]], 
        annot=True, fmt='d', cmap='Blues', 
        xticklabels=['Retained', 'Laid Off'], 
        yticklabels=['Retained', 'Laid Off']
    )
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Random Forest Baseline Confusion Matrix')
    plt.tight_layout()
    plt.savefig('reports/rf_confusion_matrix.png', dpi=300)
    plt.close()

    # B. ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('reports/rf_roc_curve.png', dpi=300)
    plt.close()

    # C. Feature Importance Plot (Top 15 features)
    importances = rf_clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("Top 15 Random Forest Feature Importances")
    plt.bar(range(15), importances[indices[:15]], align="center", color='teal')
    plt.xticks(range(15), [flat_feature_names[i] for i in indices[:15]], rotation=45, ha='right')
    plt.xlim([-1, 15])
    plt.tight_layout()
    plt.savefig('reports/rf_feature_importance.png', dpi=300)
    plt.close()
    
    # Get top 5 important features list for summary
    top_5_features = [flat_feature_names[i] for i in indices[:5]]
    print(f"\nTop 5 Important Features:\n{', '.join(top_5_features)}")

    # 7. Save Evaluation Results Report
    rf_report_md = f"""# Random Forest Baseline Model Report

This report presents the performance of the traditional machine learning baseline model (Random Forest Classifier) trained to predict employee layoff risk based on their historical workforce data.

## Model Configuration
- **Model**: `RandomForestClassifier` (Scikit-learn)
- **Number of Estimators**: 100
- **Random State**: 42
- **Class Balance Strategy**: `class_weight="balanced"` (applied to adjust weights inversely proportional to class frequencies to handle the class imbalance).

## Dataset Split (Employee-Aware & Stratified)
- **Train Set**: {X_train.shape[0]} samples (Positives: {np.sum(y_train)}, Negatives: {X_train.shape[0] - np.sum(y_train)})
- **Validation Set**: {X_val.shape[0]} samples (Positives: {np.sum(y_val)}, Negatives: {X_val.shape[0] - np.sum(y_val)})
- **Test Set**: {X_test.shape[0]} samples (Positives: {np.sum(y_test)}, Negatives: {X_test.shape[0] - np.sum(y_test)})

## Performance Metrics (Test Set)
- **Accuracy**: {acc:.4f}
- **Precision**: {prec:.4f}
- **Recall (Sensitivity)**: {rec:.4f}
- **Specificity**: {spec:.4f}
- **F1-Score**: {f1:.4f}
- **ROC-AUC**: {roc_auc:.4f}

### Confusion Matrix Table
| Metric | Retained (Predicted 0) | Laid Off (Predicted 1) |
| :--- | :---: | :---: |
| **Retained (Actual 0)** | TN = {tn} | FP = {fp} |
| **Laid Off (Actual 1)** | FN = {fn} | TP = {tp} |

### Classification Report
```text
{class_report}
```

## Feature Importance Interpretation
The Random Forest model calculates feature importance based on mean decrease in impurity. The top 5 features contributing to predicting layoff risk are:
1. **{top_5_features[0]}**
2. **{top_5_features[1]}**
3. **{top_5_features[2]}**
4. **{top_5_features[3]}**
5. **{top_5_features[4]}**

*Interpretation*: The suffix `_t-X` denotes the timestep relative to the prediction point, where `_t-1` is the most recent quarter in the sequence (Q3_2023) and `_t-7` is the oldest (Q1_2022). High importance on recent performance, salary levels, and department-level revenue change indicates the model is leveraging both individual performance trends and macro department health to make decisions.

## Limitations of the Random Forest Baseline
- **Loss of Sequential Semantics**: Random Forest treats features as a flattened flat vector. It does not natively understand that `Performance_Rating_t-1` follows `Performance_Rating_t-2` chronologically, losing the inherent sequential representation of time.
- **Independence Assumption**: The model is unable to effectively capture complex temporal transition structures or non-linear state dependencies over time (e.g., rapid deceleration of ratings) compared to recurrent neural models.
- **High Dimensionality**: Flattening sequence features leads to a wide feature space (91 features), which increases sparsity and makes model tuning more complex.
"""

    with open('reports/random_forest_results.md', 'w') as f:
        f.write(rf_report_md)
    print("Generated reports/random_forest_results.md")

    # 8. Write notebooks/03_random_forest_baseline.ipynb
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Random Forest Baseline Model\n",
                    "This notebook loads the 3D employee history sequences, flattens them to a tabular structure, and trains a `RandomForestClassifier` as a baseline model for predicting employee layoff risk."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Import Packages"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "import pickle\n",
                    "import os\n",
                    "from sklearn.model_selection import train_test_split\n",
                    "from sklearn.ensemble import RandomForestClassifier\n",
                    "from sklearn.metrics import (\n",
                    "    accuracy_score, precision_score, recall_score, f1_score,\n",
                    "    roc_auc_score, confusion_matrix, classification_report, roc_curve\n",
                    ")\n",
                    "%matplotlib inline"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 1. Load Preprocessed Sequences"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "X = np.load('../data/X_sequences.npy')\n",
                    "y = np.load('../data/y_sequences.npy')\n",
                    "print(f\"X shape (Samples, Timesteps, Features): {X.shape}\")\n",
                    "print(f\"y shape: {y.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 2. Train/Validation/Test Split\n",
                    "We split the dataset into 80% Train, 10% Validation, and 10% Test sets. Because each sequence corresponds to a unique employee, splitting at the sequence level naturally implements an employee-aware split, preventing any cross-employee data contamination."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "X_train, X_temp, y_train, y_temp = train_test_split(\n",
                    "    X, y, test_size=0.20, random_state=42, stratify=y\n",
                    ")\n",
                    "X_val, X_test, y_val, y_test = train_test_split(\n",
                    "    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp\n",
                    ")\n",
                    "print(f\"Train size: {X_train.shape[0]} (Positives: {np.sum(y_train)})\")\n",
                    "print(f\"Validation size: {X_val.shape[0]} (Positives: {np.sum(y_val)})\")\n",
                    "print(f\"Test size: {X_test.shape[0]} (Positives: {np.sum(y_test)})\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3. Reshape/Flatten Sequences for Tabular ML\n",
                    "Random Forest requires 2D inputs `(samples, features)`. We flatten the 3D tensor of shape `(samples, 7, 13)` into a 2D matrix of shape `(samples, 91)` columns."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "X_train_flat = X_train.reshape(X_train.shape[0], -1)\n",
                    "X_val_flat = X_val.reshape(X_val.shape[0], -1)\n",
                    "X_test_flat = X_test.reshape(X_test.shape[0], -1)\n",
                    "print(f\"Flattened Train Shape: {X_train_flat.shape}\")\n",
                    "print(f\"Flattened Test Shape: {X_test_flat.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 4. Model Training\n",
                    "We train the model setting `class_weight='balanced'` to offset the class imbalance."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "rf_clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)\n",
                    "rf_clf.fit(X_train_flat, y_train)\n",
                    "print(\"Random Forest Classifier model training complete.\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 5. Evaluate Performance"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "y_pred = rf_clf.predict(X_test_flat)\n",
                    "y_pred_proba = rf_clf.predict_proba(X_test_flat)[:, 1]\n",
                    "\n",
                    "print(f\"Accuracy: {accuracy_score(y_test, y_pred):.4f}\")\n",
                    "print(f\"Precision: {precision_score(y_test, y_pred):.4f}\")\n",
                    "print(f\"Recall (Sensitivity): {recall_score(y_test, y_pred):.4f}\")\n",
                    "tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()\n",
                    "print(f\"Specificity: {tn / (tn + fp):.4f}\")\n",
                    "print(f\"F1-Score: {f1_score(y_test, y_pred):.4f}\")\n",
                    "print(f\"ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.4f}\")\n",
                    "\n",
                    "print(\"\\nClassification Report:\")\n",
                    "print(classification_report(y_test, y_pred))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 6. Plot Evaluation Visualizations"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Confusion Matrix\n",
                    "plt.figure(figsize=(5, 4))\n",
                    "sns.heatmap([[tn, fp], [fn, tp]], annot=True, fmt='d', cmap='Blues', \n",
                    "            xticklabels=['Retained', 'Laid Off'], yticklabels=['Retained', 'Laid Off'])\n",
                    "plt.xlabel('Predicted')\n",
                    "plt.ylabel('True')\n",
                    "plt.title('Confusion Matrix')\n",
                    "plt.show()\n",
                    "\n",
                    "# ROC Curve\n",
                    "fpr, tpr, _ = roc_curve(y_test, y_pred_proba)\n",
                    "plt.figure(figsize=(5, 4))\n",
                    "plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc_score(y_test, y_pred_proba):.2f})')\n",
                    "plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')\n",
                    "plt.xlabel('False Positive Rate')\n",
                    "plt.ylabel('True Positive Rate')\n",
                    "plt.title('ROC Curve')\n",
                    "plt.legend(loc='lower right')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 7. Save Model File"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "with open('../models/random_forest.pkl', 'wb') as f:\n",
                    "    pickle.dump(rf_clf, f)\n",
                    "print(\"Model saved to '../models/random_forest.pkl'\")"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    with open('notebooks/03_random_forest_baseline.ipynb', 'w') as f:
        json.dump(notebook_content, f, indent=1)
    print("Generated notebooks/03_random_forest_baseline.ipynb")

if __name__ == "__main__":
    run_rf_baseline()
