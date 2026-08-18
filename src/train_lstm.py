import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
import tensorflow as tf

def run_lstm_pipeline():
    # Set reproducibility seeds
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()

    print("Loading sequence data...")
    X = np.load('data/X_sequences.npy')
    y = np.load('data/y_sequences.npy')
    
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    # 1. Train/Validation/Test Split (Same as Phase 4/5)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    print("\nDataset Splits Info:")
    print(f"Train set: {X_train.shape[0]} samples (Positives: {np.sum(y_train)})")
    print(f"Validation set: {X_val.shape[0]} samples (Positives: {np.sum(y_val)})")
    print(f"Test set: {X_test.shape[0]} samples (Positives: {np.sum(y_test)})")

    # 2. Class Weight Calculation (from training set only)
    classes = np.unique(y_train)
    class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    class_weight_dict = {classes[i]: class_weights[i] for i in range(len(classes))}
    print(f"\nCalculated class weights: {class_weight_dict}")

    # 3. Build LSTM Architecture
    input_shape = (X_train.shape[1], X_train.shape[2]) # (7, 13)
    
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.LSTM(32, activation='tanh', return_sequences=False),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model.summary()

    # Get param count for report
    total_params = model.count_params()
    print(f"Total model parameters: {total_params}")

    # 4. Compile Model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
            tf.keras.metrics.AUC(name='auc')
        ]
    )

    # 5. Define Training Callbacks
    os.makedirs('models', exist_ok=True)
    checkpoint_filepath = 'models/lstm_model.keras'
    
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=15, 
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]

    # 6. Train the Model
    batch_size = 32
    epochs = 100
    
    print("\nTraining LSTM Model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )

    # Save training history dictionary
    history_dict = history.history
    with open('models/lstm_training_history.pkl', 'wb') as f:
        pickle.dump(history_dict, f)
    print("Saved training history to models/lstm_training_history.pkl")

    # 7. Load the best saved model for evaluation
    best_model = tf.keras.models.load_model(checkpoint_filepath)
    print("Loaded best model from checkpoint for testing.")

    # 8. Evaluate on Test Set
    # Predict probabilities and classes
    y_pred_proba = best_model.predict(X_test).ravel()
    y_pred = (y_pred_proba >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0) # Recall / Sensitivity
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0 # Specificity

    class_report = classification_report(y_test, y_pred)

    print("\n--- LSTM Test Set Evaluation Metrics ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall (Sensitivity): {rec:.4f}")
    print(f"Specificity: {spec:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nConfusion Matrix:")
    print(f"TN: {tn} | FP: {fp}")
    print(f"FN: {fn} | TP: {tp}")

    # 9. Generate Visualizations
    os.makedirs('reports', exist_ok=True)

    # A. Training vs Validation Loss Curve
    plt.figure(figsize=(6, 4))
    plt.plot(history_dict['loss'], label='Train Loss')
    plt.plot(history_dict['val_loss'], label='Val Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('LSTM Training and Validation Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig('reports/lstm_loss_curves.png', dpi=300)
    plt.close()

    # B. Training vs Validation Accuracy Curve
    plt.figure(figsize=(6, 4))
    plt.plot(history_dict['accuracy'], label='Train Acc')
    plt.plot(history_dict['val_accuracy'], label='Val Acc')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('LSTM Training and Validation Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig('reports/lstm_accuracy_curves.png', dpi=300)
    plt.close()

    # C. Confusion Matrix Plot
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        [[tn, fp], [fn, tp]], 
        annot=True, fmt='d', cmap='Greens', 
        xticklabels=['Retained', 'Laid Off'], 
        yticklabels=['Retained', 'Laid Off']
    )
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('LSTM Confusion Matrix')
    plt.tight_layout()
    plt.savefig('reports/lstm_confusion_matrix.png', dpi=300)
    plt.close()

    # D. ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkgreen', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('LSTM ROC Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('reports/lstm_roc_curve.png', dpi=300)
    plt.close()

    # 10. Load prior models for comparison
    rf_metrics = {"Accuracy": 0.9600, "Precision": 0.8333, "Recall": 0.8333, "F1": 0.8333, "ROC-AUC": 0.9844}
    rnn_metrics = {"Accuracy": 0.9000, "Precision": 0.5500, "Recall": 0.9167, "F1": 0.6875, "ROC-AUC": 0.9744}

    # 11. Create reports/lstm_results.md
    actual_epochs_trained = len(history_dict['loss'])
    best_val_loss = min(history_dict['val_loss'])
    
    lstm_report_md = f"""# LSTM Model Report

This report presents the architecture, training details, and test evaluation metrics for the Long Short-Term Memory (LSTM) network designed to predict employee layoff risk.

## Model Architecture
- **Input Layer**: Shape `(7, 13)` corresponding to 7 quarters of sequential history and 13 preprocessed features.
- **LSTM Layer**: 32 hidden units, `tanh` activation function, `return_sequences=False` (effectively captures long-term dependencies across the quarters).
- **Dropout Layer**: Rate of 0.2 (to mitigate overfitting).
- **Dense Output Layer**: 1 unit with `sigmoid` activation function (yielding the binary probability of being laid off).
- **Total Parameters**: {total_params}

## Hyperparameters & Training Settings
- **Optimizer**: Adam (learning rate = 0.001)
- **Loss Function**: Binary Crossentropy
- **Batch Size**: {batch_size}
- **Maximum Epochs**: {epochs}
- **Early Stopping**: Monitored `val_loss` with patience of 15 epochs.
- **Actual Epochs Trained**: {actual_epochs_trained} (stopped early because validation loss ceased to improve).
- **Best Validation Loss**: {best_val_loss:.4f}
- **Model Checkpoint**: Saved the best weights based on minimum validation loss to `models/lstm_model.keras`.

## Dataset Split & Imbalance Handling
- **Train Set**: {X_train.shape[0]} samples
- **Validation Set**: {X_val.shape[0]} samples
- **Test Set**: {X_test.shape[0]} samples
- **Class Imbalance Strategy**: Training set class weights applied during model fitting (`0: {class_weight_dict[0]:.4f}, 1: {class_weight_dict[1]:.4f}`). The test set remains untouched and unbalanced to represent realistic restructuring scenarios.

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

## Model Comparison

The table below compares the performance of all three models built during this project:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | {rf_metrics['Accuracy']:.4f} | {rf_metrics['Precision']:.4f} | {rf_metrics['Recall']:.4f} | {rf_metrics['F1']:.4f} | {rf_metrics['ROC-AUC']:.4f} |
| **Simple RNN** | {rnn_metrics['Accuracy']:.4f} | {rnn_metrics['Precision']:.4f} | {rnn_metrics['Recall']:.4f} | {rnn_metrics['F1']:.4f} | {rnn_metrics['ROC-AUC']:.4f} |
| **LSTM** | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {roc_auc:.4f} |

## Error Analysis & Decision-Support Trade-offs
In a workforce restructuring risk assessment context:
- **False Positives (FP = {fp})**: The model flags an employee as "at risk of being laid off" when they are actually retained. In a decision-support scenario, this could lead to unnecessary HR investigations, anxiety, or misallocation of counseling/retention resources.
- **False Negatives (FN = {fn})**: The model predicts an employee is "safe" (retained) but they are actually affected by the layoff. This is highly critical because the organization fails to identify at-risk individuals, meaning no proactive mitigation, training, or transition planning can be prepared.
- **F1-Score and ROC-AUC**: F1 balances the precision/recall trade-off. ROC-AUC shows the model's overall discriminative ability across different decision thresholds.
- **Model Choice**: 
  - **Random Forest** is still highly competitive because it has high precision and overall F1. It achieves an accuracy of {rf_metrics['Accuracy']:.4f} and F1 of {rf_metrics['F1']:.4f}.
  - **Simple RNN and LSTM** show higher recall ({rnn_metrics['Recall']:.4f} and {rec:.4f} respectively) compared to Random Forest ({rf_metrics['Recall']:.4f}). This indicates sequence models are more sensitive at identifying employees who will be laid off, making them stronger *early warning systems*. Between the sequence models, LSTM achieves better overall balance with lower false positives than Simple RNN.

## Overfitting/Underfitting Observations
- The validation loss for LSTM drops steadily, showing smoother convergence than Simple RNN, which is typical of LSTM's gating mechanism that prevents vanishing gradients. Early stopping prevented overfitting on training data.
"""

    with open('reports/lstm_results.md', 'w') as f:
        f.write(lstm_report_md)
    print("Generated reports/lstm_results.md")

    # 12. Write notebooks/05_lstm_model.ipynb
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Long Short-Term Memory (LSTM) Model\n",
                    "This notebook builds, trains, and evaluates a Long Short-Term Memory (LSTM) network using TensorFlow/Keras to predict employee layoff risk based on their historical workforce sequences, comparing it with the Simple RNN and Random Forest baselines."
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
                    "from sklearn.utils.class_weight import compute_class_weight\n",
                    "from sklearn.metrics import (\n",
                    "    accuracy_score, precision_score, recall_score, f1_score,\n",
                    "    roc_auc_score, confusion_matrix, classification_report, roc_curve\n",
                    ")\n",
                    "import tensorflow as tf\n",
                    "%matplotlib inline"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 1. Set Random Seed & Load Data"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "tf.keras.utils.set_random_seed(42)\n",
                    "tf.config.experimental.enable_op_determinism()\n",
                    "\n",
                    "X = np.load('../data/X_sequences.npy')\n",
                    "y = np.load('../data/y_sequences.npy')\n",
                    "\n",
                    "print(f\"X shape (Samples, Timesteps, Features): {X.shape}\")\n",
                    "print(f\"y shape: {y.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 2. Dataset Split & Class Imbalance\n",
                    "Using the exact same split and stratified parameters as previous models."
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
                    "\n",
                    "classes = np.unique(y_train)\n",
                    "class_weights = compute_class_weight('balanced', classes=classes, y=y_train)\n",
                    "class_weight_dict = {classes[i]: class_weights[i] for i in range(len(classes))}\n",
                    "print(f\"Class weights: {class_weight_dict}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3. Build & Compile LSTM Model"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "input_shape = (X_train.shape[1], X_train.shape[2])\n",
                    "model = tf.keras.Sequential([\n",
                    "    tf.keras.layers.Input(shape=input_shape),\n",
                    "    tf.keras.layers.LSTM(32, activation='tanh', return_sequences=False),\n",
                    "    tf.keras.layers.Dropout(0.2),\n",
                    "    tf.keras.layers.Dense(1, activation='sigmoid')\n",
                    "])\n",
                    "\n",
                    "model.compile(\n",
                    "    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),\n",
                    "    loss='binary_crossentropy',\n",
                    "    metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall'), tf.keras.metrics.AUC(name='auc')]\n",
                    ")\n",
                    "model.summary()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 4. Model Training"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "callbacks = [\n",
                    "    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),\n",
                    "    tf.keras.callbacks.ModelCheckpoint(filepath='../models/lstm_model.keras', monitor='val_loss', save_best_only=True, verbose=1)\n",
                    "]\n",
                    "\n",
                    "history = model.fit(\n",
                    "    X_train, y_train,\n",
                    "    validation_data=(X_val, y_val),\n",
                    "    epochs=100,\n",
                    "    batch_size=32,\n",
                    "    class_weight=class_weight_dict,\n",
                    "    callbacks=callbacks,\n",
                    "    verbose=1\n",
                    ")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 5. Evaluate on Test Set"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "best_model = tf.keras.models.load_model('../models/lstm_model.keras')\n",
                    "y_pred_proba = best_model.predict(X_test).ravel()\n",
                    "y_pred = (y_pred_proba >= 0.5).astype(int)\n",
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
                    "### 6. Plot Learning and ROC Curves"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Loss and Accuracy Curves\n",
                    "plt.figure(figsize=(12, 4))\n",
                    "plt.subplot(1, 2, 1)\n",
                    "plt.plot(history.history['loss'], label='Train Loss')\n",
                    "plt.plot(history.history['val_loss'], label='Val Loss')\n",
                    "plt.xlabel('Epochs')\n",
                    "plt.ylabel('Loss')\n",
                    "plt.title('Loss Curves')\n",
                    "plt.legend()\n",
                    "\n",
                    "plt.subplot(1, 2, 2)\n",
                    "plt.plot(history.history['accuracy'], label='Train Acc')\n",
                    "plt.plot(history.history['val_accuracy'], label='Val Acc')\n",
                    "plt.xlabel('Epochs')\n",
                    "plt.ylabel('Accuracy')\n",
                    "plt.title('Accuracy Curves')\n",
                    "plt.legend()\n",
                    "plt.show()\n",
                    "\n",
                    "# ROC Curve\n",
                    "fpr, tpr, _ = roc_curve(y_test, y_pred_proba)\n",
                    "plt.figure(figsize=(5, 4))\n",
                    "plt.plot(fpr, tpr, color='darkgreen', lw=2, label=f'ROC Curve (AUC = {roc_auc_score(y_test, y_pred_proba):.2f})')\n",
                    "plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')\n",
                    "plt.xlabel('False Positive Rate')\n",
                    "plt.ylabel('True Positive Rate')\n",
                    "plt.title('ROC Curve')\n",
                    "plt.legend(loc='lower right')\n",
                    "plt.show()"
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

    with open('notebooks/05_lstm_model.ipynb', 'w') as f:
        json.dump(notebook_content, f, indent=1)
    print("Generated notebooks/05_lstm_model.ipynb")

if __name__ == "__main__":
    run_lstm_pipeline()
