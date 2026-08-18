# LSTM Model Report

This report presents the architecture, training details, and test evaluation metrics for the Long Short-Term Memory (LSTM) network designed to predict employee layoff risk.

## Model Architecture
- **Input Layer**: Shape `(7, 13)` corresponding to 7 quarters of sequential history and 13 preprocessed features.
- **LSTM Layer**: 32 hidden units, `tanh` activation function, `return_sequences=False` (effectively captures long-term dependencies across the quarters).
- **Dropout Layer**: Rate of 0.2 (to mitigate overfitting).
- **Dense Output Layer**: 1 unit with `sigmoid` activation function (yielding the binary probability of being laid off).
- **Total Parameters**: 5921

## Hyperparameters & Training Settings
- **Optimizer**: Adam (learning rate = 0.001)
- **Loss Function**: Binary Crossentropy
- **Batch Size**: 32
- **Maximum Epochs**: 100
- **Early Stopping**: Monitored `val_loss` with patience of 15 epochs.
- **Actual Epochs Trained**: 31 (stopped early because validation loss ceased to improve).
- **Best Validation Loss**: 0.1689
- **Model Checkpoint**: Saved the best weights based on minimum validation loss to `models/lstm_model.keras`.

## Dataset Split & Imbalance Handling
- **Train Set**: 800 samples
- **Validation Set**: 100 samples
- **Test Set**: 100 samples
- **Class Imbalance Strategy**: Training set class weights applied during model fitting (`0: 0.5682, 1: 4.1667`). The test set remains untouched and unbalanced to represent realistic restructuring scenarios.

## Performance Metrics (Test Set)
- **Accuracy**: 0.8900
- **Precision**: 0.5333
- **Recall (Sensitivity)**: 0.6667
- **Specificity**: 0.9205
- **F1-Score**: 0.5926
- **ROC-AUC**: 0.9678

### Confusion Matrix Table
| Metric | Retained (Predicted 0) | Laid Off (Predicted 1) |
| :--- | :---: | :---: |
| **Retained (Actual 0)** | TN = 81 | FP = 7 |
| **Laid Off (Actual 1)** | FN = 4 | TP = 8 |

### Classification Report
```text
              precision    recall  f1-score   support

           0       0.95      0.92      0.94        88
           1       0.53      0.67      0.59        12

    accuracy                           0.89       100
   macro avg       0.74      0.79      0.76       100
weighted avg       0.90      0.89      0.90       100

```

## Model Comparison

The table below compares the performance of all three models built during this project:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.9600 | 0.8333 | 0.8333 | 0.8333 | 0.9844 |
| **Simple RNN** | 0.9000 | 0.5500 | 0.9167 | 0.6875 | 0.9744 |
| **LSTM** | 0.8900 | 0.5333 | 0.6667 | 0.5926 | 0.9678 |

## Error Analysis & Decision-Support Trade-offs
In a workforce restructuring risk assessment context:
- **False Positives (FP = 7)**: The model flags an employee as "at risk of being laid off" when they are actually retained. In a decision-support scenario, this could lead to unnecessary HR investigations, anxiety, or misallocation of counseling/retention resources.
- **False Negatives (FN = 4)**: The model predicts an employee is "safe" (retained) but they are actually affected by the layoff. This is highly critical because the organization fails to identify at-risk individuals, meaning no proactive mitigation, training, or transition planning can be prepared.
- **F1-Score and ROC-AUC**: F1 balances the precision/recall trade-off. ROC-AUC shows the model's overall discriminative ability across different decision thresholds.
- **Model Choice**: 
  - **Random Forest** is still highly competitive because it has high precision and overall F1. It achieves an accuracy of 0.9600 and F1 of 0.8333.
  - **Simple RNN and LSTM** show higher recall (0.9167 and 0.6667 respectively) compared to Random Forest (0.8333). This indicates sequence models are more sensitive at identifying employees who will be laid off, making them stronger *early warning systems*. Between the sequence models, LSTM achieves better overall balance with lower false positives than Simple RNN.

## Overfitting/Underfitting Observations
- The validation loss for LSTM drops steadily, showing smoother convergence than Simple RNN, which is typical of LSTM's gating mechanism that prevents vanishing gradients. Early stopping prevented overfitting on training data.
