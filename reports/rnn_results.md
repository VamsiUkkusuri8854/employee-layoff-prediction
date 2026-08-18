# Simple RNN Model Report

This report presents the architecture, training details, and test evaluation metrics for the Simple Recurrent Neural Network (RNN) model designed to predict employee layoff risk.

## Model Architecture
- **Input Layer**: Shape `(7, 13)` corresponding to 7 quarters of sequential history and 13 preprocessed features.
- **SimpleRNN Layer**: 32 hidden units, `tanh` activation function, `return_sequences=False` (aggregates the sequence history into a single 32-dimensional vector at the final timestep).
- **Dropout Layer**: Rate of 0.2 (to mitigate overfitting).
- **Dense Output Layer**: 1 unit with `sigmoid` activation function (yielding the binary probability of being laid off).
- **Total Parameters**: 1505

## Hyperparameters & Training Settings
- **Optimizer**: Adam (learning rate = 0.001)
- **Loss Function**: Binary Crossentropy
- **Batch Size**: 32
- **Maximum Epochs**: 100
- **Early Stopping**: Monitored `val_loss` with patience of 15 epochs.
- **Actual Epochs Trained**: 23 (stopped early because validation loss ceased to improve).
- **Best Validation Loss**: 0.1572
- **Model Checkpoint**: Saved the best weights based on minimum validation loss to `models/rnn_model.keras`.

## Dataset Split & Imbalance Handling
- **Train Set**: 800 samples
- **Validation Set**: 100 samples
- **Test Set**: 100 samples
- **Class Imbalance Strategy**: Training set class weights applied during model fitting (`0: 0.5682, 1: 4.1667`). The test set remains untouched and unbalanced to represent realistic restructuring scenarios.

## Performance Metrics (Test Set)
- **Accuracy**: 0.9000
- **Precision**: 0.5500
- **Recall (Sensitivity)**: 0.9167
- **Specificity**: 0.8977
- **F1-Score**: 0.6875
- **ROC-AUC**: 0.9744

### Confusion Matrix Table
| Metric | Retained (Predicted 0) | Laid Off (Predicted 1) |
| :--- | :---: | :---: |
| **Retained (Actual 0)** | TN = 79 | FP = 9 |
| **Laid Off (Actual 1)** | FN = 1 | TP = 11 |

### Classification Report
```text
              precision    recall  f1-score   support

           0       0.99      0.90      0.94        88
           1       0.55      0.92      0.69        12

    accuracy                           0.90       100
   macro avg       0.77      0.91      0.81       100
weighted avg       0.94      0.90      0.91       100

```

## Model Comparison

The table below compares the performance of the Simple RNN with the baseline Random Forest model:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.9600 | 0.8333 | 0.8333 | 0.8333 | 0.9844 |
| **Simple RNN** | 0.9000 | 0.5500 | 0.9167 | 0.6875 | 0.9744 |

## Limitations of Simple RNN
- **Vanishing/Exploding Gradients**: Simple RNNs struggle to learn long-term dependencies because gradients diminish exponentially as sequence length increases. Although our sequence length is short (7 timesteps), this remains a theoretical limit.
- **Sequential Recurrence Bottleneck**: Recurrent steps cannot be parallelized, leading to slower training times on larger sequence datasets.
- **Unstable Validation Performance**: Simple RNN validation loss curves can be noisy and sensitive to hyperparameter choices.
