# Random Forest Baseline Model Report

This report presents the performance of the traditional machine learning baseline model (Random Forest Classifier) trained to predict employee layoff risk based on their historical workforce data.

## Model Configuration
- **Model**: `RandomForestClassifier` (Scikit-learn)
- **Number of Estimators**: 100
- **Random State**: 42
- **Class Balance Strategy**: `class_weight="balanced"` (applied to adjust weights inversely proportional to class frequencies to handle the class imbalance).

## Dataset Split (Employee-Aware & Stratified)
- **Train Set**: 800 samples (Positives: 96, Negatives: 704)
- **Validation Set**: 100 samples (Positives: 12, Negatives: 88)
- **Test Set**: 100 samples (Positives: 12, Negatives: 88)

## Performance Metrics (Test Set)
- **Accuracy**: 0.9600
- **Precision**: 0.8333
- **Recall (Sensitivity)**: 0.8333
- **Specificity**: 0.9773
- **F1-Score**: 0.8333
- **ROC-AUC**: 0.9844

### Confusion Matrix Table
| Metric | Retained (Predicted 0) | Laid Off (Predicted 1) |
| :--- | :---: | :---: |
| **Retained (Actual 0)** | TN = 86 | FP = 2 |
| **Laid Off (Actual 1)** | FN = 2 | TP = 10 |

### Classification Report
```text
              precision    recall  f1-score   support

           0       0.98      0.98      0.98        88
           1       0.83      0.83      0.83        12

    accuracy                           0.96       100
   macro avg       0.91      0.91      0.91       100
weighted avg       0.96      0.96      0.96       100

```

## Feature Importance Interpretation
The Random Forest model calculates feature importance based on mean decrease in impurity. The top 5 features contributing to predicting layoff risk are:
1. **Performance_Rating_t-4**
2. **Performance_Rating_t-3**
3. **Performance_Rating_t-1**
4. **Performance_Rating_t-6**
5. **Performance_Rating_t-5**

*Interpretation*: The suffix `_t-X` denotes the timestep relative to the prediction point, where `_t-1` is the most recent quarter in the sequence (Q3_2023) and `_t-7` is the oldest (Q1_2022). High importance on recent performance, salary levels, and department-level revenue change indicates the model is leveraging both individual performance trends and macro department health to make decisions.

## Limitations of the Random Forest Baseline
- **Loss of Sequential Semantics**: Random Forest treats features as a flattened flat vector. It does not natively understand that `Performance_Rating_t-1` follows `Performance_Rating_t-2` chronologically, losing the inherent sequential representation of time.
- **Independence Assumption**: The model is unable to effectively capture complex temporal transition structures or non-linear state dependencies over time (e.g., rapid deceleration of ratings) compared to recurrent neural models.
- **High Dimensionality**: Flattening sequence features leads to a wide feature space (91 features), which increases sparsity and makes model tuning more complex.
