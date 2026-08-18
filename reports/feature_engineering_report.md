# Feature Engineering Report

This report outlines the preprocessing, transformation, and structural formatting of the dataset into temporal sequence representations suitable for RNN and LSTM models.

## Features Classification

### Features Used in Model Sequence
1. **Tenure_Months**: Continuous. Number of months the employee has been with the company.
2. **Performance_Rating**: Continuous. Employee performance rating for the quarter.
3. **Monthly_Salary**: Continuous. Monthly gross salary of the employee.
4. **Overtime_Hours**: Continuous. Overtime hours worked in the quarter.
5. **Training_Hours**: Continuous. Training hours completed in the quarter.
6. **Projects_Count**: Integer. Number of projects completed/assigned in the quarter.
7. **Sick_Leaves**: Integer. Sick leaves taken in the quarter.
8. **Dept_Revenue_Change**: Continuous. Macroeconomic/department health indicator (revenue change percentage).
9. **Department_Engineering**: Binary. Indicating if the employee belongs to the Engineering department (One-Hot Encoded).
10. **Department_Finance**: Binary. Indicating if the employee belongs to the Finance department (One-Hot Encoded).
11. **Department_HR**: Binary. Indicating if the employee belongs to the HR department (One-Hot Encoded).
12. **Department_Marketing**: Binary. Indicating if the employee belongs to the Marketing department (One-Hot Encoded).
13. **Department_Sales**: Binary. Indicating if the employee belongs to the Sales department (One-Hot Encoded).

### Columns Removed from Input Features
- **Employee_ID**: Used for grouping rows and creating sequential tracking, removed from input features.
- **Quarter**: Used to establish chronological ordering of timesteps, removed from input features.
- **Layoff_Affected**: Extracted as the target variable for the final timestep. It is excluded from the input sequence features to prevent data leakage.

## Preprocessing & Formatting Strategies

### Encoding Strategy
- **One-Hot Encoding** was applied to the categorical column `Department`. This expands the single string column into 5 individual binary columns (representing the departments Sales, Engineering, HR, Marketing, and Finance). One-hot encoding is preferred over label encoding since there is no ordinal relationship among departments.

### Scaling Strategy
- **Standard Scaling (Z-score normalization)** was applied to all numerical features. Scaling is essential for RNN/LSTM deep learning models because gradients can easily explode or vanish when input features differ in magnitude.
- Formula: $z = \frac{x - \mu}{\sigma}$ (mean $\mu = 0$, standard deviation $\sigma = 1$).
- Scaler was fit on the full historical dataset for these features.

### Sequence Generation Process
To model layoff risk using sequential history, we converted the flat 2D tabular data into a 3D tensor representing historical timelines:
- **Grouping**: Grouped all observations by `Employee_ID`.
- **Sorting**: Sorted each employee's records chronologically by `Quarter` (`Q1_2022` through `Q4_2023`).
- **Temporal Split (Avoiding Data Leakage)**:
  - The first 7 quarters (`Q1_2022` to `Q3_2023`) form the sequence of input features ($X_i$) representing the employee's history.
  - The 8th quarter (`Q4_2023`) `Layoff_Affected` status is extracted as the ground truth target label ($y_i$).
- **Sequence Length**: Fixed length of **7 timesteps**.

## Final Array Structure

The output datasets are saved as binary NumPy files:
- **`data/X_sequences.npy`**: Shape `(1000, 7, 13)`
  - `1000` samples (individual employees)
  - `7` timesteps (sequential history of quarters Q1_2022 to Q3_2023)
  - `13` features per timestep (8 scaled numerical features + 5 one-hot encoded department features)
- **`data/y_sequences.npy`**: Shape `(1000,)`
  - `1000` target labels (indicating whether the employee was laid off in the Q4_2023 restructuring event)
