# Data Dictionary

This document describes the columns in the cleaned employee dataset (`data/cleaned_employee_data.csv`) used for predicting employee layoff risk.

| Column Name | Description | Data Type | Example Value | Role | Temporal / Historical |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Employee_ID** | Unique identifier for each employee | String (Categorical) | `"EMP0001"` | ID / Index | No (Constant per employee) |
| **Quarter** | Fiscal quarter for the observation record | String (Temporal Index) | `"Q1_2022"` | Time Index | Yes (Sequence step indicator, 8 quarters total: Q1_2022 to Q4_2023) |
| **Department** | The department where the employee works | String (Categorical) | `"Engineering"` | Input Feature | No (Assumed stable per employee) |
| **Tenure_Months** | Cumulative months of employment at the organization | Integer | `24` | Input Feature | Yes (Increases by 3 months each quarter) |
| **Performance_Rating** | Quarterly performance appraisal score (range: 1.0 to 5.0) | Float | `3.85` | Input Feature | Yes (Evaluated and changes quarterly) |
| **Monthly_Salary** | Employee's monthly gross salary in USD | Float | `8250.00` | Input Feature | Yes (Can change due to promotions or adjustments) |
| **Overtime_Hours** | Total hours of overtime worked in that quarter | Float | `18.5` | Input Feature | Yes (Changes quarterly) |
| **Training_Hours** | Total hours spent on professional training in that quarter | Float | `12.0` | Input Feature | Yes (Changes quarterly) |
| **Projects_Count** | Number of active projects assigned during the quarter | Integer | `3` | Input Feature | Yes (Changes quarterly) |
| **Sick_Leaves** | Number of sick leave days taken in the quarter | Integer | `2` | Input Feature | Yes (Changes quarterly) |
| **Dept_Revenue_Change** | Percentage change in department revenue for the quarter (macro/dept indicator) | Float | `-4.5` | Input Feature | Yes (Changes quarterly, reflects department economic health) |
| **Layoff_Affected** | Binary flag indicating if the employee was laid off in the restructuring event (Q4_2023) | Integer (Binary: 0 or 1) | `1` | **Target Variable** | No (Target represents the final outcome at Q4_2023; set to 0 for Q1_2022 to Q3_2023) |
