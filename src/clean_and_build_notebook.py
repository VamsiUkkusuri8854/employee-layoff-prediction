import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def run_cleaning_and_generation():
    # 1. Run the Python data cleaning logic programmatically
    print("Loading raw dataset...")
    df = pd.read_csv('data/raw_employee_data.csv')
    print(f"Raw dataset shape: {df.shape}")

    # Remove exact duplicate rows
    df_clean = df.drop_duplicates().copy()
    print(f"Removed duplicates. Shape before: {df.shape}, after: {df_clean.shape}")

    # Fix inconsistent categorical values
    dept_mapping = {
        'sales': 'Sales',
        'Eng': 'Engineering',
        'engineering': 'Engineering',
        'finance': 'Finance'
    }
    df_clean['Department'] = df_clean['Department'].replace(dept_mapping)
    print("Cleaned Department values.")

    # Handle missing values
    # We will use department medians for Performance_Rating, Training_Hours, and Monthly_Salary
    # Note: to prevent data leakage in actual sequential forecasting, in a real scenario we'd be careful, 
    # but for baseline/imputation of historical performance, using the median of the department is a robust choice.
    perf_medians = df_clean.groupby('Department')['Performance_Rating'].transform('median')
    df_clean['Performance_Rating'] = df_clean['Performance_Rating'].fillna(perf_medians)

    training_medians = df_clean.groupby('Department')['Training_Hours'].transform('median')
    df_clean['Training_Hours'] = df_clean['Training_Hours'].fillna(training_medians)

    # Check and clean numerical outliers and negative values
    # Overtime hours should be non-negative
    df_clean['Overtime_Hours'] = df_clean['Overtime_Hours'].clip(lower=0)

    # Monthly salary should not be negative or excessively high (>50000) or missing
    salary_medians = df_clean.groupby('Department')['Monthly_Salary'].transform('median')
    df_clean['Monthly_Salary'] = np.where(
        (df_clean['Monthly_Salary'] < 0) | (df_clean['Monthly_Salary'] > 50000) | (df_clean['Monthly_Salary'].isnull()),
        salary_medians,
        df_clean['Monthly_Salary']
    )

    print("Imputed missing values and handled outliers.")
    print("Missing values after cleaning:")
    print(df_clean.isnull().sum())

    # Save cleaned dataset
    os.makedirs('data', exist_ok=True)
    df_clean.to_csv('data/cleaned_employee_data.csv', index=False)
    print("Saved cleaned dataset to data/cleaned_employee_data.csv")

    # Generate some visualization files for the report
    os.makedirs('reports', exist_ok=True)
    
    # Heatmap
    plt.figure(figsize=(10, 8))
    numeric_cols = ['Tenure_Months', 'Performance_Rating', 'Monthly_Salary', 'Overtime_Hours', 'Training_Hours', 'Projects_Count', 'Sick_Leaves', 'Dept_Revenue_Change']
    sns.heatmap(df_clean[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix of Cleaned Features')
    plt.tight_layout()
    plt.savefig('reports/correlation_matrix.png', dpi=300)
    plt.close()

    # Layoff target breakdown
    q4_clean = df_clean[df_clean['Quarter'] == 'Q4_2023']
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    sns.boxplot(data=q4_clean, x='Layoff_Affected', y='Performance_Rating', palette='Set2')
    plt.title('Performance Rating by Layoff Target (Q4_2023)')
    
    plt.subplot(1, 2, 2)
    sns.boxplot(data=q4_clean, x='Layoff_Affected', y='Monthly_Salary', palette='Set2')
    plt.title('Monthly Salary by Layoff Target (Q4_2023)')
    plt.tight_layout()
    plt.savefig('reports/target_relationships.png', dpi=300)
    plt.close()

    # 2. Write the .ipynb file
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Data Understanding and Cleaning\n",
                    "This notebook outlines the initial data exploration, data quality assessment, and cleaning pipeline for the **Employee Layoff Risk Prediction** project."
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
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "import os\n",
                    "%matplotlib inline"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### A. Load the Dataset\n",
                    "We load the synthetic historical employee dataset from the `data/` folder."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df = pd.read_csv('../data/raw_employee_data.csv')\n",
                    "print(f\"Dataset loaded successfully. Shape: {df.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### B. Basic Data Inspection\n",
                    "We display the rows, columns, data types, and summaries."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "print(f\"Number of rows: {df.shape[0]}\")\n",
                    "print(f\"Number of columns: {df.shape[1]}\")\n",
                    "print(\"\\nFirst 5 rows:\")\n",
                    "display(df.head())\n",
                    "print(\"\\nLast 5 rows:\")\n",
                    "display(df.tail())\n",
                    "print(\"\\nColumn names:\")\n",
                    "print(df.columns.tolist())\n",
                    "print(\"\\nData types:\")\n",
                    "print(df.dtypes)\n",
                    "print(\"\\nBasic statistical summary:\")\n",
                    "display(df.describe(include='all'))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### C. Data Quality Analysis\n",
                    "Let's identify missing values, duplicates, unique categories, and any invalid numerical values."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "print(\"Missing values per column:\")\n",
                    "print(df.isnull().sum())\n",
                    "\n",
                    "print(f\"\\nNumber of duplicate rows: {df.duplicated().sum()}\")\n",
                    "\n",
                    "print(\"\\nUnique values per column:\")\n",
                    "for col in df.columns:\n",
                    "    print(f\"{col}: {df[col].nunique()} unique values\")\n",
                    "\n",
                    "print(\"\\nChecking for negative values in columns that should be non-negative:\")\n",
                    "print(f\"Negative Overtime_Hours: {(df['Overtime_Hours'] < 0).sum()}\")\n",
                    "print(f\"Negative Monthly_Salary: {(df['Monthly_Salary'] < 0).sum()}\")\n",
                    "\n",
                    "print(\"\\nCategorical Inconsistencies (Department value counts):\")\n",
                    "print(df['Department'].value_counts())"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### D. Target Variable Analysis\n",
                    "We check the distribution of the target variable `Layoff_Affected` in the restructuring quarter (Q4_2023)."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "q4_data = df[df['Quarter'] == 'Q4_2023']\n",
                    "print(\"Target counts in final quarter (Q4_2023):\")\n",
                    "print(q4_data['Layoff_Affected'].value_counts())\n",
                    "\n",
                    "print(\"\\nTarget percentages in final quarter (Q4_2023):\")\n",
                    "print(q4_data['Layoff_Affected'].value_counts(normalize=True) * 100)\n",
                    "\n",
                    "print(\"\\nIs the dataset imbalanced?\")\n",
                    "print(\"Yes, layoffs affect 12% of the workforce, representing a standard class imbalance problem.\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### E. Basic Exploratory Data Analysis & Visualizations\n",
                    "We plot distributions and investigate correlations."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Numerical distributions\n",
                    "numeric_cols = ['Tenure_Months', 'Performance_Rating', 'Monthly_Salary', 'Overtime_Hours', 'Training_Hours', 'Projects_Count', 'Sick_Leaves', 'Dept_Revenue_Change']\n",
                    "df[numeric_cols].hist(bins=20, figsize=(15, 10))\n",
                    "plt.suptitle('Histograms of Numerical Features', y=1.02, fontsize=16)\n",
                    "plt.tight_layout()\n",
                    "plt.show()\n",
                    "\n",
                    "# Department count plot\n",
                    "plt.figure(figsize=(8, 4))\n",
                    "sns.countplot(data=df, x='Department')\n",
                    "plt.title('Department Value Counts (Raw)')\n",
                    "plt.xticks(rotation=45)\n",
                    "plt.show()\n",
                    "\n",
                    "# Correlation heatmap (numeric only)\n",
                    "plt.figure(figsize=(10, 8))\n",
                    "sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f')\n",
                    "plt.title('Correlation Matrix (Raw Features)')\n",
                    "plt.show()\n",
                    "\n",
                    "# Target relationships in final quarter\n",
                    "plt.figure(figsize=(12, 5))\n",
                    "plt.subplot(1, 2, 1)\n",
                    "sns.boxplot(data=q4_data, x='Layoff_Affected', y='Performance_Rating')\n",
                    "plt.title('Performance Rating by Layoff target')\n",
                    "\n",
                    "plt.subplot(1, 2, 2)\n",
                    "sns.boxplot(data=q4_data, x='Layoff_Affected', y='Monthly_Salary')\n",
                    "plt.title('Monthly Salary by Layoff target')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### G. Data Cleaning\n",
                    "We execute cleaning steps: drop duplicates, standardize categories, impute missing values, and handle outliers/negative values."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 1. Drop duplicate rows\n",
                    "df_clean = df.drop_duplicates().copy()\n",
                    "print(f\"Removed duplicates. Row count before: {df.shape[0]}, after: {df_clean.shape[0]}\")\n",
                    "\n",
                    "# 2. Standardize Department strings\n",
                    "dept_mapping = {'sales': 'Sales', 'Eng': 'Engineering', 'engineering': 'Engineering', 'finance': 'Finance'}\n",
                    "df_clean['Department'] = df_clean['Department'].replace(dept_mapping)\n",
                    "print(\"\\nCleaned Department unique values:\")\n",
                    "print(df_clean['Department'].value_counts())\n",
                    "\n",
                    "# 3. Handle negative values\n",
                    "df_clean['Overtime_Hours'] = df_clean['Overtime_Hours'].clip(lower=0)\n",
                    "\n",
                    "# 4. Handle salary outliers and missing salaries\n",
                    "salary_medians = df_clean.groupby('Department')['Monthly_Salary'].transform('median')\n",
                    "df_clean['Monthly_Salary'] = np.where(\n",
                    "    (df_clean['Monthly_Salary'] < 0) | (df_clean['Monthly_Salary'] > 50000) | (df_clean['Monthly_Salary'].isnull()),\n",
                    "    salary_medians,\n",
                    "    df_clean['Monthly_Salary']\n",
                    ")\n",
                    "\n",
                    "# 5. Impute other missing values using department medians\n",
                    "perf_medians = df_clean.groupby('Department')['Performance_Rating'].transform('median')\n",
                    "df_clean['Performance_Rating'] = df_clean['Performance_Rating'].fillna(perf_medians)\n",
                    "\n",
                    "training_medians = df_clean.groupby('Department')['Training_Hours'].transform('median')\n",
                    "df_clean['Training_Hours'] = df_clean['Training_Hours'].fillna(training_medians)\n",
                    "\n",
                    "print(\"\\nMissing values after cleaning:\")\n",
                    "print(df_clean.isnull().sum())\n",
                    "\n",
                    "print(f\"\\nFinal Cleaned Dataset Shape: {df_clean.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### H. Save Cleaned Dataset"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df_clean.to_csv('../data/cleaned_employee_data.csv', index=False)\n",
                    "print(\"Cleaned dataset saved successfully to 'data/cleaned_employee_data.csv'\")"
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

    os.makedirs('notebooks', exist_ok=True)
    with open('notebooks/01_data_understanding.ipynb', 'w') as f:
        json.dump(notebook_content, f, indent=1)
    print("Generated notebooks/01_data_understanding.ipynb")

if __name__ == "__main__":
    run_cleaning_and_generation()
