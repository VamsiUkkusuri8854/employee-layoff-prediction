import os
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def perform_feature_engineering():
    print("Loading cleaned dataset...")
    df = pd.read_csv('data/cleaned_employee_data.csv')
    print(f"Loaded dataset shape: {df.shape}")

    # 1. Define feature classifications
    id_cols = ['Employee_ID', 'Quarter']
    categorical_cols = ['Department']
    numerical_cols = [
        'Tenure_Months', 'Performance_Rating', 'Monthly_Salary', 
        'Overtime_Hours', 'Training_Hours', 'Projects_Count', 
        'Sick_Leaves', 'Dept_Revenue_Change'
    ]
    target_col = 'Layoff_Affected'

    # 2. One-Hot Encoding for categorical features
    print("Performing One-Hot Encoding on categorical features...")
    df_encoded = pd.get_dummies(df, columns=categorical_cols, dtype=float)
    
    # Get list of new encoded columns
    encoded_cols = [col for col in df_encoded.columns if col.startswith('Department_')]
    print(f"Encoded columns: {encoded_cols}")

    # 3. Scaling numerical features
    print("Scaling numerical features...")
    scaler = StandardScaler()
    df_encoded[numerical_cols] = scaler.fit_transform(df_encoded[numerical_cols])

    # 4. Exclude columns not used for prediction (unique identifiers, target)
    feature_cols = numerical_cols + encoded_cols
    print(f"Number of features to be used in sequences: {len(feature_cols)}")
    print(f"Features: {feature_cols}")

    # 5. Create employee historical sequences
    # Sequence Length = 7 (Q1_2022 to Q3_2023)
    # Target = Q4_2023 Layoff_Affected
    print("Generating sequences...")
    X_list = []
    y_list = []
    
    # Get list of unique employees
    employees = df_encoded['Employee_ID'].unique()
    
    # Sort the quarter order to ensure proper sequence alignment
    quarter_order = ['Q1_2022', 'Q2_2022', 'Q3_2022', 'Q4_2022', 'Q1_2023', 'Q2_2023', 'Q3_2023', 'Q4_2023']
    
    for emp_id in employees:
        emp_df = df_encoded[df_encoded['Employee_ID'] == emp_id].copy()
        
        # Sort by the predefined quarter order
        emp_df['Quarter'] = pd.Categorical(emp_df['Quarter'], categories=quarter_order, ordered=True)
        emp_df = emp_df.sort_values('Quarter')
        
        # Check that we have exactly 8 records for the employee
        if len(emp_df) != 8:
            print(f"Warning: Employee {emp_id} has {len(emp_df)} records instead of 8.")
            continue
            
        # Input features for first 7 quarters (Q1_2022 to Q3_2023)
        x_seq = emp_df.iloc[:7][feature_cols].values
        
        # Target is the Layoff_Affected status at Q4_2023 (index 7)
        y_val = emp_df.iloc[7][target_col]
        
        X_list.append(x_seq)
        y_list.append(y_val)
        
    X_sequences = np.array(X_list)
    y_sequences = np.array(y_list)

    print("\nSequence Generation Verification:")
    print(f"X_sequences shape: {X_sequences.shape}")
    print(f"y_sequences shape: {y_sequences.shape}")
    print(f"Number of samples (employees): {X_sequences.shape[0]}")
    print(f"Sequence length (quarters): {X_sequences.shape[1]}")
    print(f"Number of features per timestep: {X_sequences.shape[2]}")

    # 6. Save sequences to data folder
    os.makedirs('data', exist_ok=True)
    np.save('data/X_sequences.npy', X_sequences)
    np.save('data/y_sequences.npy', y_sequences)
    print("Saved sequences to data/X_sequences.npy and data/y_sequences.npy")

    # 7. Write the 02_feature_engineering.ipynb notebook file
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Feature Engineering & Sequence Generation\n",
                    "This notebook implements the feature scaling, categorical encoding, feature selection, and temporal sequence generation required for training RNN and LSTM models."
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
                    "from sklearn.preprocessing import StandardScaler\n",
                    "import os"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 1. Load Cleaned Dataset"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df = pd.read_csv('../data/cleaned_employee_data.csv')\n",
                    "print(f\"Cleaned dataset loaded. Shape: {df.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 2. Feature Classification\n",
                    "- **Unique Identifiers**: `Employee_ID`, `Quarter` (used for grouping and sequencing, not for model training).\n",
                    "- **Categorical Features**: `Department` (requires encoding).\n",
                    "- **Numerical Features**: `Tenure_Months`, `Performance_Rating`, `Monthly_Salary`, `Overtime_Hours`, `Training_Hours`, `Projects_Count`, `Sick_Leaves`, `Dept_Revenue_Change` (require scaling).\n",
                    "- **Target Variable**: `Layoff_Affected` (only evaluated in the final quarter)."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3. One-Hot Encoding (Categorical Features)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df_encoded = pd.get_dummies(df, columns=['Department'], dtype=float)\n",
                    "encoded_cols = [col for col in df_encoded.columns if col.startswith('Department_')]\n",
                    "print(f\"One-hot encoded columns: {encoded_cols}\")\n",
                    "display(df_encoded.head())"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 4. Standard Scaling (Numerical Features)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "numerical_cols = [\n",
                    "    'Tenure_Months', 'Performance_Rating', 'Monthly_Salary', \n",
                    "    'Overtime_Hours', 'Training_Hours', 'Projects_Count', \n",
                    "    'Sick_Leaves', 'Dept_Revenue_Change'\n",
                    "]\n",
                    "scaler = StandardScaler()\n",
                    "df_encoded[numerical_cols] = scaler.fit_transform(df_encoded[numerical_cols])\n",
                    "print(\"Numerical features scaled using StandardScaler.\")\n",
                    "display(df_encoded[numerical_cols].describe())"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 5. Sequence Generation\n",
                    "To prepare inputs for the RNN and LSTM, we group rows by `Employee_ID`, sort them chronologically by `Quarter`, extract the first 7 quarters as inputs, and use the 8th quarter's `Layoff_Affected` status as the target label. This avoids data leakage by predicting the next quarter's layoff risk."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "feature_cols = numerical_cols + encoded_cols\n",
                    "target_col = 'Layoff_Affected'\n",
                    "\n",
                    "X_list = []\n",
                    "y_list = []\n",
                    "employees = df_encoded['Employee_ID'].unique()\n",
                    "quarter_order = ['Q1_2022', 'Q2_2022', 'Q3_2022', 'Q4_2022', 'Q1_2023', 'Q2_2023', 'Q3_2023', 'Q4_2023']\n",
                    "\n",
                    "for emp_id in employees:\n",
                    "    emp_df = df_encoded[df_encoded['Employee_ID'] == emp_id].copy()\n",
                    "    emp_df['Quarter'] = pd.Categorical(emp_df['Quarter'], categories=quarter_order, ordered=True)\n",
                    "    emp_df = emp_df.sort_values('Quarter')\n",
                    "    \n",
                    "    # Extract Q1_2022 to Q3_2023 as input sequence (Length = 7)\n",
                    "    x_seq = emp_df.iloc[:7][feature_cols].values\n",
                    "    \n",
                    "    # Target is Q4_2023 Layoff_Affected status\n",
                    "    y_val = emp_df.iloc[7][target_col]\n",
                    "    \n",
                    "    X_list.append(x_seq)\n",
                    "    y_list.append(y_val)\n",
                    "\n",
                    "X_sequences = np.array(X_list)\n",
                    "y_sequences = np.array(y_list)\n",
                    "\n",
                    "print(\"Sequences generated successfully.\")\n",
                    "print(f\"X_sequences shape (Samples, Sequence Length, Features): {X_sequences.shape}\")\n",
                    "print(f\"y_sequences shape: {y_sequences.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 6. Save Processed Files"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "os.makedirs('../data', exist_ok=True)\n",
                    "np.save('../data/X_sequences.npy', X_sequences)\n",
                    "np.save('../data/y_sequences.npy', y_sequences)\n",
                    "print(\"Sequences saved to '../data/X_sequences.npy' and '../data/y_sequences.npy'\")"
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
    with open('notebooks/02_feature_engineering.ipynb', 'w') as f:
        json.dump(notebook_content, f, indent=1)
    print("Generated notebooks/02_feature_engineering.ipynb")

if __name__ == "__main__":
    perform_feature_engineering()
