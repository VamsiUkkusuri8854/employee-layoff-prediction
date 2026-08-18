import numpy as np
import pandas as pd
import os

def generate_synthetic_dataset():
    np.random.seed(42)
    num_employees = 1000
    quarters = ['Q1_2022', 'Q2_2022', 'Q3_2022', 'Q4_2022', 'Q1_2023', 'Q2_2023', 'Q3_2023', 'Q4_2023']
    num_quarters = len(quarters)

    # Base attributes for departments
    departments = ['Sales', 'Engineering', 'HR', 'Marketing', 'Finance']
    # Department spellings with some noise for cleaning
    dept_choices_dirty = ['Sales', 'sales', 'Engineering', 'Eng', 'HR', 'Marketing', 'Finance', 'finance']
    
    # Establish department revenue change trend per quarter (realistic macro conditions)
    # E.g., Tech and Sales hit harder in 2023
    dept_rev_change_matrix = {
        'Sales': [4.2, 2.1, -1.5, -4.0, -6.5, -8.0, -10.5, -12.0],
        'Engineering': [6.0, 5.5, 3.0, 0.5, -2.0, -4.5, -7.0, -9.5],
        'HR': [0.0, 0.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0],
        'Marketing': [2.5, 1.0, -2.0, -5.0, -7.5, -9.0, -11.0, -13.0],
        'Finance': [1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0, -3.0]
    }

    rows = []
    
    # Pre-generate employee baseline profiles
    profiles = []
    for emp_id_num in range(1, num_employees + 1):
        emp_id = f"EMP{emp_id_num:04d}"
        # Standard department
        dept = np.random.choice(departments)
        # Dirty department choice for input data
        if dept == 'Sales':
            dept_dirty = np.random.choice(['Sales', 'sales'], p=[0.9, 0.1])
        elif dept == 'Engineering':
            dept_dirty = np.random.choice(['Engineering', 'Eng'], p=[0.9, 0.1])
        elif dept == 'Finance':
            dept_dirty = np.random.choice(['Finance', 'finance'], p=[0.9, 0.1])
        else:
            dept_dirty = dept
            
        base_performance = np.random.uniform(2.5, 4.5)
        base_salary = np.random.uniform(4000, 16000)
        base_tenure = np.random.randint(6, 72) # in months
        
        # Performance trend direction: some stay stable, some decline, some improve
        perf_trend = np.random.choice([-0.15, -0.05, 0.0, 0.05], p=[0.2, 0.3, 0.3, 0.2])
        
        profiles.append({
            'emp_id': emp_id,
            'dept': dept,
            'dept_dirty': dept_dirty,
            'base_perf': base_performance,
            'base_salary': base_salary,
            'base_tenure': base_tenure,
            'perf_trend': perf_trend
        })

    # Generate sequential data
    for profile in profiles:
        emp_id = profile['emp_id']
        dept = profile['dept']
        dept_dirty = profile['dept_dirty']
        
        perf = profile['base_perf']
        salary = profile['base_salary']
        tenure = profile['base_tenure']
        perf_trend = profile['perf_trend']
        
        for q_idx, quarter in enumerate(quarters):
            # Performance rating has some random noise + trend
            perf = perf + perf_trend + np.random.normal(0, 0.15)
            perf = np.clip(perf, 1.0, 5.0)
            
            # Salary changes slightly (promotions/adjustments)
            if q_idx in [4] and np.random.rand() < 0.15: # promotion in Q1 2023
                salary *= 1.08
            
            # Tenure increases by 3 months each quarter
            current_tenure = tenure + (q_idx * 3)
            
            # Other features
            overtime = max(0, int(np.random.normal(15, 8) + (10 if dept == 'Sales' else 0)))
            training = max(0, int(np.random.normal(10, 4)))
            projects = max(1, int(np.random.normal(3, 1)))
            sick_leaves = max(0, int(np.random.normal(2, 1.5)))
            
            # Get revenue change for the department in this quarter
            rev_change = dept_rev_change_matrix[dept][q_idx]
            
            # Introduce dirtiness into features (missing values, invalid values, outliers)
            # 1. Performance rating missing value (2% chance)
            perf_val = perf
            if np.random.rand() < 0.02:
                perf_val = np.nan
                
            # 2. Monthly salary missing (1% chance)
            salary_val = salary
            if np.random.rand() < 0.01:
                salary_val = np.nan
            # 3. Monthly salary outliers (e.g. extremely high or negative values)
            elif np.random.rand() < 0.003:
                salary_val = np.random.choice([99999.0, -100.0]) # Outliers
                
            # 4. Overtime negative hours (1% chance)
            overtime_val = overtime
            if np.random.rand() < 0.01:
                overtime_val = -np.random.randint(1, 15)
                
            # 5. Training hours missing (1.5% chance)
            training_val = training
            if np.random.rand() < 0.015:
                training_val = np.nan

            rows.append({
                'Employee_ID': emp_id,
                'Quarter': quarter,
                'Department': dept_dirty,
                'Tenure_Months': current_tenure,
                'Performance_Rating': perf_val,
                'Monthly_Salary': salary_val,
                'Overtime_Hours': overtime_val,
                'Training_Hours': training_val,
                'Projects_Count': projects,
                'Sick_Leaves': sick_leaves,
                'Dept_Revenue_Change': rev_change,
                'Layoff_Affected': 0 # Default 0, will update for Q4_2023 below
            })

    # Convert to DataFrame
    df = pd.DataFrame(rows)

    # Let's calculate the layoff labels at the final quarter (Q4_2023)
    # We will use employee-level averages/trends to calculate risk score
    # Filter to final quarter to calculate risk score
    q4_df = df[df['Quarter'] == 'Q4_2023'].copy()
    
    # Calculate employee averages for risk score
    # Note: we need to handle potential NaNs during risk score generation
    emp_stats = []
    for profile in profiles:
        emp_id = profile['emp_id']
        emp_rows = df[df['Employee_ID'] == emp_id]
        
        avg_perf = emp_rows['Performance_Rating'].mean()
        if pd.isna(avg_perf):
            avg_perf = 3.0 # Imputed baseline for score calculation
            
        avg_projects = emp_rows['Projects_Count'].mean()
        avg_training = emp_rows['Training_Hours'].mean()
        if pd.isna(avg_training):
            avg_training = 10.0
            
        final_salary = emp_rows[emp_rows['Quarter'] == 'Q4_2023']['Monthly_Salary'].values[0]
        if pd.isna(final_salary) or final_salary > 50000 or final_salary < 0:
            final_salary = 8000.0 # Baseline
            
        dept = profile['dept']
        # Avg revenue change of department in 2023 (quarters 4 to 7 in index: Q1_2023 to Q4_2023)
        dept_rev_2023 = np.mean(dept_rev_change_matrix[dept][4:])
        
        # Risk score formula:
        # High risk if: low performance, high salary relative to average, department revenue is declining, low projects, low training
        risk_score = (
            0.35 * (5.0 - avg_perf) + 
            0.30 * (-dept_rev_2023 / 5.0) + 
            0.20 * (final_salary / 10000.0) - 
            0.10 * (avg_projects / 5.0) - 
            0.05 * (avg_training / 20.0)
        )
        emp_stats.append({'Employee_ID': emp_id, 'Risk_Score': risk_score})

    risk_df = pd.DataFrame(emp_stats)
    # Sort by risk score descending
    risk_df = risk_df.sort_values(by='Risk_Score', ascending=False)
    
    # Top 12% laid off
    layoff_percentage = 0.12
    num_layoffs = int(num_employees * layoff_percentage)
    laid_off_ids = set(risk_df.head(num_layoffs)['Employee_ID'])
    
    # Set target variable in the main dataframe
    # Only Q4_2023 can have Layoff_Affected = 1
    df.loc[(df['Quarter'] == 'Q4_2023') & (df['Employee_ID'].isin(laid_off_ids)), 'Layoff_Affected'] = 1

    # Inject duplicate rows (exactly identical rows)
    # Let's select 15 random rows and duplicate them
    dup_indices = np.random.choice(df.index, size=15, replace=False)
    dups = df.loc[dup_indices].copy()
    df = pd.concat([df, dups], ignore_index=True)
    
    # Shuffling slightly to mix duplicates
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Save to data directory
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/raw_employee_data.csv', index=False)
    print(f"Generated raw dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
    print(f"Target distribution in Q4_2023:")
    q4_final = df[df['Quarter'] == 'Q4_2023']
    print(q4_final['Layoff_Affected'].value_counts())

if __name__ == "__main__":
    generate_synthetic_dataset()
