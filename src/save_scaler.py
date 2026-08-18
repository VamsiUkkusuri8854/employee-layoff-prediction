import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

def save_scaler():
    df = pd.read_csv('data/cleaned_employee_data.csv')
    numerical_cols = [
        'Tenure_Months', 'Performance_Rating', 'Monthly_Salary', 
        'Overtime_Hours', 'Training_Hours', 'Projects_Count', 
        'Sick_Leaves', 'Dept_Revenue_Change'
    ]
    scaler = StandardScaler()
    scaler.fit(df[numerical_cols])
    
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("Successfully fit and saved scaler to models/scaler.pkl")

if __name__ == '__main__':
    save_scaler()
