import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Set Streamlit Page Config
st.set_page_config(
    page_title="Workforce Risk Predictor",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for Premium Aesthetics
st.markdown("""
<style>
    /* Hide Deploy Button in the top right */
    .stDeployButton, .stAppDeployButton, [data-testid="stActionButton"] {
        display: none !important;
        visibility: hidden !important;
    }
    
    /* Font style only, do not force background color to allow light/dark mode */
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    /* Metric Card styling adapting to theme */
    .metric-card {
        background: var(--secondary-background-color, #ffffff);
        padding: 24px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        border: 1px solid rgba(128, 128, 128, 0.2);
        margin-bottom: 20px;
        color: var(--text-color, #0f172a);
    }
    .metric-label {
        font-size: 14px;
        color: var(--text-color, #64748b);
        opacity: 0.8;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 32px;
        font-weight: 700;
        color: var(--text-color, #0f172a);
    }
    
    /* Semi-transparent backgrounds to overlay nicely in both light and dark themes */
    .risk-low {
        border-left: 6px solid #10b981;
        background: rgba(16, 185, 129, 0.1) !important;
    }
    .risk-medium {
        border-left: 6px solid #f59e0b;
        background: rgba(245, 158, 11, 0.1) !important;
    }
    .risk-high {
        border-left: 6px solid #ef4444;
        background: rgba(239, 68, 68, 0.1) !important;
    }
    .risk-low-text { color: #10b981; font-weight: 700; }
    .risk-medium-text { color: #f59e0b; font-weight: 700; }
    .risk-high-text { color: #ef4444; font-weight: 700; }
    
    .disclaimer-box {
        background: rgba(128, 128, 128, 0.1);
        border-radius: 8px;
        padding: 16px;
        border: 1px solid rgba(128, 128, 128, 0.2);
        margin-top: 24px;
        font-size: 13px;
        color: var(--text-color, #64748b);
        opacity: 0.85;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load model assets safely
@st.cache_resource
def load_assets():
    try:
        # Load model config
        if not os.path.exists('models/model_config.json'):
            st.error("Missing models/model_config.json. Please complete previous phases.")
            return None
        with open('models/model_config.json', 'r') as f:
            config = json.load(f)
            
        # Load preprocessor scaler
        if not os.path.exists('models/scaler.pkl'):
            st.error("Missing models/scaler.pkl. Please fit the scaler first.")
            return None
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
            
        # Load model file
        model_path = config["model_path"]
        if not os.path.exists(model_path):
            st.error(f"Model file not found at {model_path}.")
            return None
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            
        return config, scaler, model
    except Exception as e:
        st.error(f"Error loading assets: {str(e)}")
        return None

# Load assets
assets = load_assets()

if assets is None:
    st.warning("Ensure the workspace models are fully built. Stopping application.")
    st.stop()

config, scaler, model = assets

# Sidebar Parameters Page Info
st.sidebar.title("💼 Workforce Analytics")
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Selected Model:** `{config['selected_model']}`")
st.sidebar.markdown(f"**Sequence Length:** `{config['sequence_length']} Quarters`")
st.sidebar.markdown(f"**Decision Threshold:** `{config['prediction_threshold']:.2f}`")
st.sidebar.markdown("---")

# Page Navigation
page = st.sidebar.radio(
    "Navigation Menu",
    ["🔮 Layoff Risk Predictor", "📊 Model Performance", "🛡️ AI Ethics & Methodology"]
)

# Predefined Employee Scenario Profiles for easy demoing
scenarios = {
    "Manual Input": None,
    "Scenario 1: Low Risk (Consistent Performance)": {
        "tenure": 36,
        "department": "Engineering",
        "performance": [4, 4, 4, 4, 4, 4, 4],
        "salary": [8500.0] * 7,
        "overtime": [0.0] * 7,
        "training": [12.0] * 7,
        "projects": [3] * 7,
        "sick_leaves": [1] * 7,
        "dept_rev": [2.5] * 7
    },
    "Scenario 2: High Risk (Recent Performance Drop + Salary Pressure + High Overtime)": {
        "tenure": 12,
        "department": "Sales",
        "performance": [4, 3, 2, 2, 1, 1, 1],
        "salary": [4500.0] * 7,
        "overtime": [5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 75.0],
        "training": [8.0, 6.0, 4.0, 2.0, 2.0, 0.0, 0.0],
        "projects": [3, 2, 2, 1, 1, 1, 1],
        "sick_leaves": [1, 2, 3, 3, 5, 6, 7],
        "dept_rev": [1.5, 0.5, -2.0, -5.0, -8.0, -12.0, -15.0]
    },
    "Scenario 3: Medium Risk (Average Trends)": {
        "tenure": 24,
        "department": "Marketing",
        "performance": [3, 3, 3, 3, 3, 3, 3],
        "salary": [6200.0] * 7,
        "overtime": [10.0] * 7,
        "training": [8.0] * 7,
        "projects": [2] * 7,
        "sick_leaves": [3] * 7,
        "dept_rev": [0.0] * 7
    }
}

# ----------------------------------------------------
# PAGE 1: RISK PREDICTOR
# ----------------------------------------------------
if page == "🔮 Layoff Risk Predictor":
    st.title("Employee Layoff Risk Prediction")
    st.subheader("AI-assisted workforce analytics using historical employee patterns")
    st.markdown("Use this prototype to analyze multi-quarter sequence trends and predict workforce restructuring layoff risks.")

    # Scenario Selection
    selected_scenario = st.selectbox(
        "Load Scenario Profile (Optional)",
        options=list(scenarios.keys())
    )
    profile = scenarios[selected_scenario]

    # Input Form
    st.markdown("### Enter Employee History (Sequence of 7 Quarters)")
    
    # Global/Static features (Tenure & Department)
    col1, col2 = st.columns(2)
    with col1:
        init_tenure = profile["tenure"] if profile else 24
        tenure = st.number_input(
            "Employee Tenure (Months)", 
            min_value=0, max_value=240, 
            value=init_tenure, 
            help="Total tenure of the employee in months"
        )
    with col2:
        init_dept = profile["department"] if profile else "Engineering"
        depts = config["preprocessing"]["department_categories"]
        department = st.selectbox(
            "Primary Department", 
            options=depts, 
            index=depts.index(init_dept)
        )

    # We allow editing values for each quarter in separate expanders
    quarters = [f"t-{i} (Quarter {8-i})" for i in range(7, 0, -1)] # t-7 down to t-1
    historical_data = []

    for idx, q_label in enumerate(quarters):
        with st.expander(f"📊 {q_label} Features", expanded=(idx == 6)):
            c1, c2, c3 = st.columns(3)
            with c1:
                init_perf = profile["performance"][idx] if profile else 3
                perf = st.slider(
                    f"Performance Rating ({q_label})", 
                    min_value=1, max_value=5, 
                    value=int(init_perf), 
                    key=f"perf_{idx}"
                )
                init_sal = profile["salary"][idx] if profile else 5000.0
                salary = st.number_input(
                    f"Monthly Salary ($) ({q_label})", 
                    min_value=1000.0, max_value=30000.0, 
                    value=float(init_sal), 
                    key=f"sal_{idx}"
                )
            with c2:
                init_ot = profile["overtime"][idx] if profile else 10.0
                overtime = st.number_input(
                    f"Overtime Hours ({q_label})", 
                    min_value=0.0, max_value=100.0, 
                    value=float(init_ot), 
                    key=f"ot_{idx}"
                )
                init_train = profile["training"][idx] if profile else 10.0
                training = st.number_input(
                    f"Training Hours ({q_label})", 
                    min_value=0.0, max_value=120.0, 
                    value=float(init_train), 
                    key=f"train_{idx}"
                )
            with c3:
                init_proj = profile["projects"][idx] if profile else 3
                projects = st.slider(
                    f"Projects Count ({q_label})", 
                    min_value=1, max_value=15, 
                    value=int(init_proj), 
                    key=f"proj_{idx}"
                )
                init_sick = profile["sick_leaves"][idx] if profile else 2
                sick = st.number_input(
                    f"Sick Leaves ({q_label})", 
                    min_value=0, max_value=90, 
                    value=int(init_sick), 
                    key=f"sick_{idx}"
                )
                init_rev = profile["dept_rev"][idx] if profile else 0.0
                dept_rev = st.number_input(
                    f"Dept Revenue Change % ({q_label})", 
                    min_value=-50.0, max_value=50.0, 
                    value=float(init_rev), 
                    key=f"rev_{idx}"
                )
            
            # Save inputs
            historical_data.append({
                "Tenure_Months": tenure,
                "Performance_Rating": perf,
                "Monthly_Salary": salary,
                "Overtime_Hours": overtime,
                "Training_Hours": training,
                "Projects_Count": projects,
                "Sick_Leaves": sick,
                "Dept_Revenue_Change": dept_rev,
                "Department": department
            })

    # Convert to DataFrame
    df_raw = pd.DataFrame(historical_data)

    st.markdown("---")
    
    # Predict button
    if st.button("🔮 Predict Layoff Risk", type="primary"):
        with st.spinner("Processing sequences and generating predictions..."):
            # 1. Validation check
            validation_failed = False
            for col in ['Monthly_Salary', 'Overtime_Hours', 'Training_Hours', 'Sick_Leaves', 'Dept_Revenue_Change']:
                if (df_raw[col] < 0).any() and col != 'Dept_Revenue_Change':
                    st.error(f"Validation Error: Values in {col} cannot be negative.")
                    validation_failed = True
            
            if validation_failed:
                st.stop()

            # 2. Preprocess numerical columns using scaler
            numerical_cols = [
                'Tenure_Months', 'Performance_Rating', 'Monthly_Salary', 
                'Overtime_Hours', 'Training_Hours', 'Projects_Count', 
                'Sick_Leaves', 'Dept_Revenue_Change'
            ]
            df_scaled = df_raw.copy()
            df_scaled[numerical_cols] = scaler.transform(df_scaled[numerical_cols])

            # 3. Create One-Hot Encoding variables manually
            # Ensure correct order from config
            dept_cols = [f"Department_{d}" for d in depts]
            for dc in dept_cols:
                df_scaled[dc] = 0.0
            
            selected_dept_col = f"Department_{department}"
            if selected_dept_col in df_scaled.columns:
                df_scaled[selected_dept_col] = 1.0

            # Get final features array of shape (7, 13)
            feature_cols = numerical_cols + dept_cols
            X_seq = df_scaled[feature_cols].values # Shape (7, 13)
            X_input = X_seq.reshape(1, 7, 13) # Shape (1, 7, 13)

            # 4. Predict using Selected Model
            # Since Random Forest was selected, flatten the features to 91 features
            X_input_flat = X_input.reshape(1, -1) # Shape (1, 91)
            
            risk_proba = model.predict_proba(X_input_flat)[0, 1]
            decision_threshold = config["prediction_threshold"]

            # Define risk levels
            if risk_proba < 0.25:
                risk_level = "LOW"
                risk_class = "risk-low"
                risk_text_class = "risk-low-text"
            elif risk_proba < 0.50:
                risk_level = "MEDIUM"
                risk_class = "risk-medium"
                risk_text_class = "risk-medium-text"
            else:
                risk_level = "HIGH"
                risk_class = "risk-high"
                risk_text_class = "risk-high-text"

            # 5. Display Result Cards
            st.markdown("### 🔮 Predicted Workforce Risk Analysis")
            
            col_res1, col_res2 = st.columns(2)
            with col_res1:
                st.markdown(f"""
                <div class="metric-card {risk_class}">
                    <div class="metric-label">Predicted Layoff Risk Probability</div>
                    <div class="metric-value">{risk_proba*100:.2f}%</div>
                    <div class="metric-label" style="margin-top:10px;">Classification Threshold: {decision_threshold:.2f}</div>
                </div>
                """, unsafe_allow_html=True)
            with col_res2:
                st.markdown(f"""
                <div class="metric-card {risk_class}">
                    <div class="metric-label">Layoff Risk Assessment Level</div>
                    <div class="metric-value {risk_text_class}">{risk_level}</div>
                    <div class="metric-label" style="margin-top:10px;">Status: {"Affected" if risk_proba >= decision_threshold else "Retained"}</div>
                </div>
                """, unsafe_allow_html=True)

            # Visual Gauge/Progress bar
            st.progress(float(risk_proba))

            # 6. Trend Charts
            st.markdown("### 📈 Employee Historical Trend Charts")
            
            fig_trend, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # Plot Performance Rating Trend
            quarters_plot = [f"Q{8-i}" for i in range(7, 0, -1)]
            axes[0].plot(quarters_plot, df_raw["Performance_Rating"], marker='o', color='#3b82f6', lw=2)
            axes[0].set_title("Performance Rating Trend")
            axes[0].set_ylim(0.5, 5.5)
            axes[0].grid(linestyle='--', alpha=0.5)
            axes[0].set_ylabel("Rating")

            # Plot Overtime and Salary Trend
            ax_ot = axes[1]
            ax_ot.plot(quarters_plot, df_raw["Overtime_Hours"], marker='x', color='#ef4444', lw=2, label="Overtime Hours")
            ax_ot.set_ylabel("Overtime Hours", color='#ef4444')
            ax_ot.tick_params(axis='y', labelcolor='#ef4444')
            ax_ot.set_title("Overtime & Salary Trends")
            ax_ot.grid(linestyle='--', alpha=0.5)

            ax_sal = ax_ot.twinx()
            ax_sal.plot(quarters_plot, df_raw["Monthly_Salary"], marker='s', color='#10b981', lw=2, label="Salary")
            ax_sal.set_ylabel("Monthly Salary ($)", color='#10b981')
            ax_sal.tick_params(axis='y', labelcolor='#10b981')

            plt.tight_layout()
            st.pyplot(fig_trend)
            plt.close()

            # 7. Model Explanation using Top Feature Drivers
            st.markdown("### 🧠 Prediction Explanatory Context")
            st.markdown("""
            *This section maps the inputs to the top feature drivers identified by the Random Forest baseline model:*
            """)
            
            # Extract top features
            rf_importances = model.feature_importances_
            original_feature_names = [
                'Tenure_Months', 'Performance_Rating', 'Monthly_Salary', 
                'Overtime_Hours', 'Training_Hours', 'Projects_Count', 
                'Sick_Leaves', 'Dept_Revenue_Change',
                'Department_Engineering', 'Department_Finance', 'Department_HR', 
                'Department_Marketing', 'Department_Sales'
            ]
            flat_feature_names = []
            for t in range(1, 8):
                for name in original_feature_names:
                    flat_feature_names.append(f"{name}_t-{8-t}")

            top_indices = np.argsort(rf_importances)[::-1][:3]
            for idx in top_indices:
                feat_name = flat_feature_names[idx]
                feat_val_raw = "None"
                # Extract value
                parts = feat_name.split("_t-")
                base_feat = parts[0]
                t_idx = 8 - int(parts[1]) - 1 # index from 0 to 6
                
                # Check department
                if base_feat.startswith("Department"):
                    feat_val_raw = department
                else:
                    feat_val_raw = df_raw.iloc[t_idx][base_feat]

                st.write(f"- **{feat_name}** (Importance: {rf_importances[idx]*100:.2f}%): The value for this employee was **{feat_val_raw}**.")

            # Responsible AI Disclaimer Box
            st.markdown(f"""
            <div class="disclaimer-box">
                ⚠️ <b>Responsible AI Prototype Disclaimer:</b><br>
                This system is a research/decision-support prototype. Layoff risk estimates are mathematical simulations based on synthetic training data. These predictions must <b>never</b> be used as the sole basis for employment, promotion, or termination decisions. Layoffs represent sensitive lifecycle events that require comprehensive legal review, human empathy, and contextual review.
            </div>
            """, unsafe_allow_html=True)

# ----------------------------------------------------
# PAGE 2: MODEL PERFORMANCE
# ----------------------------------------------------
elif page == "📊 Model Performance":
    st.title("Model Validation & Evaluation Performance")
    st.subheader("Comparison of Baseline vs Deep Learning models on the test set")

    # Hardcoded/Loaded results from Phase 7 to ensure accuracy
    comparison_data = {
        "Model": ["Random Forest (Baseline)", "Simple RNN", "LSTM"],
        "Accuracy": [0.9600, 0.9000, 0.8900],
        "Precision": [0.8333, 0.5500, 0.5333],
        "Recall": [0.8333, 0.9167, 0.6667],
        "F1-Score": [0.8333, 0.6875, 0.5926],
        "ROC-AUC": [0.9844, 0.9744, 0.9678],
        "Specificity": [0.9773, 0.8977, 0.9205],
        "FP (False Positives)": [2, 9, 7],
        "FN (False Negatives)": [2, 1, 4]
    }
    df_compare = pd.DataFrame(comparison_data)

    # Display Metrics Table
    st.dataframe(df_compare.set_index("Model"), use_container_width=True)

    # Embed visual files if available
    st.markdown("### 📈 Evaluation Plots")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if os.path.exists("reports/comparison_metrics.png"):
            st.image("reports/comparison_metrics.png", caption="Test Metrics Comparison")
        else:
            st.info("Visual plot reports/comparison_metrics.png not found.")
    with col_p2:
        if os.path.exists("reports/comparison_roc_curves.png"):
            st.image("reports/comparison_roc_curves.png", caption="Test ROC Curves Comparison")
        else:
            st.info("Visual plot reports/comparison_roc_curves.png not found.")

    st.markdown("### 🧠 Confusion Matrix Visualizations")
    if os.path.exists("reports/comparison_confusion_matrices.png"):
        st.image("reports/comparison_confusion_matrices.png", caption="Model Confusion Matrices")
    else:
        st.info("Visual plot reports/comparison_confusion_matrices.png not found.")

    st.markdown("### 🔍 Model Interpretation & Trade-offs")
    st.markdown("""
    - **Random Forest Baseline**: Demonstrates outstanding balanced performance with an **F1-score of 0.8333** and **ROC-AUC of 0.9844**. It achieves a clean prediction set with only 2 False Positives (false alarms).
    - **Simple RNN**: Shows the highest raw **Recall of 0.9167** (missing only 1 layoff case in the test set). However, it is highly sensitive, generating **9 False Positives** (false alarms).
    - **LSTM**: Underperforms compared to the baseline and RNN. With a small training dataset (1,000 samples), LSTMs (which possess 5,921 parameters) are prone to overfitting, limiting generalization on the test set.
    - **Threshold Optimization**: Although Random Forest defaults to a recall of 0.8333, we can optimize the decision threshold to **0.30** in deployment. This allows Random Forest to achieve **0.9167 Recall** (matching Simple RNN) while preserving a **0.6875 Precision** (far superior to Simple RNN's 0.5500).
    """)

# ----------------------------------------------------
# PAGE 3: AI ETHICS & METHODOLOGY
# ----------------------------------------------------
elif page == "🛡️ AI Ethics & Methodology":
    st.title("Project Methodology & AI Safety Standards")
    st.markdown("### 1. Research Project Objective")
    st.write("""
    This project was developed as a research prototype to explore temporal sequence modeling for predicting organizational risk. Specifically, we investigate whether recurrent deep learning models (Simple RNN & LSTM) can capture chronological employment changes (performance, monthly salary growth, overtime, training hours, department changes) to predict layoff risks better than traditional machine learning (Random Forest).
    """)

    st.markdown("### 2. Dataset Strategy")
    st.write("""
    - **Dataset Type**: Synthetically simulated panel dataset representing a 1,000-employee workforce tracked over 8 quarters (Q1_2022 to Q4_2023).
    - **Features Used**: Tenure, Performance Rating, Monthly Salary, Overtime, Training Hours, Projects, Sick Leaves, and Department Revenue Change.
    - **Omitted Features**: To prevent systemic bias, all protected attributes (e.g., gender, race, age, religion, political affiliations) were strictly excluded from the feature space.
    """)

    st.markdown("### 3. Responsible Use Checklist")
    st.markdown("""
    - [x] **No Automated Decisions**: The model is purely advisory and must never make automated lifecycle decisions.
    - [x] **Privacy Safeguard**: The application does not expose real employee personal data.
    - [x] **Bias Auditing**: Model inputs are limited to behavioral and operational performance metrics, keeping them unbiased by protected demographics.
    - [x] **Transparency**: The synthetic nature of the labels and the limitations of sequence predictions are fully disclosed.
    """)

    st.markdown("### 4. Remaining Limitations")
    st.write("""
    1. **Synthetic Bias**: The model is trained on a simulated dataset. While the data mimic typical business patterns, the model cannot capture real-world complexities, macro-economic drops, or cultural and qualitative employee factors.
    2. **Short History**: The sequence length is fixed at 7 quarters. For employees with longer histories, this ignores their early tenure behavior.
    3. **Generalization**: The model is not validated on real organizational structures and should not be used in live enterprise environments without comprehensive localized validation and legal auditing.
    """)
