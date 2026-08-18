# Project Description: Employee Layoff Risk Prediction Using Recurrent Neural Network

## 1. Project Title
**Employee Layoff Risk Prediction Using Recurrent Neural Network**

## 2. Abstract
Organizational restructuring and layoffs represent high-impact corporate lifecycle events that significantly affect workforce stability and employee welfare. This research project develops an end-to-end predictive and decision-support pipeline designed to identify employee restructuring and layoff risks based on sequential behavioral and financial history. We structure employee records into 8-quarter panel sequences to model chronological trajectories. A traditional baseline (Random Forest Classifier) is trained and compared side-by-side with two deep recurrent neural network architectures: a Simple RNN and a Gated Long Short-Term Memory (LSTM) network. While recurrent neural networks are designed to capture complex temporal sequence semantics, our findings indicate that on the moderate-sized synthetic dataset (1,000 employees), the Random Forest baseline model exhibits the highest stability and generalization, achieving an Accuracy of 96.00%, an F1-score of 0.8333, and a ROC-AUC of 0.9844 on an isolated test set. The model is deployed within a dashboard application built with Streamlit, incorporating model explainability (permutation feature importance) and strict ethical guidelines (such as demographic feature omission and human-in-the-loop oversight).

## 3. Problem Statement
Workforce restructuring decisions are often made under tight deadlines during fiscal stress, leading to non-systemic assessments or late identification of vulnerable teams. Standard workforce analytics platforms operate on static snapshots or aggregate historical data, failing to identify dynamic, individual performance trajectories. In addition, existing automated risk prediction models face major trust issues due to potential bias, lack of explainability, and the ethical hazard of replacing human review. A sequence-aware machine learning framework is needed to identify workforce risks early, while strictly operating as an advisory, demographic-blind decision-support tool.

## 4. Objectives
- **Data Engineering**: Construct a sequential panel database tracking employees over 8 quarters, engineering temporal features that represent performance trajectories.
- **Model Development**: Build and train a Random Forest baseline (using flattened sequences) along with Simple RNN and LSTM models (using 3D sequence tensors).
- **Comparative Assessment**: Conduct a rigorous evaluation of the three models using standard classification metrics (Accuracy, Precision, Recall, Specificity, F1-Score, and ROC-AUC) on an untouched test set.
- **Model Explainability**: Perform permutation feature importance to identify which chronological quarters and features contribute most to the risk prediction.
- **Interactive UI Deployment**: Host the serialized model and preprocessors within a Streamlit dashboard.
- **Ethical Audit**: Exclude protected characteristics (gender, race, age, religion) to ensure fair predictive modeling.

## 5. Methodology
1. **Simulation & Data Generation**: Generated an 8-quarter synthetic panel dataset for 1,000 employees. The target variable is the layoff status in the 8th quarter.
2. **Feature Engineering**: Normalized numerical metrics using standard scaling and encoded departments via one-hot encoding. Excluded identifiers to prevent leakage.
3. **Sequencing**: Extracted first 7 quarters of features as the chronological input sequence of shape `(1000, 7, 13)` and the 8th quarter layoff status as the label.
4. **Data Splitting**: Split data into Train (80%), Validation (10%), and Test (10%) partitions. The split is employee-aware (meaning all 8 records of an employee stay in the same split) to avoid data leakage.
5. **Model Training**:
   - Random Forest Classifier fit on flattened sequences.
   - Simple RNN trained using categorical crossentropy, dropout, and early stopping.
   - LSTM trained similarly to capture long-term dependencies.
6. **Dashboard Construction**: Built pages for Risk Prediction, Model Performance, and AI Ethics using Streamlit.

## 6. Expected/Actual Outcomes
- **Baseline Superiority**: The Random Forest model achieved the highest F1-Score (0.8333) and ROC-AUC (0.9844).
- **Deep Learning Limits**: The LSTM (5,921 parameters) and Simple RNN (1,505 parameters) overfit on the 1,000-sample dataset, demonstrating that tabular classifiers are often more stable for moderate-sized sequential datasets.
- **Interactive Prototype**: A complete, functional Streamlit web application running predictions in under 15ms.

## 7. Applications
- **HR Decision Support**: Helps HR professionals identify at-risk departments early to plan retraining or internal transfers.
- **Career Counseling**: Enables organizations to offer support pathways (such as training hours allocations) for employees showing downward performance trajectories.

## 8. Limitations
- **Synthetic Data**: Predictions reflect synthetic generation logic, which cannot fully capture real-world micro-behaviors.
- **Fixed History**: The sequence length is fixed at 7 quarters, ignoring earlier employee histories.
- **Lack of Causal Interpretations**: Feature importances show correlation, not causality.
