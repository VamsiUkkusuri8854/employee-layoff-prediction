# Streamlit Application Deployment Report

This report outlines the deployment architecture, prerequisites, security checklist, and step-by-step procedures to host the Employee Layoff Risk Prediction Community Cloud dashboard.

## 1. Deployment Architecture
The Streamlit application follows a lightweight server-side rendering design:
```mermaid
graph TD
    User([Browser Client]) -->|Web Request| StreamlitCloud[Streamlit Community Cloud]
    StreamlitCloud -->|Executes| PythonApp[app/app.py]
    PythonApp -->|Loads Config| ModelConfig[models/model_config.json]
    PythonApp -->|Loads Scaler| Scaler[models/scaler.pkl]
    PythonApp -->|Loads Classifier| RFModel[models/random_forest.pkl]
```

- **Runtime Environment**: Streamlit Community Cloud (Python 3.11+).
- **Inference Strategy**: On-demand inference using the pre-trained Random Forest model checkpoint. Preprocessing (Standard Scaling) runs locally in memory for each user input before predictions.

## 2. Dependencies and Required Files
The following files are required for the application to function:
1. `app/app.py` (Streamlit front-end and controller)
2. `models/random_forest.pkl` (Serialized model weights)
3. `models/scaler.pkl` (Serialized scaler parameters)
4. `models/model_config.json` (Threshold and feature index information)
5. `reports/comparison_metrics.png` (Comparative metrics plot)
6. `reports/comparison_roc_curves.png` (ROC curves comparison plot)
7. `reports/comparison_confusion_matrices.png` (Confusion matrices plot)
8. `requirements.txt` (External package specifications)
9. `.gitignore` (Excludes checkpoints, caches, and local configurations)

## 3. GitHub Preparation
1. Ensure the repository contains a clean directory structure.
2. Initialize Git and commit files.
3. Exclude cache folders, checkpoints, and credentials using the `.gitignore` configuration.
4. Push to a public or private GitHub repository.

## 4. Streamlit Community Cloud Deployment Steps
1. Navigate to [share.streamlit.io](https://share.streamlit.io/) and log in using your GitHub account.
2. Click **New App**.
3. Select your repository: `employee-layoff-prediction`.
4. Set the branch to `main`.
5. Set the main file path to `app/app.py`.
6. Click **Deploy**. Streamlit Cloud will automatically provision a container, install packages listed in `requirements.txt`, and start the server.

## 5. Security & Access Control Considerations
- **No Hardcoded Secrets**: The application is audited and contains zero passwords, tokens, or API credentials.
- **Input Validation**: Streamlit forms validate numerical boundaries to block negative entries or out-of-range outliers, preventing malicious client manipulation.
- **Demographics Exclusion**: Protects employee demographic identities (age, gender, race) to comply with fairness guidelines.
- **Access Control**: Since layoff prediction is a highly sensitive topic, the application must be hosted on a **private Streamlit Cloud URL** or restricted behind enterprise SSO.
