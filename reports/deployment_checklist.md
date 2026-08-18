# Deployment Readiness Checklist

This document tracks verification steps for deploying the Employee Layoff Risk Prediction application.

## Checklist

- [x] **Project runs locally**: Verified that Streamlit server starts successfully on port 8501.
- [x] **requirements.txt works**: Packages (`numpy`, `pandas`, `scikit-learn`, `tensorflow`, `streamlit`, `matplotlib`, `seaborn`) are compatible and resolve correctly.
- [x] **.gitignore configured**: Excludes `.env`, `__pycache__/`, `.ipynb_checkpoints/`, and `.vscode/`.
- [x] **No secrets in repository**: Audited codebase and verified 0 passwords or API keys are hardcoded.
- [x] **No absolute local paths**: All paths are relative (e.g. `models/random_forest.pkl`).
- [x] **Model files load**: The random forest model, standard scaler, and config files deserialize without errors.
- [x] **Prediction works**: Valid sample input processes successfully in under 15ms.
- [x] **README complete**: Fully documented installation, local execution, deployment guide, and model overview.
- [x] **GitHub repository ready**: Verified directory structure and file layouts are clean.
- [x] **Streamlit deployment configuration ready**: The main file path `app/app.py` is configured and compatible with Community Cloud runtime.
