# 🏦 LoanLens AI — Explainable Credit Risk Engine

An end-to-end machine learning application that predicts loan approval decisions **and explains them in plain English** — addressing one of banking's biggest AI challenges: black-box decision making.

## 🎯 Problem

Banks increasingly use ML for credit decisions, but regulators (FCRA, ECOA) require lenders to explain *why* an application was denied. Most ML models can't do this. LoanLens AI can.

## ✨ Features

- **Loan Approval Prediction** — Random Forest classifier trained on applicant financial data
- **Explainable Decisions** — Every decision comes with plain-English reasons (SHAP-based feature analysis)
- **Improvement Advisor** — Rejected applicants receive actionable, model-verified guidance on what changes would flip their decision (counterfactual analysis)
- **Web Dashboard** — Clean Flask interface for real-time application analysis

## 🛠️ Tech Stack

- **ML:** scikit-learn (Random Forest), SHAP for explainability
- **Backend:** Python, Flask
- **Data:** pandas, NumPy

## 🚀 Run Locally

```bash
pip install pandas numpy scikit-learn shap flask matplotlib seaborn

# 1. Generate dataset
python notebooks/explore_data.py

# 2. Train model
python model/train_model.py

# 3. Launch app
python app/app.py
```

Open `http://127.0.0.1:5000` in your browser.

## 📊 How the Improvement Advisor Works

The system runs **counterfactual analysis** — it tests modified versions of a rejected application against the model to find the minimal changes that would result in approval. This goes beyond explaining *why* a decision was made, to *what the applicant can do about it*.

## ⚠️ Notes

- Trained on synthetic data with deterministic approval rules (hence high accuracy). Real-world deployment would require historical lending data, fairness audits, and regulatory review.
- Built as a demonstration of explainable AI principles in consumer lending.S