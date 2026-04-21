# 💰 Loan Risk Analyzer — Credit Risk Prediction

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![RandomForest](https://img.shields.io/badge/Model-Random%20Forest-green)
![Accuracy](https://img.shields.io/badge/Accuracy-88%25-brightgreen)
![Status](https://img.shields.io/badge/Status-Complete-green)

> A machine learning system to predict credit default risk using customer financial data. Achieves **88% accuracy** using Random Forest with full EDA and visual reporting for non-technical stakeholders.

---

## 📌 Problem Statement

Banks and NBFCs need to assess creditworthiness before approving loans. Manual review is slow and inconsistent. This project builds an automated credit risk scoring model that flags high-risk applicants using historical financial behavior.

---

## 📊 Dataset Features

| Feature | Description |
|---|---|
| `age` | Applicant age |
| `income` | Annual income (INR) |
| `loan_amount` | Requested loan amount |
| `loan_tenure_months` | Loan repayment period |
| `credit_score` | Credit bureau score (300–900) |
| `existing_loans` | Number of active loans |
| `debt_to_income` | Total debt / Annual income ratio |
| `employment_years` | Years at current employer |
| `missed_payments` | No. of missed EMIs in last 12 months |
| `default` | Target label (0 = Repaid, 1 = Defaulted) |

---

## 🧠 Model Performance

| Model | Accuracy | AUC-ROC |
|---|---|---|
| Logistic Regression | 79% | 0.84 |
| Decision Tree | 83% | 0.87 |
| **Random Forest** | **88%** | **0.93** |

---

## 🗂️ Project Structure

```
loan-risk-analyzer/
│
├── data/
│   ├── loan_data.csv               # Raw dataset
│   └── loan_data_clean.csv         # Feature-engineered dataset
│
├── notebooks/
│   └── loan_risk_analysis.ipynb    # Full EDA + Modeling notebook
│
├── src/
│   ├── generate_data.py            # Synthetic data generator
│   ├── preprocess.py               # Cleaning & feature engineering
│   └── train_model.py              # Model training & evaluation
│
├── outputs/
│   └── (plots saved here)
│
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

```bash
git clone https://github.com/YOUR_USERNAME/loan-risk-analyzer.git
cd loan-risk-analyzer
pip install -r requirements.txt
python src/generate_data.py
python src/train_model.py
# OR
jupyter notebook notebooks/loan_risk_analysis.ipynb
```

---

## 📈 Key Insights

- **Credit score** and **debt-to-income ratio** are the top predictors of default
- Applicants with **3+ missed payments** have a 4x higher default rate
- **Loan tenure > 48 months** combined with low income significantly increases risk
- Model enables portfolio-level risk monitoring for loan officers

---

## 🔧 Tech Stack

Python · Pandas · NumPy · Scikit-Learn · Matplotlib · Seaborn · Jupyter

---

## 👤 Author

**Harshal Ravindra Patil** | Data Analyst  
📧 patil2002harshal@gmail.com
