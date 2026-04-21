"""
generate_data.py — Synthetic loan applicant dataset generator
"""
import pandas as pd
import numpy as np
import os

np.random.seed(99)
N = 8000

def generate_loan_data(n=N):
    age = np.random.randint(21, 65, n)
    income = np.round(np.random.lognormal(mean=12.2, sigma=0.6, size=n), -3)
    loan_amount = np.round(income * np.random.uniform(0.5, 5.0, n), -3)
    loan_tenure_months = np.random.choice([12, 24, 36, 48, 60, 84], n)
    credit_score = np.clip(np.random.normal(650, 80, n).astype(int), 300, 900)
    existing_loans = np.random.choice([0, 1, 2, 3, 4], n, p=[0.35, 0.30, 0.20, 0.10, 0.05])
    debt_to_income = np.round(np.random.beta(2, 5, n) * 1.5, 3)
    employment_years = np.random.randint(0, 30, n)
    missed_payments = np.random.choice([0, 1, 2, 3, 4, 5], n, p=[0.60, 0.20, 0.10, 0.05, 0.03, 0.02])

    default_score = (
        ((credit_score < 600).astype(int)) * 3 +
        (debt_to_income > 0.7).astype(int) * 2 +
        (missed_payments >= 3).astype(int) * 3 +
        (existing_loans >= 3).astype(int) * 2 +
        (employment_years < 1).astype(int) * 1 +
        ((loan_amount / income) > 4).astype(int) * 2
    )
    default_prob = np.clip(default_score / 13, 0.03, 0.92)
    default = (np.random.rand(n) < default_prob).astype(int)

    df = pd.DataFrame({
        'applicant_id': [f'APP{str(i).zfill(5)}' for i in range(1, n+1)],
        'age': age,
        'income': income,
        'loan_amount': loan_amount,
        'loan_tenure_months': loan_tenure_months,
        'credit_score': credit_score,
        'existing_loans': existing_loans,
        'debt_to_income': debt_to_income,
        'employment_years': employment_years,
        'missed_payments': missed_payments,
        'default': default
    })

    os.makedirs('data', exist_ok=True)
    df.to_csv('data/loan_data.csv', index=False)
    print(f"Generated {n} records | Default rate: {default.mean()*100:.2f}%")
    print("Saved to data/loan_data.csv")
    return df

if __name__ == "__main__":
    generate_loan_data()
