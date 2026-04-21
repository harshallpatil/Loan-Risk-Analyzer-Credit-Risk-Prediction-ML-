"""
train_model.py — Train & evaluate credit risk models
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score)
from sklearn.preprocessing import StandardScaler

os.makedirs('outputs', exist_ok=True)
df = pd.read_csv('data/loan_data.csv')

# Feature engineering
df['loan_to_income'] = df['loan_amount'] / df['income']
df['high_dti'] = (df['debt_to_income'] > 0.5).astype(int)
df['poor_credit'] = (df['credit_score'] < 600).astype(int)
df['repeated_miss'] = (df['missed_payments'] >= 3).astype(int)

FEATURES = ['age','income','loan_amount','loan_tenure_months','credit_score',
            'existing_loans','debt_to_income','employment_years','missed_payments',
            'loan_to_income','high_dti','poor_credit','repeated_miss']
X = df[FEATURES]
y = df['default']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42),
}

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

for name, model in models.items():
    Xtr = X_train_sc if name == 'Logistic Regression' else X_train
    Xte = X_test_sc if name == 'Logistic Regression' else X_test
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:,1]
    print(f"\n{name}: Accuracy={accuracy_score(y_test,y_pred)*100:.2f}%  AUC={roc_auc_score(y_test,y_prob):.4f}")
    print(classification_report(y_test, y_pred, target_names=['Repaid','Default']))

# Best model plots
rf = models['Random Forest']
y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:,1]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Loan Risk Analyzer — Model Evaluation', fontsize=14, fontweight='bold')

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Repaid','Default'], yticklabels=['Repaid','Default'])
axes[0].set_title('Confusion Matrix')

# ROC
fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color='#1A3C6B', lw=2, label=f'AUC={roc_auc_score(y_test,y_prob):.3f}')
axes[1].plot([0,1],[0,1],'k--')
axes[1].set_title('ROC Curve'); axes[1].legend()

# Feature importance
importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=True)
importances.plot(kind='barh', ax=axes[2], color='#1A3C6B')
axes[2].set_title('Feature Importance')

plt.tight_layout()
plt.savefig('outputs/loan_model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: outputs/loan_model_evaluation.png")
print(f"\n✅ Best: Random Forest | Accuracy: {accuracy_score(y_test,y_pred)*100:.2f}%")
