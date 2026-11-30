# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 23:29:43 2026

@author: 40757
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. Load & Engineer Pre-Ceremony Features (1970 - 2026)
with open('full_data.csv', 'r', encoding='utf-8', errors='ignore') as f:
  first_lines = ''.join([f.readline() for _ in range(5)])
print('First lines preview:\n', first_lines[:300])

df = pd.read_csv('full_data.csv', sep=None, engine='python')
df.columns = [c.strip().lower() for c in df.columns]

year_col = (
    'year_ceremony'
    if 'year_ceremony' in df.columns
    else ('ceremony_year' if 'ceremony_year' in df.columns else 'year')
)
cat_col = 'canon_category' if 'canon_category' in df.columns else 'category'
film_col = 'film' if 'film' in df.columns else 'movie'
win_col = 'winner' if 'winner' in df.columns else 'win'

df = df.dropna(subset=[film_col, cat_col, year_col]).copy()
df[year_col] = df[year_col].astype(str).str.extract(r'(\d{4})').astype(int)
df = df[df[year_col] >= 1970].copy()
df[win_col] = (
    df[win_col]
    .astype(str)
    .str.lower()
    .isin(['true', '1', 'yes', 'winner'])
    .astype(int)
)
df['cat_upper'] = df[cat_col].astype(str).str.upper()

bp_mask = df['cat_upper'].isin(
    ['BEST PICTURE', 'OUTSTANDING PICTURE', 'OUTSTANDING PRODUCTION']
) | (
    df['cat_upper'].str.contains('BEST PICTURE')
    & ~df['cat_upper'].str.contains('ANIMATED|FOREIGN|INTERNATIONAL')
)
bp_df = df[bp_mask].copy()

records = []
for (yr, film), group in df.groupby([year_col, film_col]):
  bp_rows = group[group.index.isin(bp_df.index)]
  if bp_rows.empty:
    continue
  won_bp = int(bp_rows[win_col].max() > 0)
  cats = group['cat_upper'].tolist()
  records.append({
      'year': yr,
      'film': film,
      'won_bp': won_bp,
      'total_noms': len(group),
      'director_nom': int(any('DIRECT' in c for c in cats)),
      'editing_nom': int(any('EDITING' in c for c in cats)),
      'screenplay_nom': int(any('WRITING' in c or 'SCREENPLAY' in c for c in cats)),
      'acting_noms': sum(
          1
          for c in cats
          if any(k in c for k in ['ACTOR', 'ACTRESS', 'SUPPORTING'])
      ),
  })

data = pd.DataFrame(records).drop_duplicates(subset=['year', 'film'])
feature_names = [
    'total_noms',
    'director_nom',
    'editing_nom',
    'screenplay_nom',
    'acting_noms',
]
X = data[feature_names]
y = data['won_bp']
groups = data['year']

# 2. Leave-One-Year-Out Cross-Validation 
logo = LeaveOneGroupOut()
oof_prob_lr = np.zeros(len(data))
oof_prob_dt = np.zeros(len(data))

for train_idx, test_idx in logo.split(X, y, groups):
  pipe_lr = Pipeline([
      ('scaler', StandardScaler()),
      ('clf', LogisticRegression(max_iter=1000, random_state=42)),
  ])
  pipe_lr.fit(X.iloc[train_idx], y.iloc[train_idx])
  oof_prob_lr[test_idx] = pipe_lr.predict_proba(X.iloc[test_idx])[:, 1]

  dt = DecisionTreeClassifier(
      criterion='gini', max_depth=3, min_samples_leaf=8, random_state=42
  )
  dt.fit(X.iloc[train_idx], y.iloc[train_idx])
  oof_prob_dt[test_idx] = dt.predict_proba(X.iloc[test_idx])[:, 1]

data['prob_lr'] = oof_prob_lr
data['prob_dt'] = oof_prob_dt

# Within-year winner prediction accuracy
lr_wins, dt_wins, n_years = 0, 0, 0
for yr, grp in data.groupby('year'):
  if grp['won_bp'].sum() == 1:
    n_years += 1
    lr_wins += int(grp.loc[grp['prob_lr'].idxmax(), 'won_bp'] == 1)
    dt_wins += int(grp.loc[grp['prob_dt'].idxmax(), 'won_bp'] == 1)

print(
    f'Logistic Regression Winner Accuracy: {lr_wins}/{n_years}'
    f' ({lr_wins/n_years:.1%}) | ROC-AUC:'
    f' {roc_auc_score(y, oof_prob_lr):.3f}'
)
print(
    f'Decision Tree Winner Accuracy:       {dt_wins}/{n_years}'
    f' ({dt_wins/n_years:.1%}) | ROC-AUC:'
    f' {roc_auc_score(y, oof_prob_dt):.3f}'
)

# Fit full models for interpretation & plotting
full_lr = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(max_iter=1000, random_state=42)),
]).fit(X, y)
coefs = full_lr.named_steps['clf'].coef_[0]
for name, c in zip(feature_names, coefs):
  print(f'{name:16s} | beta = {c:+.3f} | exp(beta) = {np.exp(c):.3f}')

full_dt = DecisionTreeClassifier(
    criterion='gini', max_depth=3, min_samples_leaf=8, random_state=42
).fit(X, y)

# 3. Export Figure 1: Logistic Regression Coefficients & ROC Comparison (PDF)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
colors = ['#b8860b' if c > 0 else '#7f8c8d' for c in coefs]
ax1.barh(feature_names, coefs, color=colors)
ax1.axvline(0, color='black', linewidth=1)
ax1.set_xlabel('Standardized Log-Odds Coefficient ($\\beta$)')
ax1.set_title('A. Logistic Regression Feature Weights')
ax1.grid(axis='x', alpha=0.3)

fpr_lr, tpr_lr, _ = roc_curve(y, oof_prob_lr)
fpr_dt, tpr_dt, _ = roc_curve(y, oof_prob_dt)
ax2.plot(
    fpr_lr,
    tpr_lr,
    color='#b8860b',
    linewidth=2.5,
    label=f'Logistic Regression (AUC = {roc_auc_score(y, oof_prob_lr):.3f})',
)
ax2.plot(
    fpr_dt,
    tpr_dt,
    color='#2c3e50',
    linewidth=2.5,
    label=f'Decision Tree (AUC = {roc_auc_score(y, oof_prob_dt):.3f})',
)
ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Baseline')
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.set_title('B. Leave-One-Year-Out ROC Curve Comparison')
ax2.legend(loc='lower right')
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig1_logistic_and_roc.pdf', format='pdf', bbox_inches='tight')
plt.show()

# 4. Export Figure 2: Decision Tree Structure (PDF)
fig, ax = plt.subplots(figsize=(14, 6))
plot_tree(
    full_dt,
    feature_names=feature_names,
    class_names=['Nominee', 'Winner'],
    filled=True,
    rounded=True,
    fontsize=9,
    ax=ax,
)
ax.set_title('CART Decision Tree Structure (Gini Impurity, Max Depth = 3)')
plt.tight_layout()
plt.savefig('fig2_decision_tree.pdf', format='pdf', bbox_inches='tight')
plt.show()