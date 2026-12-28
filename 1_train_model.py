# ============================================================
# 1_train_model.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, roc_auc_score,
    average_precision_score, confusion_matrix
)
import joblib
import warnings
warnings.filterwarnings('ignore')

CSV_PATH      = 'heart_failure_longitudinal_synthetic_150d.csv'
MODEL_PATH    = 'hf_rf_model.pkl'
FEATURES_PATH = 'feature_cols.pkl'

# ── Load ─────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
print(f"Loaded : {len(df)} rows | {df['patient_id'].nunique()} patients")

# ── Feature selection ─────────────────────────────────────────
# Exclude identifiers and the target. Never include the target
# in X — that would be data leakage.
DROP_COLS = ['patient_id', 'record_date', 'day_index',
             'hf_deterioration_within_14d']
FEATURE_COLS = [c for c in df.columns if c not in DROP_COLS]
TARGET       = 'hf_deterioration_within_14d'

X = df[FEATURE_COLS]
y = df[TARGET]

# ── Patient-level 80/20 split ─────────────────────────────────
# CRITICAL: split by patient, NOT by row.
# Splitting by row lets days from the same patient appear in
# both train and test, inflating scores artificially.
all_pids = df['patient_id'].unique()
rng      = np.random.default_rng(42)
rng.shuffle(all_pids)
split    = int(0.8 * len(all_pids))
train_pids = set(all_pids[:split])
test_pids  = set(all_pids[split:])

train_mask = df['patient_id'].isin(train_pids)
test_mask  = df['patient_id'].isin(test_pids)

X_train, y_train = X[train_mask], y[train_mask]
X_test,  y_test  = X[test_mask],  y[test_mask]

print(f"Train  : {len(X_train)} rows | positive: {y_train.mean():.2%}")
print(f"Test   : {len(X_test)} rows  | positive: {y_test.mean():.2%}")

# ── Build pipelines ───────────────────────────────────────────
rf_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('clf',    RandomForestClassifier(
                   n_estimators=300,
                   max_depth=10,
                   class_weight='balanced',
                   random_state=42,
                   n_jobs=-1
               ))
])

lr_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale',  StandardScaler()),
    ('clf',    LogisticRegression(
                   max_iter=1000,
                   class_weight='balanced',
                   C=1.0,
                   random_state=42
               ))
])

# ── Train ─────────────────────────────────────────────────────
print('\nTraining Random Forest ...')
rf_pipe.fit(X_train, y_train)

print('Training Logistic Regression ...')
lr_pipe.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────────
def evaluate(name, pipe, Xt, yt):
    yp   = pipe.predict(Xt)
    prob = pipe.predict_proba(Xt)[:, 1]
    print(f"\n{'━'*58}")
    print(f"  {name}")
    print('━'*58)
    print(classification_report(yt, yp,
                                 target_names=['No Risk', 'At Risk'],
                                 digits=3))
    print(f"  ROC-AUC : {roc_auc_score(yt, prob):.4f}")
    print(f"  PR-AUC  : {average_precision_score(yt, prob):.4f}")
    print(f"  Confusion matrix:\n{confusion_matrix(yt, yp)}")

evaluate('Random Forest',       rf_pipe, X_test, y_test)
evaluate('Logistic Regression', lr_pipe, X_test, y_test)

# ── Feature importance ────────────────────────────────────────
importances = rf_pipe.named_steps['clf'].feature_importances_
feat_imp    = pd.Series(importances, index=FEATURE_COLS).sort_values(ascending=False)
print('\n  Top 15 features (Random Forest):')
print(feat_imp.head(15).to_string())

# ── Save ──────────────────────────────────────────────────────
joblib.dump(rf_pipe,      MODEL_PATH)
joblib.dump(FEATURE_COLS, FEATURES_PATH)
print(f'\nSaved: {MODEL_PATH}')
print(f'Saved: {FEATURES_PATH}')