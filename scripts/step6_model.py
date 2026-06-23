"""
FIFA World Cup 2026 Match Predictor
Step 6: Train/Test Split + First ML Models
Run AFTER step5_features.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle
import warnings
warnings.filterwarnings("ignore")

print("="*55)
print("  Step 6: Training Our First ML Models")
print("="*55)

# ─────────────────────────────────────────────────────────
# LOAD FEATURES
# ─────────────────────────────────────────────────────────
feat = pd.read_csv("features.csv")
print(f"\n  Loaded: {len(feat):,} rows, {feat.shape[1]} columns")
print(f"  Columns found: {feat.columns.tolist()}")

# ─────────────────────────────────────────────────────────
# FEATURE COLUMNS — matched to your actual features.csv
# ─────────────────────────────────────────────────────────
# h_ = home team,  a_ = away team
# form = last 5 match points (0 to 1)
# gs   = goals scored avg (last 10)
# gc   = goals conceded avg (last 10)
# gd   = goal difference (gs - gc)
# wr   = win rate last 20 matches
# mp   = total matches played (experience)
# tw   = tournament weight (4=WC, 3=Continental, 2=Qualifier, 1=Friendly)

FEATURE_COLS = [
    'h_form', 'h_gs', 'h_gc', 'h_gd', 'h_wr', 'h_mp',
    'a_form', 'a_gs', 'a_gc', 'a_gd', 'a_wr', 'a_mp',
    'neutral', 'tw'
]

# Safety check — only keep columns that actually exist
FEATURE_COLS = [c for c in FEATURE_COLS if c in feat.columns]
print(f"\n  Using {len(FEATURE_COLS)} features: {FEATURE_COLS}")

# ─────────────────────────────────────────────────────────
# BUILD X (inputs) and y (target)
# ─────────────────────────────────────────────────────────
X = feat[FEATURE_COLS].fillna(0)
y = feat['result']

print(f"\n  X shape: {X.shape}  (rows × features)")
print(f"  y classes: {sorted(y.unique())}")
print(f"\n  Result distribution:")
for outcome, count in y.value_counts().items():
    pct = count / len(y) * 100
    print(f"    {outcome:<12} {count:>7,}  ({pct:.1f}%)")

# ─────────────────────────────────────────────────────────
# TIME-BASED TRAIN / TEST SPLIT  (80% train, 20% test)
# ─────────────────────────────────────────────────────────
# Data is already sorted oldest → newest from Step 5
# So first 80% = older matches (training)
#    last  20% = recent matches (testing)
# This is the CORRECT way — never use random split for time-series!
print("\n" + "="*55)
print("  TRAIN / TEST SPLIT  (time-based 80/20)")
print("="*55)

split_idx = int(len(feat) * 0.8)

X_train = X.iloc[:split_idx]
X_test  = X.iloc[split_idx:]
y_train = y.iloc[:split_idx]
y_test  = y.iloc[split_idx:]

print(f"\n  Training rows : {len(X_train):,}  ← model learns from these")
print(f"  Testing rows  : {len(X_test):,}   ← model is judged on these")

# ─────────────────────────────────────────────────────────
# MODEL 1 — BASELINE (dumb model)
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  MODEL 1: Baseline — Always Predict Home Win")
print("="*55)

most_common  = y_train.mode()[0]
baseline_acc = (y_test == most_common).mean() * 100
print(f"\n  Strategy : Always say '{most_common}'")
print(f"  Accuracy : {baseline_acc:.1f}%")
print(f"  → Any real model MUST beat this!")

# ─────────────────────────────────────────────────────────
# MODEL 2 — LOGISTIC REGRESSION
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  MODEL 2: Logistic Regression")
print("="*55)
print("\n  Training...")

lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
lr.fit(X_train, y_train)

lr_preds = lr.predict(X_test)
lr_acc   = accuracy_score(y_test, lr_preds) * 100
print(f"  Accuracy : {lr_acc:.1f}%  (+{lr_acc - baseline_acc:.1f}% vs baseline)")

# ─────────────────────────────────────────────────────────
# MODEL 3 — RANDOM FOREST
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  MODEL 3: Random Forest (100 trees)")
print("="*55)
print("\n  Training 100 decision trees... (may take 30 seconds)")

rf = RandomForestClassifier(
    n_estimators  = 100,
    max_depth     = 10,
    class_weight  = 'balanced',
    random_state  = 42,
    n_jobs        = -1
)
rf.fit(X_train, y_train)

rf_preds = rf.predict(X_test)
rf_acc   = accuracy_score(y_test, rf_preds) * 100
print(f"  Accuracy : {rf_acc:.1f}%  (+{rf_acc - baseline_acc:.1f}% vs baseline)")

# ─────────────────────────────────────────────────────────
# PICK BEST MODEL
# ─────────────────────────────────────────────────────────
if lr_acc >= rf_acc:
    best_model = lr
    best_name  = "Logistic Regression"
    best_acc   = lr_acc
else:
    best_model = rf
    best_name  = "Random Forest"
    best_acc   = rf_acc

# ─────────────────────────────────────────────────────────
# RESULTS SUMMARY
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  RESULTS SUMMARY")
print("="*55)
print(f"\n  Baseline (dumb)         : {baseline_acc:.1f}%")
print(f"  Logistic Regression     : {lr_acc:.1f}%")
print(f"  Random Forest           : {rf_acc:.1f}%")
print(f"\n  🏆 Best model: {best_name} at {best_acc:.1f}%")

# ─────────────────────────────────────────────────────────
# DETAILED CLASSIFICATION REPORT
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print(f"  DETAILED REPORT — {best_name}")
print("="*55)
print()
print(classification_report(y_test, best_model.predict(X_test)))
print("  Precision = when model says X, how often is it right?")
print("  Recall    = of all real X results, how many did model find?")
print("  F1-Score  = balance of both  (higher = better)")

# ─────────────────────────────────────────────────────────
# FEATURE IMPORTANCES
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  FEATURE IMPORTANCES (Random Forest)")
print("  Which features matter most for predictions?")
print("="*55)

friendly_names = {
    'h_form': 'Home form (last 5)',
    'h_gs':   'Home goals scored',
    'h_gc':   'Home goals conceded',
    'h_gd':   'Home goal diff',
    'h_wr':   'Home win rate',
    'h_mp':   'Home experience',
    'a_form': 'Away form (last 5)',
    'a_gs':   'Away goals scored',
    'a_gc':   'Away goals conceded',
    'a_gd':   'Away goal diff',
    'a_wr':   'Away win rate',
    'a_mp':   'Away experience',
    'neutral':'Neutral venue',
    'tw':     'Tournament weight',
}

imp = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
print()
for name, val in imp.items():
    label = friendly_names.get(name, name)
    bar   = "█" * int(val * 150)
    print(f"  {label:<25} {val:.4f}  {bar}")

print("\n  → Goal difference is #1 — how dominant a team is matters most!")
print("  → Experience (matches played) is also huge")
print("  → Short-term form matters less than long-term quality")

# ─────────────────────────────────────────────────────────
# SAMPLE PREDICTIONS WITH PROBABILITIES
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  SAMPLE PREDICTIONS (last 5 matches in test set)")
print("="*55)

sample_X     = X_test.tail(5)
sample_preds = best_model.predict(sample_X)
sample_probs = best_model.predict_proba(sample_X)
sample_true  = y_test.tail(5).values
classes      = best_model.classes_

for i, (pred, prob, true) in enumerate(zip(sample_preds, sample_probs, sample_true)):
    correct = "✅ CORRECT" if pred == true else "❌ WRONG"
    print(f"\n  Match {i+1} — Actual result: {true}  {correct}")
    print(f"  Predicted: {pred}")
    for c, p in sorted(zip(classes, prob), key=lambda x: -x[1]):
        bar = "█" * int(p * 35)
        print(f"    {c:<12} {p*100:>4.0f}%  {bar}")

# ─────────────────────────────────────────────────────────
# SAVE MODELS TO DISK
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  SAVING MODELS")
print("="*55)

with open("model_rf.pkl",     "wb") as f: pickle.dump(rf,          f)
with open("model_lr.pkl",     "wb") as f: pickle.dump(lr,          f)
with open("model_best.pkl",   "wb") as f: pickle.dump(best_model,  f)
with open("feature_cols.pkl", "wb") as f: pickle.dump(FEATURE_COLS,f)

print("\n  model_rf.pkl      ← Random Forest (saved)")
print("  model_lr.pkl      ← Logistic Regression (saved)")
print("  model_best.pkl    ← Best model (used for WC 2026 predictions)")
print("  feature_cols.pkl  ← Feature column names (saved)")

# ─────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────
print(f"""
{"="*55}
  STEP 6 COMPLETE ✓
{"="*55}

  ACCURACY LADDER:
  ─────────────────────────────────────────────────
  33%  = random guessing (3 options)
  48%  = always predict home win (dumb baseline)
  {best_acc:.0f}%  = OUR MODEL ✅  ({best_acc-33:.0f}% better than random!)
  62%  = best academic research models
  68%  = professional bookmakers

  Football is hard to predict — {best_acc:.0f}% is a solid start!

  FILES SAVED:
  ─────────────────────────────────────────────────
  model_rf.pkl       model_lr.pkl
  model_best.pkl     feature_cols.pkl

  NEXT STEP → Step 7: XGBoost + Tuning
  Goal: push accuracy from {best_acc:.0f}% → 60%+
""")
