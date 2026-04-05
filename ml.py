import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score, roc_curve
)
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("   ML CONCEPTS DEMO — Every concept from your mock")
print("=" * 60)

# ─────────────────────────────────────────────
# DATASET — Spam Detection (imbalanced on purpose)
# ─────────────────────────────────────────────
print("\n📦 DATASET: Spam Detection (imbalanced)")
print("-" * 40)

X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=5,     # only 5 of 10 features actually matter → L1 will kill rest
    n_redundant=2,
    weights=[0.95, 0.05],  # 95% not spam, 5% spam → CLASS IMBALANCE
    random_state=42
)

spam_count = sum(y)
print(f"Total emails     : 1000")
print(f"Not spam (0)     : {1000 - spam_count} ({(1000-spam_count)/10:.0f}%)")
print(f"Spam (1)         : {spam_count} ({spam_count/10:.0f}%)")
print(f"\n⚠️  CONCEPT: Class Imbalance")
print(f"   A model predicting 'not spam' every time = {(1000-spam_count)/10:.0f}% accuracy")
print(f"   But it catches ZERO spam. This is the 99% accuracy trap.")

# ─────────────────────────────────────────────
# TRAIN TEST SPLIT
# ─────────────────────────────────────────────
print("\n\n✂️  CONCEPT: Train-Test Split vs Cross Validation")
print("-" * 40)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size : {len(X_train)} samples (80%)")
print(f"Test size  : {len(X_test)} samples (20%)")
print(f"Problem    : Score depends on which 20% we picked — unreliable!")

# Cross Validation
print(f"\n📊 Cross Validation (K=5 folds):")
model_cv = LogisticRegression(random_state=42)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model_cv, X, y, cv=kf, scoring='f1')
for i, score in enumerate(cv_scores):
    print(f"   Fold {i+1}: F1 = {score:.3f}")
print(f"   Average : {cv_scores.mean():.3f} ← more reliable than single split")

# ─────────────────────────────────────────────
# OVERFITTING — Bias Variance Tradeoff
# ─────────────────────────────────────────────
print("\n\n🌳 CONCEPT: Overfitting + Bias-Variance Tradeoff")
print("-" * 40)
print(f"{'Model':<30} {'Train Acc':>10} {'Test Acc':>10} {'Gap':>8} {'Verdict':>15}")
print("-" * 75)

models_bv = [
    ("Logistic Regression (simple)", LogisticRegression()),
    ("Decision Tree depth=2 (simple)", DecisionTreeClassifier(max_depth=2)),
    ("Decision Tree depth=5 (medium)", DecisionTreeClassifier(max_depth=5)),
    ("Decision Tree depth=20 (complex)", DecisionTreeClassifier(max_depth=20)),
    ("Decision Tree unlimited (overfit)", DecisionTreeClassifier()),
]

for name, model in models_bv:
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    gap = train_acc - test_acc
    if gap > 0.15:
        verdict = "⚠️  Overfitting"
    elif test_acc < 0.75:
        verdict = "📉 Underfitting"
    else:
        verdict = "✅ Good fit"
    print(f"{name:<30} {train_acc:>10.3f} {test_acc:>10.3f} {gap:>8.3f} {verdict:>15}")

print(f"\n   High train acc + low test acc = OVERFITTING (high variance)")
print(f"   Low train acc + low test acc  = UNDERFITTING (high bias)")

# ─────────────────────────────────────────────
# REGULARIZATION — L1 vs L2
# ─────────────────────────────────────────────
print("\n\n🔧 CONCEPT: Regularization — L1 (Lasso) vs L2 (Ridge)")
print("-" * 40)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

l1_model = LogisticRegression(penalty='l1', solver='liblinear', C=0.1, random_state=42)
l2_model = LogisticRegression(penalty='l2', solver='lbfgs', C=0.1, random_state=42)

l1_model.fit(X_train_s, y_train)
l2_model.fit(X_train_s, y_train)

print(f"{'Feature':<10} {'L1 weight':>12} {'L2 weight':>12} {'L1 killed?':>12}")
print("-" * 50)
for i, (w1, w2) in enumerate(zip(l1_model.coef_[0], l2_model.coef_[0])):
    killed = "✅ Removed" if abs(w1) < 0.001 else "kept"
    print(f"Feature {i+1:<3} {w1:>12.4f} {w2:>12.4f} {killed:>12}")

l1_zeros = sum(1 for w in l1_model.coef_[0] if abs(w) < 0.001)
l2_zeros = sum(1 for w in l2_model.coef_[0] if abs(w) < 0.001)
print(f"\n   L1 zeroed out : {l1_zeros} features (automatic feature selection)")
print(f"   L2 zeroed out : {l2_zeros} features (shrinks but keeps all)")

# ─────────────────────────────────────────────
# CONFUSION MATRIX + METRICS
# ─────────────────────────────────────────────
print("\n\n📊 CONCEPT: Confusion Matrix + Precision, Recall, F1, AUC")
print("-" * 40)

best_model = RandomForestClassifier(n_estimators=100, random_state=42)
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print(f"\n   Confusion Matrix:")
print(f"   ┌─────────────────────────────────────┐")
print(f"   │              Predicted               │")
print(f"   │          Not Spam    Spam            │")
print(f"   │ Actual Not Spam  TN={tn:<4}  FP={fp:<4}       │")
print(f"   │ Actual Spam      FN={fn:<4}  TP={tp:<4}       │")
print(f"   └─────────────────────────────────────┘")

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
auc       = roc_auc_score(y_test, y_prob)

print(f"\n   {'Metric':<12} {'Value':>8}   Meaning")
print(f"   {'-'*55}")
print(f"   {'Accuracy':<12} {accuracy:>8.3f}   Overall correct (MISLEADING here!)")
print(f"   {'Precision':<12} {precision:>8.3f}   Of predicted spam, how many real?")
print(f"   {'Recall':<12} {recall:>8.3f}   Of real spam, how many caught?")
print(f"   {'F1 Score':<12} {f1:>8.3f}   Balance of precision + recall")
print(f"   {'AUC-ROC':<12} {auc:>8.3f}   Overall model quality (threshold-free)")

print(f"\n   ⚠️  Accuracy = {accuracy:.1%} looks great!")
print(f"   But Recall = {recall:.1%} — we're missing {fn} real spam emails!")
print(f"   → Use F1 / AUC for imbalanced data, not accuracy")

# ─────────────────────────────────────────────
# CLASSIFICATION vs REGRESSION
# ─────────────────────────────────────────────
print("\n\n🏷️  CONCEPT: Classification vs Regression")
print("-" * 40)
print(f"   This project = CLASSIFICATION")
print(f"   Output: spam (1) or not spam (0) — a LABEL")
print(f"   ")
print(f"   If we predicted 'spam probability score' (0.0 to 1.0)")
print(f"   That would be REGRESSION — a continuous NUMBER")

# ─────────────────────────────────────────────
# SUPERVISED vs UNSUPERVISED
# ─────────────────────────────────────────────
print("\n\n🎓 CONCEPT: Supervised vs Unsupervised")
print("-" * 40)
print(f"   This project = SUPERVISED")
print(f"   Every email has a label: spam=1, not spam=0")
print(f"   Model learns from these labels")
print(f"   ")
print(f"   If we had NO labels and just grouped similar emails together")
print(f"   → That would be UNSUPERVISED (clustering)")

print("\n" + "=" * 60)
print("   SUMMARY — Concepts in this codebase")
print("=" * 60)
concepts = [
    ("Class Imbalance",        "Line 20-30  — dataset creation"),
    ("Train-Test Split",       "Line 45     — train_test_split()"),
    ("Cross Validation",       "Line 52-58  — KFold, cross_val_score()"),
    ("Overfitting / Bias-Var", "Line 65-85  — depth comparison table"),
    ("L1 vs L2 Regularization","Line 92-110 — coef_ weights comparison"),
    ("Confusion Matrix",       "Line 118-128 — TP/TN/FP/FN breakdown"),
    ("Precision/Recall/F1/AUC","Line 130-140 — metrics comparison"),
    ("Classification",         "Line 145    — label output"),
    ("Supervised Learning",    "Line 152    — labeled dataset"),
]
for concept, location in concepts:
    print(f"   ✅ {concept:<25} → {location}")
print("=" * 60)
