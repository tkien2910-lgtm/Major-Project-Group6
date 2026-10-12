"""
MODEL_GB.PY  —  GRADIENT BOOSTING (Nguoi B phu trach)
========================================================
Huan luyen va danh gia RIENG mo hinh Gradient Boosting. Doc lap voi
model_rf.py - co the chay/sua/tune ma khong anh huong phan cua Nguoi A.

INTERFACE CONTRACT:
  Import get_train_test_split() tu data_split.py (KHONG tu viet lai split)
  Output: 'gb_results.json', 'y_pred_Gradient_Boosting.npy'
"""

import json
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, classification_report)
from data_split import get_train_test_split

X_train, X_test, y_train, y_test, class_names = get_train_test_split()

print(f"Train: {X_train.shape} | Test: {X_test.shape}")

# ---- Huan luyen Gradient Boosting ----
# Nguoi B co the tu do tune cac tham so nay ma khong anh huong Nguoi A
gb = GradientBoostingClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.1, random_state=40
)
gb.fit(X_train, y_train)
y_pred = gb.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print("\n" + "=" * 60)
print("GRADIENT BOOSTING - KET QUA")
print("=" * 60)
print(f"Accuracy           : {acc:.4f}")
print(f"Precision (macro)  : {prec:.4f}")
print(f"Recall (macro)     : {rec:.4f}")
print(f"F1-score (macro)   : {f1_macro:.4f}")
print(f"F1-score (weighted): {f1_weighted:.4f}")
print("\nBao cao chi tiet:")
print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

# ---- Luu ket qua de Nguoi C tong hop ----
np.save('y_pred_Gradient_Boosting.npy', y_pred)
with open('gb_results.json', 'w') as f:
    json.dump({
        'model': 'Gradient Boosting',
        'accuracy': acc, 'precision_macro': prec, 'recall_macro': rec,
        'f1_macro': f1_macro, 'f1_weighted': f1_weighted,
        'params': gb.get_params()
    }, f, indent=2, default=str)

print("\nDa luu: gb_results.json, y_pred_Gradient_Boosting.npy")
