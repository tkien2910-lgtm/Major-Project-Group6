"""
MODEL_RF.PY  —  RANDOM FOREST (Nguoi A phu trach)
====================================================
Huan luyen va danh gia RIENG mo hinh Random Forest. Doc lap voi model_gb.py
- co the chay/sua/tune ma khong anh huong phan cua Nguoi B.

INTERFACE CONTRACT:
  Import get_train_test_split() tu data_split.py (KHONG tu viet lai split)
  Output: 'rf_results.json', 'y_pred_Random_Forest.npy',
          'feature_importance.csv', 'y_test.npy' (luu 1 lan, dung chung)
"""

import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, classification_report)
from data_split import get_train_test_split

X_train, X_test, y_train, y_test, class_names = get_train_test_split()
np.save('y_test.npy', y_test)  # luu 1 lan de model_gb.py / compare_models.py dung chung

print(f"Train: {X_train.shape} | Test: {X_test.shape}")

# ---- Huan luyen Random Forest ----
# Nguoi A co the tu do tune cac tham so nay ma khong anh huong Nguoi B
rf = RandomForestClassifier(
    n_estimators=300, max_depth=18, min_samples_leaf=2,
    class_weight='balanced', random_state=40, n_jobs=-1
)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print("\n" + "=" * 60)
print("RANDOM FOREST - KET QUA")
print("=" * 60)
print(f"Accuracy           : {acc:.4f}")
print(f"Precision (macro)  : {prec:.4f}")
print(f"Recall (macro)     : {rec:.4f}")
print(f"F1-score (macro)   : {f1_macro:.4f}")
print(f"F1-score (weighted): {f1_weighted:.4f}")
print("\nBao cao chi tiet:")
print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

# ---- Feature importance (dac quyen cua Random Forest) ----
import pandas as pd
importance = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
importance.to_csv('feature_importance.csv', header=['importance'])
print("Top 10 dac trung quan trong nhat:")
print(importance.head(10))

# ---- Luu ket qua de Nguoi C tong hop ----
np.save('y_pred_Random_Forest.npy', y_pred)
with open('rf_results.json', 'w') as f:
    json.dump({
        'model': 'Random Forest',
        'accuracy': acc, 'precision_macro': prec, 'recall_macro': rec,
        'f1_macro': f1_macro, 'f1_weighted': f1_weighted,
        'params': rf.get_params()
    }, f, indent=2, default=str)

print("\nDa luu: rf_results.json, y_pred_Random_Forest.npy, feature_importance.csv")
