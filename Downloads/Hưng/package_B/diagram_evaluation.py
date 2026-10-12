"""
DIAGRAM_EVALUATION.PY  —  BIEU DO DANH GIA MO HINH (Nguoi B phu trach)
=========================================================================
Cac bieu do trong file nay CAN ket qua tu compare_models.py da chay xong
(model_results.json, y_test.npy, y_pred_*.npy, class_names.json).
Nguoi B chi ve bieu do, KHONG duoc tu y doi lai cach tinh metric (da
thong nhat trong model_rf.py / model_gb.py / compare_models.py).

Output: confusion_matrices.png, model_comparison.png
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

plt.style.use('seaborn-v0_8-darkgrid')

y_test = np.load('y_test.npy')
y_pred_rf = np.load('y_pred_Random_Forest.npy')
y_pred_gb = np.load('y_pred_Gradient_Boosting.npy')
with open('class_names.json') as f:
    class_names = json.load(f)
with open('model_results.json') as f:
    results = json.load(f)

# ============================================================
# 1. CONFUSION MATRIX (2 mo hinh canh nhau)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, (name, y_pred) in zip(axes, [('Random Forest', y_pred_rf), ('Gradient Boosting', y_pred_gb)]):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names,
                yticklabels=class_names, ax=ax, cbar=False)
    ax.set_title(f'{name}\nAccuracy = {results[name]["accuracy"]:.3f}', fontweight='bold')
    ax.set_xlabel('Du doan (Predicted)')
    ax.set_ylabel('Thuc te (Actual)')

plt.suptitle('Ma tran nham lan - Du doan Level of Service', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300)
plt.close()

# ============================================================
# 2. SO SANH MO HINH (4 chi so)
# ============================================================
metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
metric_labels = ['Accuracy', 'Precision\n(macro)', 'Recall\n(macro)', 'F1-score\n(macro)']
model_names = list(results.keys())

x = np.arange(len(metrics))
width = 0.35
fig, ax = plt.subplots(figsize=(10, 6))
for i, name in enumerate(model_names):
    vals = [results[name][m] for m in metrics]
    bars = ax.bar(x + (i - 0.5) * width, vals, width, label=name)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(metric_labels)
ax.set_ylim(0, 1.0)
ax.set_ylabel('Diem so')
ax.set_title('So sanh hieu suat: Random Forest vs Gradient Boosting', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300)
plt.close()

print("Da luu: confusion_matrices.png, model_comparison.png")
