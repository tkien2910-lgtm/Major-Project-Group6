"""
DIAGRAM.PY
==========
Truc quan hoa du lieu va ket qua mo hinh cho bai toan Traffic Flow Prediction (LOS).
Tao ra:
  1. los_distribution.png        - Phan bo nhan LOS (mat can bang du lieu)
  2. confusion_matrices.png      - Ma tran nham lan cua RF va Gradient Boosting
  3. feature_importance.png      - Muc do quan trong cua dac trung (Random Forest)
  4. model_comparison.png        - So sanh Accuracy/Precision/Recall/F1 giua 2 mo hinh
  5. traffic_by_time.png         - LOS trung binh (so hoa A=0..F=5) theo gio va thu trong tuan
"""

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

plt.style.use('seaborn-v0_8-darkgrid')

# ============================================================
# 0. DOC DU LIEU
# ============================================================
df = pd.read_csv('dataset_processed.csv')
train_raw = pd.read_csv('train.csv')

y_test = np.load('y_test.npy')
y_pred_rf = np.load('y_pred_Random_Forest.npy')
y_pred_gb = np.load('y_pred_Gradient_Boosting.npy')
with open('class_names.json') as f:
    class_names = json.load(f)
with open('model_results.json') as f:
    results = json.load(f)
feat_imp = pd.read_csv('feature_importance.csv', index_col=0)

# ============================================================
# 1. PHAN BO NHAN LOS
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
order = ['A', 'B', 'C', 'D', 'E', 'F']
colors = sns.color_palette('RdYlGn_r', 6)

sns.countplot(x='LOS', data=train_raw, order=order, palette=colors, ax=axes[0])
axes[0].set_title('Phan bo LOS - Truoc xu ly (toan bo train.csv)', fontweight='bold')
axes[0].set_xlabel('Level of Service')
axes[0].set_ylabel('So luong')
for p in axes[0].patches:
    axes[0].annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width()/2, p.get_height()),
                      ha='center', va='bottom', fontsize=9)

sns.countplot(x='LOS', data=df, order=order, palette=colors, ax=axes[1])
axes[1].set_title('Phan bo LOS - Sau xu ly (dataset_processed.csv)', fontweight='bold')
axes[1].set_xlabel('Level of Service')
axes[1].set_ylabel('So luong')
for p in axes[1].patches:
    axes[1].annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width()/2, p.get_height()),
                      ha='center', va='bottom', fontsize=9)

plt.suptitle('Muc do mat can bang du lieu (Class Imbalance) cua nhan LOS', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('los_distribution.png', dpi=300)
plt.close()

# ============================================================
# 2. CONFUSION MATRIX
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
# 3. FEATURE IMPORTANCE
# ============================================================
fig, ax = plt.subplots(figsize=(10, 8))
top_feat = feat_imp.head(15).sort_values('importance')
bars = ax.barh(top_feat.index, top_feat['importance'], color='seagreen', edgecolor='black')
for bar in bars:
    ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2, f'{bar.get_width():.3f}',
            va='center', fontsize=9)
ax.set_title('Muc do quan trong cua dac trung (Random Forest)', fontsize=14, fontweight='bold')
ax.set_xlabel('Feature Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300)
plt.close()

# ============================================================
# 4. SO SANH MO HINH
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

# ============================================================
# 5. LOS TRUNG BINH THEO GIO VA THU TRONG TUAN (heatmap)
# ============================================================
los_score_map = {c: i for i, c in enumerate(order)}  # A=0 (tot nhat) ... F=5 (tac nghen)
train_raw['los_score'] = train_raw['LOS'].map(los_score_map)

def period_to_hour(p):
    parts = p.replace('period_', '').split('_')
    return int(parts[0]) + int(parts[1]) / 60.0

train_raw['hour'] = train_raw['period'].apply(period_to_hour)
train_raw['hour_bin'] = np.floor(train_raw['hour']).astype(int) % 24  # floor: 23:30 -> gio 23 (khong bi gop vao gio 0)

pivot = train_raw.pivot_table(index='weekday', columns='hour_bin', values='los_score', aggfunc='mean')
weekday_labels = ['T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'CN']  # dataset: 0=Thu 2 ... 6=CN (da doi chieu voi cot date)
pivot.index = [weekday_labels[i] for i in pivot.index]

fig, ax = plt.subplots(figsize=(16, 5))
sns.heatmap(pivot, cmap='RdYlGn_r', annot=False, cbar_kws={'label': 'Muc do un tac trung binh (0=A tot nhat, 5=F tac nghen)'}, ax=ax)
ax.set_title('Muc do un tac trung binh theo Gio va Thu trong tuan', fontsize=14, fontweight='bold')
ax.set_xlabel('Gio trong ngay')
ax.set_ylabel('Thu trong tuan')
plt.tight_layout()
plt.savefig('traffic_by_time.png', dpi=300)
plt.close()

print("Da luu 5 bieu do: los_distribution.png, confusion_matrices.png, feature_importance.png, "
      "model_comparison.png, traffic_by_time.png")
