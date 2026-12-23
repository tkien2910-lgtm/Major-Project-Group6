"""
DIAGRAM.PY
==========
Truc quan hoa du lieu va ket qua mo hinh cho bai toan Traffic Flow Prediction (LOS).
Tao ra:
  1. los_distribution.png        - Phan bo nhan LOS (mat can bang du lieu)
  2. confusion_matrices.png      - Ma tran nham lan cua RF, Gradient Boosting (va LSTM neu co)
  3. feature_importance.png      - Muc do quan trong cua dac trung (Random Forest)
  4. model_comparison.png        - So sanh Accuracy/Precision/Recall/F1 giua cac mo hinh (RF, GB, LSTM)
  5. traffic_by_time.png         - LOS trung binh (so hoa A=0..F=5) theo gio va thu trong tuan
  6. lstm_training_curve.png     - Duong hoc cua LSTM (chi ve khi co lstm_history.csv)
"""

import pandas as pd
import numpy as np
import json
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (
    PROCESSED_DATA, RAW_TRAIN, SPLIT_Y_TEST, CLASS_NAMES_JSON,
    MODEL_RESULTS_JSON, FEATURE_IMPORTANCE_CSV, PREDICTIONS_DIR,
    TABLES_DIR, FIGURES_DIR, ensure_dirs
)

ensure_dirs()
plt.style.use('seaborn-v0_8-darkgrid')

# ============================================================
# 0. DOC DU LIEU
# ============================================================
df = pd.read_csv(PROCESSED_DATA)
train_raw = pd.read_csv(RAW_TRAIN)

y_test = np.load(SPLIT_Y_TEST)
with open(CLASS_NAMES_JSON) as f:
    class_names = json.load(f)
with open(MODEL_RESULTS_JSON) as f:
    results = json.load(f)
# Chi ve cac mo hinh vua co metric vua co file du doan (RF, GB, LSTM neu da chay lstm_model.py)
model_names = [n for n in results if (PREDICTIONS_DIR / f"y_pred_{n.replace(' ', '_')}.npy").exists()]
preds = {n: np.load(PREDICTIONS_DIR / f"y_pred_{n.replace(' ', '_')}.npy") for n in model_names}
feat_imp = pd.read_csv(FEATURE_IMPORTANCE_CSV, index_col=0)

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
plt.savefig(FIGURES_DIR / 'los_distribution.png', dpi=300)
plt.close()

# ============================================================
# 2. CONFUSION MATRIX
# ============================================================
fig, axes = plt.subplots(1, len(model_names), figsize=(7 * len(model_names), 6))
axes = np.atleast_1d(axes)
for ax, (name, y_pred) in zip(axes, preds.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names,
                yticklabels=class_names, ax=ax, cbar=False)
    ax.set_title(f'{name}\nAccuracy = {results[name]["accuracy"]:.3f}', fontweight='bold')
    ax.set_xlabel('Du doan (Predicted)')
    ax.set_ylabel('Thuc te (Actual)')

plt.suptitle('Ma tran nham lan - Du doan Level of Service', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'confusion_matrices.png', dpi=300)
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
plt.savefig(FIGURES_DIR / 'feature_importance.png', dpi=300)
plt.close()

# ============================================================
# 4. SO SANH MO HINH
# ============================================================
metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
metric_labels = ['Accuracy', 'Precision\n(macro)', 'Recall\n(macro)', 'F1-score\n(macro)']
x = np.arange(len(metrics))
width = 0.8 / len(model_names)
fig, ax = plt.subplots(figsize=(10, 6))
for i, name in enumerate(model_names):
    vals = [results[name][m] for m in metrics]
    bars = ax.bar(x + (i - (len(model_names) - 1) / 2) * width, vals, width, label=name)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(metric_labels)
ax.set_ylim(0, 1.0)
ax.set_ylabel('Diem so')
ax.set_title('So sanh hieu suat: ' + ' vs '.join(model_names), fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'model_comparison.png', dpi=300)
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
# 'period' la gio UTC -> doi sang gio Viet Nam (UTC+7) chi de ve bieu do cho dung nghia (feature mo hinh khong doi)
local_h = train_raw['hour'] + 7
train_raw['weekday_local'] = (train_raw['weekday'] + (local_h >= 24).astype(int)) % 7
train_raw['hour_bin'] = np.floor(local_h).astype(int) % 24   # floor: 23:30 -> gio 23 (khong bi gop vao gio 0)

pivot = train_raw.pivot_table(index='weekday_local', columns='hour_bin', values='los_score', aggfunc='mean')
pivot_n = train_raw.pivot_table(index='weekday_local', columns='hour_bin', values='los_score', aggfunc='count')
# SUA LOI: khung 0-4h VN sinh ra tu rollover cua UTC 17-23h (phan du lieu thua nhat) -> nhieu o chi
# co 1-20 mau, 1 dong bat thuong du nhuom ca o do dam (nhieu thong ke, khong phai quy luat that).
# Che cac o co < MIN_SAMPLES mau (hien thi xam), giong cach da lam voi error_by_road_type.png.
MIN_SAMPLES = 30
n_masked = int(((pivot_n < MIN_SAMPLES) & pivot_n.notna()).sum().sum())
print(f"traffic_by_time: che {n_masked} o co duoi {MIN_SAMPLES} mau")
pivot = pivot.where(pivot_n >= MIN_SAMPLES)
weekday_labels = ['T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'CN']  # dataset: 0=Thu 2 ... 6=CN (da doi chieu voi cot date)
pivot.index = [weekday_labels[i] for i in pivot.index]

fig, ax = plt.subplots(figsize=(16, 5))
sns.heatmap(pivot, cmap='RdYlGn_r', annot=False, cbar_kws={'label': 'Muc do un tac trung binh (0=A tot nhat, 5=F tac nghen)'}, ax=ax)
ax.set_title(f'Muc do un tac trung binh theo Gio va Thu trong tuan (o xam = thieu du lieu hoac < {MIN_SAMPLES} mau)', fontsize=13, fontweight='bold')
ax.set_xlabel('Gio trong ngay (gio VN, UTC+7)')
ax.set_ylabel('Thu trong tuan')
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'traffic_by_time.png', dpi=300)
plt.close()

# ============================================================
# 6. DUONG HOC CUA LSTM (neu da chay lstm_model.py)
# ============================================================
lstm_hist_path = TABLES_DIR / 'lstm_history.csv'
if lstm_hist_path.exists():
    hist = pd.read_csv(lstm_hist_path)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(hist['epoch'], hist['train_loss'], marker='o', color='firebrick')
    ax[0].set_title('LSTM - Train loss', fontweight='bold'); ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Loss')
    ax[1].plot(hist['epoch'], hist['val_acc'], marker='o', label='Val accuracy')
    ax[1].plot(hist['epoch'], hist['val_f1_macro'], marker='s', label='Val F1-macro')
    best = hist['val_f1_macro'].idxmax()
    ax[1].axvline(hist.loc[best, 'epoch'], color='gray', ls='--', label=f"Best epoch = {int(hist.loc[best, 'epoch'])}")
    ax[1].set_title('LSTM - Validation', fontweight='bold'); ax[1].set_xlabel('Epoch'); ax[1].legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'lstm_training_curve.png', dpi=300)
    plt.close()

print(f"Da luu bieu do vao {FIGURES_DIR} cho cac mo hinh: {model_names} "
      "(los_distribution, confusion_matrices, feature_importance, model_comparison, traffic_by_time"
      + (", lstm_training_curve)" if lstm_hist_path.exists() else ")"))
