"""
DIAGRAM_EDA.PY  —  BIEU DO KHAM PHA DU LIEU (Nguoi A phu trach)
==================================================================
Cac bieu do trong file nay CHI can dataset/train.csv, KHONG can cho model
chay xong -> Nguoi A co the ve bieu do NGAY TU DAU, song song voi luc
Nguoi B/C dang huan luyen mo hinh, khong phai cho.

Output: los_distribution.png, traffic_by_time.png
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-darkgrid')
order = ['A', 'B', 'C', 'D', 'E', 'F']

df = pd.read_csv('dataset_processed.csv')
train_raw = pd.read_csv('train.csv')

# ============================================================
# 1. PHAN BO NHAN LOS (truoc / sau xu ly outlier)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
colors = sns.color_palette('RdYlGn_r', 6)

sns.countplot(x='LOS', data=train_raw, order=order, hue='LOS', palette=colors, legend=False, ax=axes[0])
axes[0].set_title('Phan bo LOS - Truoc xu ly (toan bo train.csv)', fontweight='bold')
axes[0].set_xlabel('Level of Service')
axes[0].set_ylabel('So luong')
for p in axes[0].patches:
    axes[0].annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width()/2, p.get_height()),
                      ha='center', va='bottom', fontsize=9)

sns.countplot(x='LOS', data=df, order=order, hue='LOS', palette=colors, legend=False, ax=axes[1])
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
# 2. LOS TRUNG BINH THEO GIO VA THU TRONG TUAN (heatmap)
# ============================================================
los_score_map = {c: i for i, c in enumerate(order)}
train_raw['los_score'] = train_raw['LOS'].map(los_score_map)

def period_to_hour(p):
    parts = p.replace('period_', '').split('_')
    return int(parts[0]) + int(parts[1]) / 60.0

train_raw['hour'] = train_raw['period'].apply(period_to_hour)
train_raw['hour_bin'] = train_raw['hour'].round().astype(int) % 24

pivot = train_raw.pivot_table(index='weekday', columns='hour_bin', values='los_score', aggfunc='mean')
weekday_labels = ['CN', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7']
pivot.index = [weekday_labels[i] for i in pivot.index]

fig, ax = plt.subplots(figsize=(16, 5))
sns.heatmap(pivot, cmap='RdYlGn_r', annot=False,
            cbar_kws={'label': 'Muc do un tac trung binh (0=A tot nhat, 5=F tac nghen)'}, ax=ax)
ax.set_title('Muc do un tac trung binh theo Gio va Thu trong tuan', fontsize=14, fontweight='bold')
ax.set_xlabel('Gio trong ngay')
ax.set_ylabel('Thu trong tuan')
plt.tight_layout()
plt.savefig('traffic_by_time.png', dpi=300)
plt.close()

print("Da luu: los_distribution.png, traffic_by_time.png")
