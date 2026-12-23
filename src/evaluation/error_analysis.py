"""
ERROR_ANALYSIS.PY
=================
Phan tich loi sau hon cua RF / GB (va LSTM neu co) theo KHUNG GIO va KHU VUC (doan duong).
LSTM chi duoc dua vao khi y_pred_LSTM.npy ton tai va model.py chay SPLIT_MODE='random'
(cung tap test) -> neu khong thi chi phan tich RF / GB.

Doc:  dataset_processed.csv, dataset_meta.csv (tu fullclean.py),
      test_idx.npy, y_test.npy, y_pred_*.npy, class_names.json (tu model.py)
Xuat: error_by_time.png, error_by_area.png, error_tables.xlsx-like CSV:
      err_by_hour.csv, err_by_block.csv, err_by_weekday.csv,
      err_by_street_type.csv, err_by_street_level.csv, err_by_street.csv, err_by_segment.csv

Chi so cho moi nhom:
  n            : so mau test
  accuracy     : ti le doan dung
  mae_ordinal  : sai lech trung binh |du doan - thuc te| theo bac LOS (A=0..F=5)
  severe_rate  : ti le sai >= 2 bac (loi nang, vd thuc te B ma doan D)
  bias         : trung binh (du doan - thuc te); > 0 = doan nang hon thuc te (qua bi quan)
"""

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (
    PROCESSED_DATA, PROCESSED_META, SPLIT_TEST_IDX, SPLIT_Y_TEST,
    CLASS_NAMES_JSON, BEST_PARAMS_JSON, PREDICTIONS_DIR, TABLES_DIR, FIGURES_DIR, ensure_dirs
)

ensure_dirs()
plt.style.use('seaborn-v0_8-darkgrid')
MIN_N = 30            # nhom co it hon MIN_N mau test thi bo qua (qua nhieu)
MODELS = ['Random_Forest', 'Gradient_Boosting']
PRIMARY = 'Gradient_Boosting'   # mo hinh dung ve bieu do chinh

# ============================================================
# 0. GHEP DU LIEU TEST + METADATA + DU DOAN
# ============================================================
df = pd.read_csv(PROCESSED_DATA)
meta = pd.read_csv(PROCESSED_META)
assert len(df) == len(meta), "dataset_meta.csv lech dong voi dataset_processed.csv -> chay lai fullclean.py"

test_idx = np.load(SPLIT_TEST_IDX)
y_test = np.load(SPLIT_Y_TEST)
with open(CLASS_NAMES_JSON) as f:
    class_names = json.load(f)

# Them LSTM neu cung tap test (chi dung khi model.py chay SPLIT_MODE='random')
split_mode = 'random'
if BEST_PARAMS_JSON.exists():
    with open(BEST_PARAMS_JSON) as f:
        split_mode = json.load(f).get('split_mode', 'random')
lstm_pred_path = PREDICTIONS_DIR / 'y_pred_LSTM.npy'
if split_mode == 'random' and lstm_pred_path.exists() and len(np.load(lstm_pred_path)) == len(y_test):
    MODELS.append('LSTM')
print(f"Split mode: {split_mode} | Mo hinh phan tich: {MODELS}")

te = pd.concat([df.iloc[test_idx].reset_index(drop=True),
                meta.iloc[test_idx].reset_index(drop=True)], axis=1)
te = te.loc[:, ~te.columns.duplicated()]
te['y_true'] = y_test
for m in MODELS:
    te[f'pred_{m}'] = np.load(PREDICTIONS_DIR / f'y_pred_{m}.npy')

# CAP NHAT: fullclean.py ban moi da tu quy doi 'hour'/'weekday' sang gio VN NGAY TU
# BUOC TAO FEATURE (khong con la UTC nhu ban truoc) -> o day CHI can dung lai, KHONG
# duoc +7h lan nua (neu khong se bi quy doi 2 lan, lech thanh +14h).
te['local_hour'] = te['hour']
te['weekday_local'] = te['weekday']
te['hour_bin'] = np.floor(te['local_hour']).astype(int) % 24


def time_block(h):
    if 6 <= h < 9:    return '1. Sang cao diem (6-9h)'
    if 9 <= h < 16:   return '2. Ban ngay (9-16h)'
    if 16 <= h < 19:  return '3. Chieu cao diem (16-19h)'
    if 19 <= h < 23:  return '4. Toi (19-23h)'
    return '5. Dem khuya (23-6h)'


te['time_block'] = te['local_hour'].apply(time_block)
weekday_labels = {0: 'T2', 1: 'T3', 2: 'T4', 3: 'T5', 4: 'T6', 5: 'T7', 6: 'CN'}  # 0=Thu 2 ... 6=CN
te['weekday_lbl'] = te['weekday_local'].map(weekday_labels)

# street_type goc da bi one-hot -> lay lai tu metadata neu co, neu khong thi tu cot road_*
if 'street_type' not in te.columns:
    road_cols = [c for c in te.columns if c.startswith('road_')]
    te['street_type'] = te[road_cols].idxmax(axis=1).str.replace('road_', '') if road_cols else 'unknown'


def summarize(pred_col, by, min_n=MIN_N):
    d = te.assign(err=te[pred_col] - te['y_true'])
    d['correct'] = (d['err'] == 0).astype(int)
    d['severe'] = (d['err'].abs() >= 2).astype(int)
    d['abs_err'] = d['err'].abs()
    g = d.groupby(by).agg(n=('correct', 'size'), accuracy=('correct', 'mean'),
                          mae_ordinal=('abs_err', 'mean'), severe_rate=('severe', 'mean'),
                          bias=('err', 'mean'))
    return g[g['n'] >= min_n]


# ============================================================
# 1. BANG SO LIEU (luu CSV cho ca 2 mo hinh)
# ============================================================
groupings = {
    'hour': 'hour_bin', 'block': 'time_block', 'weekday': 'weekday_lbl',
    'street_type': 'street_type', 'street_level': 'street_level',
}
if 'street_name' in te.columns:
    groupings['street'] = 'street_name'
if 'segment_id' in te.columns:
    groupings['segment'] = 'segment_id'

tables = {}
for key, col in groupings.items():
    parts = []
    for m in MODELS:
        t = summarize(f'pred_{m}', col, MIN_N if key not in ('segment', 'street') else 10)
        t.columns = [f'{c}_{m}' if c != 'n' else c for c in t.columns]
        parts.append(t if not parts else t.drop(columns='n'))
    tab = pd.concat(parts, axis=1)
    tables[key] = tab
    tab.to_csv(TABLES_DIR / f'err_by_{key}.csv')

# ============================================================
# 2. IN TOM TAT RA MAN HINH
# ============================================================
p = PRIMARY
print(f"=== Mo hinh chinh: {p} | tong test = {len(te)} ===")
print("\n-- Theo khung gio --")
print(tables['block'][['n', f'accuracy_{p}', f'mae_ordinal_{p}', f'severe_rate_{p}', f'bias_{p}']].round(3))
hr = tables['hour'][f'accuracy_{p}']
print(f"\nGio doan TOT nhat : {hr.idxmax()}h ({hr.max():.3f}) | TE nhat: {hr.idxmin()}h ({hr.min():.3f})")
print("\n-- Theo cap duong (street_level) --")
print(tables['street_level'][['n', f'accuracy_{p}', f'severe_rate_{p}']].round(3))
print("\n-- Theo loai duong --")
print(tables['street_type'][['n', f'accuracy_{p}', f'severe_rate_{p}']].round(3))
if 'street' in tables:
    worst = tables['street'].sort_values(f'accuracy_{p}').head(10)
    print("\n-- 10 tuyen duong doan te nhat --")
    print(worst[['n', f'accuracy_{p}', f'bias_{p}']].round(3))

# ============================================================
# 3. BIEU DO THEO THOI GIAN
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(17, 10))

# (a) accuracy theo gio (2 mo hinh) + so mau
ax = axes[0, 0]
for m in MODELS:
    ax.plot(tables['hour'].index, tables['hour'][f'accuracy_{m}'], marker='o', label=m.replace('_', ' '))
ax.set_ylim(0, 1.05)
ax.set_xticks(range(0, 24))
ax.set_xlabel('Gio trong ngay (gio VN, UTC+7)'); ax.set_ylabel('Accuracy')
ax.set_title('Accuracy theo gio', fontweight='bold')
ax2 = ax.twinx(); ax2.grid(False)
ax2.bar(tables['hour'].index, tables['hour']['n'], alpha=0.15, color='gray')
ax2.set_ylabel('So mau test')
ax.legend(loc='lower left')

# (b) heatmap accuracy gio x thu
ax = axes[0, 1]
d = te.assign(correct=(te[f'pred_{p}'] == te['y_true']).astype(int))
cnt = d.pivot_table(index='weekday_lbl', columns='hour_bin', values='correct', aggfunc='size')
acc = d.pivot_table(index='weekday_lbl', columns='hour_bin', values='correct', aggfunc='mean').where(cnt >= 5)
acc = acc.reindex([weekday_labels[i] for i in range(7)])
sns.heatmap(acc, cmap='RdYlGn', vmin=0.3, vmax=1.0, ax=ax, cbar_kws={'label': 'Accuracy (o co >=5 mau)'})
ax.set_title(f'Accuracy theo Gio x Thu ({p.replace("_", " ")})', fontweight='bold')
ax.set_xlabel('Gio (gio VN)'); ax.set_ylabel('Thu')

# (c) accuracy + loi nang theo khung gio
ax = axes[1, 0]
b = tables['block']
x = np.arange(len(b)); w = 0.38
ax.bar(x - w/2, b[f'accuracy_{p}'], w, label='Accuracy', color='seagreen')
ax.bar(x + w/2, b[f'severe_rate_{p}'], w, label='Ti le loi nang (>=2 bac)', color='firebrick')
for i, (a_, s_) in enumerate(zip(b[f'accuracy_{p}'], b[f'severe_rate_{p}'])):
    ax.text(i - w/2, a_ + 0.01, f'{a_:.2f}', ha='center', fontsize=9)
    ax.text(i + w/2, s_ + 0.01, f'{s_:.2f}', ha='center', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([s.split('. ')[1] for s in b.index], rotation=15)
ax.set_ylim(0, 1.05); ax.legend()
ax.set_title('Do chinh xac va loi nang theo khung gio', fontweight='bold')

# (d) bias theo khung gio: doan nang hay nhe hon thuc te
ax = axes[1, 1]
cols = ['seagreen' if v <= 0 else 'firebrick' for v in b[f'bias_{p}']]
ax.bar(x, b[f'bias_{p}'], color=cols, edgecolor='black')
ax.axhline(0, color='black', lw=1)
ax.set_xticks(x); ax.set_xticklabels([s.split('. ')[1] for s in b.index], rotation=15)
ax.set_ylabel('Bias (du doan - thuc te, don vi bac LOS)')
ax.set_title('Xu huong sai: >0 = doan un tac hon thuc te, <0 = nhe hon', fontweight='bold')

plt.suptitle('PHAN TICH LOI THEO THOI GIAN', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'error_by_time.png', dpi=300)
plt.close()

# ============================================================
# 4. BIEU DO THEO KHU VUC / DOAN DUONG
# ============================================================
n_panels = 3
fig, axes = plt.subplots(1, n_panels, figsize=(20, 7))

for ax, key, title in [(axes[0], 'street_level', 'Theo cap duong (street_level)'),
                       (axes[1], 'street_type', 'Theo loai duong')]:
    t = tables[key].sort_values(f'accuracy_{p}')
    bars = ax.barh([str(i) for i in t.index], t[f'accuracy_{p}'], color='steelblue', edgecolor='black')
    for bar, n_ in zip(bars, t['n']):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{bar.get_width():.2f} (n={n_})', va='center', fontsize=8)
    ax.set_xlim(0, 1.15); ax.set_xlabel('Accuracy')
    ax.set_title(title, fontweight='bold')

ax = axes[2]
key = 'street' if 'street' in tables else ('segment' if 'segment' in tables else None)
if key:
    t = tables[key].sort_values(f'accuracy_{p}').head(15)[::-1]
    labels = [str(i)[:28] for i in t.index]
    ax.barh(labels, t[f'accuracy_{p}'], color='firebrick', edgecolor='black')
    for i, (a_, n_) in enumerate(zip(t[f'accuracy_{p}'], t['n'])):
        ax.text(a_ + 0.01, i, f'{a_:.2f} (n={n_})', va='center', fontsize=8)
    ax.set_xlim(0, 1.15); ax.set_xlabel('Accuracy')
    ax.set_title(f'15 {"tuyen duong" if key=="street" else "doan duong"} doan te nhat', fontweight='bold')
else:
    ax.axis('off')
    ax.text(0.5, 0.5, 'Thieu street_name / segment_id\n(chay lai fullclean.py)', ha='center')

plt.suptitle('PHAN TICH LOI THEO KHU VUC / DOAN DUONG', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'error_by_area.png', dpi=300)
plt.close()

print("\nDa luu: error_by_time.png, error_by_area.png, err_by_*.csv")

# ============================================================
# 5. PHAN TICH THEO VI TRI DIA LY (dung toa do lat/long tu train.csv)
# ============================================================
geo_cols = ['lat_snode', 'long_snode', 'lat_enode', 'long_enode']
if all(c in te.columns for c in geo_cols):
    te['lat'] = (te['lat_snode'] + te['lat_enode']) / 2
    te['lon'] = (te['long_snode'] + te['long_enode']) / 2
    g = te.dropna(subset=['lat', 'lon']).copy()

    # (i) Vanh dai theo khoang cach den trung tam (Ben Thanh ~ 10.7725N, 106.6980E)
    C_LAT, C_LON = 10.7725, 106.6980
    dy = (g['lat'] - C_LAT) * 111.0
    dx = (g['lon'] - C_LON) * 111.0 * np.cos(np.radians(C_LAT))
    g['dist_km'] = np.sqrt(dx**2 + dy**2)
    g['ring'] = pd.cut(g['dist_km'], [0, 3, 6, 10, 15, 1000],
                       labels=['0-3km', '3-6km', '6-10km', '10-15km', '>15km'])

    # (ii) Luoi o vuong ~2.2km (0.02 do)
    CELL = 0.02
    g['cell_lat'] = (np.floor(g['lat'] / CELL) * CELL).round(3)
    g['cell_lon'] = (np.floor(g['lon'] / CELL) * CELL).round(3)
    g['correct'] = (g[f'pred_{p}'] == g['y_true']).astype(int)
    g['err'] = g[f'pred_{p}'] - g['y_true']
    g['severe'] = (g['err'].abs() >= 2).astype(int)

    ring_tab = g.groupby('ring', observed=True).agg(n=('correct', 'size'), accuracy=('correct', 'mean'),
                                                      severe_rate=('severe', 'mean'), bias=('err', 'mean'))
    ring_tab.to_csv(TABLES_DIR / 'err_by_ring.csv')
    grid_tab = g.groupby(['cell_lat', 'cell_lon']).agg(n=('correct', 'size'), accuracy=('correct', 'mean'),
                                                        severe_rate=('severe', 'mean'), bias=('err', 'mean')).reset_index()
    grid_tab.to_csv(TABLES_DIR / 'err_by_grid.csv', index=False)

    print("\n-- Theo khoang cach den trung tam --")
    print(ring_tab.round(3))

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    # (a) accuracy theo o luoi
    min_cell = 20
    while min_cell > 3 and (grid_tab['n'] >= min_cell).sum() < 4:   # it o dat nguong -> ha nguong
        min_cell //= 2
    gt = grid_tab[grid_tab['n'] >= min_cell]
    piv = gt.pivot(index='cell_lat', columns='cell_lon', values='accuracy').sort_index(ascending=False)
    sns.heatmap(piv, cmap='RdYlGn', vmin=0.4, vmax=1.0, ax=axes[0], cbar_kws={'label': 'Accuracy'})
    axes[0].set_title(f'Accuracy theo o luoi ~2.2km (o co >={min_cell} mau)', fontweight='bold')
    axes[0].set_xlabel('Kinh do'); axes[0].set_ylabel('Vi do')
    # (b) bias theo o luoi
    pivb = gt.pivot(index='cell_lat', columns='cell_lon', values='bias').sort_index(ascending=False)
    sns.heatmap(pivb, cmap='coolwarm', center=0, ax=axes[1], cbar_kws={'label': 'Bias (>0: doan un tac hon thuc te)'})
    axes[1].set_title('Xu huong sai theo o luoi', fontweight='bold')
    axes[1].set_xlabel('Kinh do'); axes[1].set_ylabel('')
    # (c) accuracy theo vanh dai
    bars = axes[2].bar(ring_tab.index.astype(str), ring_tab['accuracy'], color='steelblue', edgecolor='black')
    for b_, n_, sv in zip(bars, ring_tab['n'], ring_tab['severe_rate']):
        axes[2].text(b_.get_x() + b_.get_width()/2, b_.get_height() + 0.01,
                     f'{b_.get_height():.2f}\nn={n_}\nnang={sv:.2f}', ha='center', fontsize=9)
    axes[2].set_ylim(0, 1.15); axes[2].set_ylabel('Accuracy')
    axes[2].set_title('Accuracy theo khoang cach den trung tam', fontweight='bold')
    plt.suptitle('PHAN TICH LOI THEO VI TRI DIA LY', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'error_by_geo.png', dpi=300)
    plt.close()
    print("Da luu: error_by_geo.png, err_by_ring.csv, err_by_grid.csv")
else:
    print("\n(Bo qua phan dia ly: dataset_meta.csv thieu cot toa do -> chay lai fullclean.py)")
