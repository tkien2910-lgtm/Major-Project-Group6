"""
01_CLEAN_TRAIN.PY  —  GIAI DOAN 1 (Nguoi A phu trach)
=======================================================
Xu ly rieng file train.csv: dac trung thoi gian, xu ly missing, loai outlier,
gom nhom loai duong. KHONG dung segment_status.csv o buoc nay.

INTERFACE CONTRACT (cam ket dau ra de nguoi B, C dung duoc doc lap):
  File output: 'train_clean.csv'
  Bat buoc phai co cac cot khoa de giai doan 2, 3 join vao:
    - segment_id (int)  : id doan duong
    - date (str, dang YYYY-MM-DD) : ngay can du doan, DUNG DE giai doan 2
                                     loc lich su van toc TRUOC ngay nay
  Cac cot dac trung da xu ly xong:
    - length, max_velocity, street_level, hour, weekday,
      is_weekend, is_peak_hour, road_* (one-hot loai duong)
    - LOS (nhan, giu nguyen dang chu A-F, chua encode)
"""

import pandas as pd
import numpy as np

train = pd.read_csv('train.csv', parse_dates=['date'])
print(f"Doc train.csv: {train.shape}")

# ---- 1. Dac trung thoi gian ----
def period_to_hour(p):
    parts = p.replace('period_', '').split('_')
    return int(parts[0]) + int(parts[1]) / 60.0

train['hour'] = train['period'].apply(period_to_hour)
train['is_weekend'] = train['weekday'].isin([0, 6]).astype(int)
train['is_peak_hour'] = train['hour'].apply(
    lambda h: 1 if (6.5 <= h <= 8.5) or (16.5 <= h <= 18.5) else 0
)

# ---- 2. Xu ly missing: max_velocity thieu ~85%, dien theo trung vi cap duong ----
level_speed_map = train.groupby('street_level')['max_velocity'].median()
train['max_velocity'] = train.apply(
    lambda r: level_speed_map[r['street_level']] if pd.isna(r['max_velocity']) else r['max_velocity'],
    axis=1
)
train['max_velocity'] = train['max_velocity'].fillna(train['max_velocity'].median())

# ---- 3. Gom nhom loai duong hiem ----
main_road_types = ['tertiary', 'primary', 'secondary', 'unclassified', 'trunk',
                    'primary_link', 'trunk_link', 'secondary_link', 'tertiary_link',
                    'residential', 'motorway', 'motorway_link']
train['street_type_grouped'] = train['street_type'].apply(
    lambda t: t if t in main_road_types else 'other'
)
train = pd.get_dummies(train, columns=['street_type_grouped'], prefix='road', drop_first=True, dtype=int)

# ---- 4. Loai outlier theo IQR tren 'length' ----
Q1, Q3 = train['length'].quantile([0.25, 0.75])
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
before_n = len(train)
train = train[(train['length'] >= lower) & (train['length'] <= upper)]
print(f"Loai outlier 'length': {before_n} -> {len(train)} dong")

# ---- 5. Chon cot giu lai (BAT BUOC giu segment_id, date de giai doan sau join) ----
keep_cols = ['segment_id', 'date', 'length', 'max_velocity', 'street_level',
             'hour', 'weekday', 'is_weekend', 'is_peak_hour', 'LOS'] + \
            [c for c in train.columns if c.startswith('road_')]

train_clean = train[keep_cols].copy()
train_clean.to_csv('train_clean.csv', index=False)
print(f"Da luu 'train_clean.csv' | shape = {train_clean.shape}")
print(f"Cac cot: {list(train_clean.columns)}")
