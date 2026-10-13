"""
FULLCLEAN.PY
============
Tien xu ly du lieu cho bai toan: Traffic Flow Prediction for Urban Transportation
(Du doan Level of Service - LOS - cua tung doan duong theo thoi gian)

Nguon du lieu:
- train.csv          : nhan LOS (A-F) cho tung (segment_id, date, weekday, period)
                        + thuoc tinh tinh (chieu dai, van toc toi da, cap duong...)
- segment_status.csv  : lich su van toc do duoc (GPS probe) theo thoi gian cho tung segment
- segments.csv        : thong tin chi tiet cac doan duong (topology)
- streets.csv         : thong tin cap duong (tham chieu)

Output: dataset_processed.csv (du lieu da encode, san sang cho model.py)
"""

import pandas as pd
import numpy as np

RANDOM_STATE = 40

# ============================================================
# 1. DOC DU LIEU
# ============================================================
train = pd.read_csv('train.csv', parse_dates=['date'])
seg_status = pd.read_csv('segment_status.csv', parse_dates=['updated_at'])

print(f"train.csv: {train.shape}")
print(f"segment_status.csv: {seg_status.shape}")

# ============================================================
# 2. FEATURE THOI GIAN (tu cot 'period' va 'weekday')
#    period co dang 'period_H_MM' -> quy doi thanh gio trong ngay (0-23.5)
# ============================================================
def period_to_hour(p):
    parts = p.replace('period_', '').split('_')
    h = int(parts[0])
    m = int(parts[1])
    return h + m / 60.0

train['hour'] = train['period'].apply(period_to_hour)
train['is_weekend'] = train['weekday'].isin([5, 6]).astype(int)  # dataset: 0=Thu 2 ... 5=Thu 7, 6=CN (da doi chieu voi cot date)
train['is_peak_hour'] = train['hour'].apply(
    lambda h: 1 if (6.5 <= h <= 8.5) or (16.5 <= h <= 18.5) else 0
)

# ============================================================
# 3. FEATURE TU LICH SU VAN TOC (segment_status.csv)
#    Voi moi segment_id, tinh cac chi so thong ke van toc lich su
#    -> dai dien cho "muc do luu thong thuong xuyen" cua doan duong do
# ============================================================
vel_stats = seg_status.groupby('segment_id')['velocity'].agg(
    hist_vel_mean='mean',
    hist_vel_std='std',
    hist_vel_min='min',
    hist_vel_max='max',
    hist_vel_count='count'
).reset_index()
vel_stats['hist_vel_std'] = vel_stats['hist_vel_std'].fillna(0)

train = train.merge(vel_stats, on='segment_id', how='left')

# Segment khong co lich su van toc (hiem) -> dien bang trung vi toan bo
for col in ['hist_vel_mean', 'hist_vel_std', 'hist_vel_min', 'hist_vel_max', 'hist_vel_count']:
    train[col] = train[col].fillna(train[col].median())

# ============================================================
# 4. XU LY GIA TRI THIEU
#    max_velocity thieu ~85% -> khong dung truc tiep, thay bang
#    van toc gioi han trung binh theo cap duong (street_level)
# ============================================================
level_speed_map = train.groupby('street_level')['max_velocity'].median()
train['max_velocity'] = train.apply(
    lambda r: level_speed_map[r['street_level']] if pd.isna(r['max_velocity']) else r['max_velocity'],
    axis=1
)
train['max_velocity'] = train['max_velocity'].fillna(train['max_velocity'].median())

# street_name thieu 1 dong -> khong dung lam feature nen bo qua, khong can xu ly

# ============================================================
# 5. GOM NHOM STREET_TYPE (loai bo cac nhom qua hiem: POI, khong phai duong)
#    Chi giu nhom duong giao thong chinh, con lai gop vao 'other'
# ============================================================
main_road_types = ['tertiary', 'primary', 'secondary', 'unclassified', 'trunk',
                    'primary_link', 'trunk_link', 'secondary_link', 'tertiary_link',
                    'residential', 'motorway', 'motorway_link']
train['street_type_grouped'] = train['street_type'].apply(
    lambda t: t if t in main_road_types else 'other'
)

# ============================================================
# 6. ENCODE BIEN PHAN LOAI
# ============================================================
# One-hot cho loai duong
df_encoded = pd.get_dummies(train, columns=['street_type_grouped'], prefix='road', drop_first=True, dtype=int)

# street_level da la so nguyen thu bac (1=lon nhat) -> giu nguyen (ordinal)

# ============================================================
# 7. CHON FEATURE CUOI CUNG
# ============================================================
feature_cols = [
    'length', 'max_velocity', 'street_level',
    'hour', 'weekday', 'is_weekend', 'is_peak_hour',
    'hist_vel_mean', 'hist_vel_std', 'hist_vel_min', 'hist_vel_max', 'hist_vel_count',
] + [c for c in df_encoded.columns if c.startswith('road_')]

target_col = 'LOS'

final_df = df_encoded[feature_cols + [target_col]].copy()

# Loai outlier ro ret ve length (dung IQR, tuong tu du an truoc)
Q1 = final_df['length'].quantile(0.25)
Q3 = final_df['length'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
before_n = len(final_df)
final_df = final_df[(final_df['length'] >= lower) & (final_df['length'] <= upper)]
print(f"Loai outlier theo 'length' (IQR): {before_n} -> {len(final_df)} dong")

# Metadata di kem (KHONG dung lam feature) de phan tich loi theo khu vuc / doan duong.
# Giu cung thu tu dong voi dataset_processed.csv.
meta_cols = [c for c in ['segment_id', 'street_name', 'street_type', 'date', 'period',
                          'lat_snode', 'long_snode', 'lat_enode', 'long_enode'] if c in df_encoded.columns]
df_encoded.loc[final_df.index, meta_cols].to_csv('dataset_meta.csv', index=False)

final_df.to_csv('dataset_processed.csv', index=False)
print(f"\nDa luu du lieu sach vao 'dataset_processed.csv' | shape = {final_df.shape}")
print("\nPhan bo nhan LOS:")
print(final_df['LOS'].value_counts())
