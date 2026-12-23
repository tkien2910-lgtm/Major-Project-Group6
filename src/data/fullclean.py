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

Output: dataset_processed.csv (du lieu da encode, san sang cho model.py / lstm_model.py)
        dataset_meta.csv      (segment_id, street_name, date, period, toa do... - KHONG phai feature;
                               cung thu tu dong voi dataset_processed.csv, dung cho group split,
                               chuoi van toc cua LSTM va error_analysis.py)

LUU Y: 'period' trong train.csv la gio UTC (dinh un tac o 23-0h va 9-11h UTC = 6-8h va 16-18h gio VN),
nen 'hour' / 'is_peak_hour' o day tinh theo UTC. Xem README muc "Van de da biet".
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (
    CONFIG, RAW_TRAIN, RAW_SEG_STATUS, PROCESSED_DATA, PROCESSED_META, ensure_dirs
)

ensure_dirs()
RANDOM_STATE = CONFIG['random_state']

# ============================================================
# 1. DOC DU LIEU
# ============================================================
train = pd.read_csv(RAW_TRAIN, parse_dates=['date'])
seg_status = pd.read_csv(RAW_SEG_STATUS, parse_dates=['updated_at'])

print(f"train.csv: {train.shape}")
print(f"segment_status.csv: {seg_status.shape}")

# ============================================================
# 2. FEATURE THOI GIAN - DA SUA (ban truoc bi 2 loi nghiem trong, xem README muc 6)
#    (a) 'period' la gio UTC, khong phai gio VN -> phai +7h moi ra gio dia phuong
#    (b) 13,2% dong co gio UTC >= 17h -> sang NGAY HOM SAU theo gio VN, lam lech
#        ca 'date' va 'weekday' cho nhung dong nay neu khong xu ly rollover
# ============================================================
def period_to_hour(p):
    parts = p.replace('period_', '').split('_')
    h = int(parts[0])
    m = int(parts[1])
    return h + m / 60.0

train['hour_utc'] = train['period'].apply(period_to_hour)
# Thoi diem UTC CHINH XAC cua moi dong (dung lam moc "nhan qua" khi tinh hist_vel_*)
train['utc_ts'] = train['date'] + pd.to_timedelta(train['hour_utc'], unit='h')
# Quy doi sang gio dia phuong VN (UTC+7) -> tu dong xu ly dung ca rollover ngay/thu
train['vn_ts'] = train['utc_ts'] + pd.Timedelta(hours=7)

train['hour'] = train['vn_ts'].dt.hour + train['vn_ts'].dt.minute / 60.0   # gio VN, dung cho model
train['weekday'] = train['vn_ts'].dt.weekday                               # 0=Thu2...6=CN, da tinh theo ngay VN THAT
train['is_weekend'] = train['weekday'].isin([5, 6]).astype(int)
train['is_peak_hour'] = train['hour'].apply(
    lambda h: 1 if (6.5 <= h <= 8.5) or (16.5 <= h <= 18.5) else 0
)

# ============================================================
# 3. FEATURE TU LICH SU VAN TOC (segment_status.csv) - DA SUA LEAKAGE
#    Ban truoc: gop TOAN BO lich su cua segment (ca ban ghi tai chinh period
#    dung de tao nhan -> gan nhu label leakage, kiem chung: 100% dong bi anh huong).
#    Ban nay: CHI dung ban ghi co updated_at < utc_ts (thoi diem UTC chinh xac
#    cua dong do) -> dam bao tinh nhan qua (causal), khong con leakage.
# ============================================================
seg_status_sorted = seg_status.sort_values(['segment_id', 'updated_at'])
seg_time = {sid: g['updated_at'].values for sid, g in seg_status_sorted.groupby('segment_id')}
seg_vel = {sid: g['velocity'].values.astype(float) for sid, g in seg_status_sorted.groupby('segment_id')}

hist_mean, hist_std, hist_min, hist_max, hist_cnt = [], [], [], [], []
for sid, cutoff in zip(train['segment_id'].values, train['utc_ts'].values):
    times = seg_time.get(sid)
    if times is None:
        hist_mean.append(np.nan); hist_std.append(np.nan)
        hist_min.append(np.nan); hist_max.append(np.nan); hist_cnt.append(0)
        continue
    mask = times < cutoff   # CHI lay ban ghi THUC SU truoc thoi diem du doan
    vals = seg_vel[sid][mask]
    if len(vals) == 0:
        hist_mean.append(np.nan); hist_std.append(np.nan)
        hist_min.append(np.nan); hist_max.append(np.nan); hist_cnt.append(0)
    else:
        hist_mean.append(vals.mean())
        hist_std.append(vals.std() if len(vals) > 1 else 0.0)
        hist_min.append(vals.min()); hist_max.append(vals.max()); hist_cnt.append(len(vals))

train['hist_vel_mean'] = hist_mean
train['hist_vel_std'] = hist_std
train['hist_vel_min'] = hist_min
train['hist_vel_max'] = hist_max
train['hist_vel_count'] = hist_cnt

n_cold_start = train['hist_vel_mean'].isna().sum()
print(f"So dong KHONG co lich su van toc truoc do (cold-start): "
      f"{n_cold_start} ({n_cold_start/len(train)*100:.1f}%)")
train['no_history_flag'] = train['hist_vel_mean'].isna().astype(int)

# Dong cold-start (khong co lich su that) -> dien trung vi, co co 'no_history_flag' danh dau
for col in ['hist_vel_mean', 'hist_vel_std', 'hist_vel_min', 'hist_vel_max']:
    train[col] = train[col].fillna(train[col].median())
train['hist_vel_count'] = train['hist_vel_count'].fillna(0)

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
    'no_history_flag',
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
# 'date'/'period' = gia tri GOC (UTC, de doi chieu nguoc ve du lieu tho neu can).
# 'vn_ts' = thoi diem da quy doi gio VN (dung cho error_analysis.py / ve bieu do theo gio dia phuong).
meta_cols = [c for c in ['segment_id', 'street_name', 'street_type', 'date', 'period', 'utc_ts', 'vn_ts',
                          'lat_snode', 'long_snode', 'lat_enode', 'long_enode'] if c in df_encoded.columns]
df_encoded.loc[final_df.index, meta_cols].to_csv(PROCESSED_META, index=False)

final_df.to_csv(PROCESSED_DATA, index=False)
print(f"\nDa luu du lieu sach vao '{PROCESSED_DATA}' | shape = {final_df.shape}")
print("\nPhan bo nhan LOS:")
print(final_df['LOS'].value_counts())
