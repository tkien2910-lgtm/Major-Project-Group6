"""
02_CLEAN_VELOCITY.PY  —  GIAI DOAN 2 (Nguoi B phu trach)
==========================================================
Xu ly rieng file segment_status.csv: tinh thong ke van toc LICH SU cho tung
cap (segment_id, date) trong train_clean.csv.

QUAN TRONG - SUA LOI DATA LEAKAGE:
  Ban dau (fullclean.py cu) tinh trung binh/min/max van toc bang CA lich su
  cua segment, bao gom ca cac ban ghi o TUONG LAI so voi ngay can du doan
  -> gay leakage (mo hinh "nhin truoc" duoc tuong lai).
  Phien ban nay CHI dung cac ban ghi co updated_at < date can du doan.

INTERFACE CONTRACT:
  Input:  'train_clean.csv' (chi doc cot segment_id, date - lay tu Giai doan 1)
  Output: 'velocity_features.csv' voi khoa (segment_id, date) + cac cot:
    hist_vel_mean, hist_vel_std, hist_vel_min, hist_vel_max, hist_vel_count
    (la thong ke TINH DEN THOI DIEM TRUOC 'date', khong dung du lieu tuong lai)
"""

import pandas as pd
import numpy as np

# Doc khoa (segment_id, date) tu Giai doan 1 - CHI can 2 cot nay, khong can
# cho nguoi B phai hieu toan bo logic Giai doan 1
keys = pd.read_csv('train_clean.csv', usecols=['segment_id', 'date'], parse_dates=['date'])
keys = keys.drop_duplicates().reset_index(drop=True)
print(f"So cap (segment_id, date) can tinh feature: {len(keys)}")

seg_status = pd.read_csv('segment_status.csv', parse_dates=['updated_at'])
seg_status['updated_at'] = seg_status['updated_at'].dt.tz_localize(None)
print(f"Doc segment_status.csv: {seg_status.shape}")

# ---- Tinh thong ke van toc CHI TU CAC BAN GHI TRUOC ngay can du doan ----
# Gop segment_status theo tung segment_id truoc, roi loc theo date cho tung dong
# (thuc hien vectorized de tranh vong lap qua cham tren ~25.000 cap)
seg_status_sorted = seg_status.sort_values(['segment_id', 'updated_at'])

results = []
for seg_id, grp in keys.groupby('segment_id'):
    hist = seg_status_sorted[seg_status_sorted['segment_id'] == seg_id]
    if hist.empty:
        for date in grp['date']:
            results.append((seg_id, date, np.nan, np.nan, np.nan, np.nan, 0))
        continue
    hist_vel = hist['velocity'].values
    hist_time = hist['updated_at'].values
    for date in grp['date']:
        mask = hist_time < np.datetime64(date)
        vals = hist_vel[mask]
        if len(vals) == 0:
            results.append((seg_id, date, np.nan, np.nan, np.nan, np.nan, 0))
        else:
            results.append((seg_id, date, vals.mean(),
                             vals.std() if len(vals) > 1 else 0.0,
                             vals.min(), vals.max(), len(vals)))

vel_features = pd.DataFrame(results, columns=[
    'segment_id', 'date', 'hist_vel_mean', 'hist_vel_std',
    'hist_vel_min', 'hist_vel_max', 'hist_vel_count'
])

# Cap (segment_id, date) khong co ban ghi nao TRUOC do (vi du lan dau xuat hien)
# -> dien bang trung vi toan bo, kem 1 co danh dau 'no_history' de model/bao cao
# biet day la truong hop "cold start" (khong co du lieu lich su that)
vel_features['no_history_flag'] = vel_features['hist_vel_mean'].isna().astype(int)
for col in ['hist_vel_mean', 'hist_vel_std', 'hist_vel_min', 'hist_vel_max']:
    vel_features[col] = vel_features[col].fillna(vel_features[col].median())

n_cold_start = vel_features['no_history_flag'].sum()
print(f"So cap (segment,date) KHONG co lich su van toc truoc do (cold start): "
      f"{n_cold_start} ({n_cold_start/len(vel_features)*100:.1f}%)")

vel_features.to_csv('velocity_features.csv', index=False)
print(f"Da luu 'velocity_features.csv' | shape = {vel_features.shape}")
