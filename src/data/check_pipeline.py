"""
CHECK_PIPELINE.PY - kiem tra tu dong tinh dung dan cua pipeline (khong can tin vao mo ta trong bao cao).

Cac kiem tra:
  1. Du lieu: dataset_processed.csv, dataset_meta.csv thang hang dong; khong con NaN.
  2. Mui gio: hour / weekday trong dataset khop voi vn_ts = utc_ts + 7h (kiem tra toan bo dong).
  3. KHONG ro ri: voi 2000 dong ngau nhien, hist_vel_count / mean dung BANG so ban ghi van toc co
     updated_at < utc_ts (tinh lai doc lap tu segment_status.csv); khong dong nao dung ban ghi >= utc_ts.
  4. Co cold-start khop: no_history_flag == (hist_vel_count == 0).
  5. Cung tap test: y_test.npy khop nhan that tai test_idx.npy; moi file y_pred_*.npy cung do dai.
  6. Nhat quan giua 2 duong chay: RF seed 40 (random) o extra_results_runs.csv == model_results.json.
Kiem tra nao thieu file dau vao thi ghi SKIP (khong tinh la loi). Co loi -> thoat ma 1.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (
    PROCESSED_DATA, PROCESSED_META, RAW_SEG_STATUS,
    SPLIT_Y_TEST, SPLIT_TEST_IDX, PREDICTIONS_DIR, TABLES_DIR, MODEL_RESULTS_JSON
)

fails, skips, passed = [], [], []

def check(name, ok, detail=''):
    (passed if ok else fails).append(name)
    print(f"[{'OK  ' if ok else 'LOI '}] {name}" + (f" - {detail}" if detail else ''))

def skip(name, why):
    skips.append(name); print(f"[SKIP] {name} - {why}")

if not (PROCESSED_DATA.exists() and PROCESSED_META.exists()):
    sys.exit("Chua co dataset_processed.csv / dataset_meta.csv -> chay src/data/fullclean.py truoc.")

df = pd.read_csv(PROCESSED_DATA)
meta = pd.read_csv(PROCESSED_META, parse_dates=['utc_ts', 'vn_ts'])

# 1
check('1. Dataset va metadata cung so dong', len(df) == len(meta), f"{len(df)} dong")
check('1b. Khong con gia tri thieu trong dataset_processed.csv', int(df.isna().sum().sum()) == 0)

# 2
vn = meta['utc_ts'] + pd.Timedelta(hours=7)
check('2a. vn_ts = utc_ts + 7h', bool((meta['vn_ts'] == vn).all()))
hour_ok = np.allclose(df['hour'].values, (vn.dt.hour + vn.dt.minute / 60).values)
check('2b. feature hour la gio VN (khop vn_ts, toan bo dong)', bool(hour_ok))
check('2c. feature weekday la thu theo ngay VN (0=T2..6=CN, toan bo dong)',
      bool((df['weekday'].values == vn.dt.dayofweek.values).all()))
check('2d. is_weekend khop weekday', bool((df['is_weekend'].values == df['weekday'].isin([5, 6]).astype(int).values).all()))

# 3 + 4 (khong ro ri)
st = pd.read_csv(RAW_SEG_STATUS, parse_dates=['updated_at'])
st['updated_at'] = st['updated_at'].dt.tz_localize(None)
by = {k: (g['updated_at'].values, g['velocity'].values.astype(float)) for k, g in st.groupby('segment_id')}
samp = meta.sample(2000, random_state=0).index
bad_cnt = bad_mean = leak = 0
for i in samp:
    sid, t = meta.at[i, 'segment_id'], np.datetime64(meta.at[i, 'utc_ts'])
    ts, vs = by.get(sid, (np.array([], dtype='datetime64[ns]'), np.array([])))
    m = ts < t
    n = int(m.sum())
    bad_cnt += int(df.at[i, 'hist_vel_count'] != n)
    if n > 0:
        bad_mean += int(not np.isclose(df.at[i, 'hist_vel_mean'], vs[m].mean(), atol=1e-6))
    # so ban ghi bi dung > so ban ghi hop le => dung ban ghi tuong lai/cung period => ro ri
    leak += int(df.at[i, 'hist_vel_count'] > n)
check('3a. hist_vel_count == so ban ghi co updated_at < utc_ts (2000 dong ngau nhien)', bad_cnt == 0, f"{bad_cnt} dong sai")
check('3b. hist_vel_mean tinh lai doc lap khop (dong co lich su)', bad_mean == 0, f"{bad_mean} dong sai")
check('3c. Khong dong nao dung ban ghi tu tuong lai / cung period (ro ri)', leak == 0, f"{leak} dong ro ri")
check('4. no_history_flag == (hist_vel_count == 0)', bool((df['no_history_flag'].values == (df['hist_vel_count'].values == 0)).all()))

# 5 cung tap test
if SPLIT_Y_TEST.exists() and SPLIT_TEST_IDX.exists():
    from sklearn.preprocessing import LabelEncoder
    y = LabelEncoder().fit_transform(df['LOS'])
    yt, ti = np.load(SPLIT_Y_TEST), np.load(SPLIT_TEST_IDX)
    check('5a. y_test.npy khop nhan that tai test_idx.npy', bool((y[ti] == yt).all()), f"{len(yt)} mau")
    pred_files = [PREDICTIONS_DIR / f for f in ['y_pred_Random_Forest.npy', 'y_pred_Gradient_Boosting.npy', 'y_pred_LSTM.npy']]
    lens = {f.name: len(np.load(f)) for f in pred_files if f.exists()}
    check('5b. Moi mo hinh du doan tren CUNG tap test (cung do dai y_pred)', all(v == len(yt) for v in lens.values()), str(lens))
else:
    skip('5. Cung tap test', 'chua chay src/models/model.py')

# 6 nhat quan 2 duong chay
extra_runs = TABLES_DIR / 'extra_results_runs.csv'
if extra_runs.exists() and MODEL_RESULTS_JSON.exists():
    er = pd.read_csv(extra_runs)
    a = er[(er.split == 'random') & (er.seed == 40) & (er.model == 'Random Forest')]['accuracy'].iloc[0]
    b = json.load(open(MODEL_RESULTS_JSON))['Random Forest']['accuracy']
    check('6. RF seed 40: extra_experiments.py == model.py (cung ket qua)', abs(a - b) < 1e-9, f"{a:.6f} vs {b:.6f}")
else:
    skip('6. Nhat quan 2 duong chay', 'thieu extra_results_runs.csv hoac model_results.json')

print(f"\nTong: {len(passed)} dat | {len(fails)} loi | {len(skips)} bo qua")
sys.exit(1 if fails else 0)
