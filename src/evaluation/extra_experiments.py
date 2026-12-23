"""
EXTRA_EXPERIMENTS.PY - bo sung thuc nghiem cho Methodology / Results:
  1) Baseline don gian (lop da so, lop pho bien theo segment, lop pho bien theo gio)
  2) RF / GB (sieu tham so lay tu best_params.json, KHONG tuning lai) voi nhieu seed
  3) Hai cach chia: 'random' (theo dong) va 'group' (theo segment_id, doan duong chua tung thay)
Ket qua: extra_results_runs.csv (tung lan chay) va extra_results_summary.csv (trung binh +/- std)
LSTM khong chay lai o day (can torch + nhieu thoi gian) -> xem muc ghi chu trong bao cao.
"""
import json, os, time, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import CONFIG, PROCESSED_DATA, PROCESSED_META, BEST_PARAMS_JSON, TABLES_DIR, ensure_dirs

ensure_dirs()
SEEDS = [CONFIG['random_state']] if os.environ.get('FAST') == '1' else CONFIG['seeds']
df = pd.read_csv(PROCESSED_DATA)
meta = pd.read_csv(PROCESSED_META)
assert len(df) == len(meta)
groups = meta['segment_id'].values
X = df.drop(columns=['LOS', 'segment_id'], errors='ignore')
y = LabelEncoder().fit_transform(df['LOS'])
hour = df['hour'].values
bp = json.load(open(BEST_PARAMS_JSON))['params']

def metrics(yt, yp):
    return dict(accuracy=accuracy_score(yt, yp),
                f1_macro=f1_score(yt, yp, average='macro'),
                mae_ordinal=float(np.mean(np.abs(yt - yp))))

def mode_map(keys_tr, y_tr, default):
    s = pd.DataFrame({'k': keys_tr, 'y': y_tr}).groupby('k')['y'].agg(lambda v: np.bincount(v).argmax())
    return s.to_dict(), default

def predict_mode(keys, m, default):
    return np.array([m.get(k, default) for k in keys])

rows = []
for mode in ['random', 'group']:
    for seed in SEEDS:
        if mode == 'random':
            tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y)
        else:
            tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, y, groups))
        ytr, yte = y[tr], y[te]
        default = np.bincount(ytr).argmax()
        # baselines
        rows.append(dict(split=mode, seed=seed, model='Baseline: lop da so', **metrics(yte, np.full(len(te), default))))
        m, d = mode_map(groups[tr], ytr, default)
        rows.append(dict(split=mode, seed=seed, model='Baseline: lop pho bien theo segment', **metrics(yte, predict_mode(groups[te], m, d))))
        m, d = mode_map(hour[tr], ytr, default)
        rows.append(dict(split=mode, seed=seed, model='Baseline: lop pho bien theo gio', **metrics(yte, predict_mode(hour[te], m, d))))
        # RF
        t0 = time.time()
        rf = RandomForestClassifier(class_weight='balanced', random_state=seed, n_jobs=-1, **bp['Random Forest'])
        rf.fit(X.iloc[tr], ytr)
        rows.append(dict(split=mode, seed=seed, model='Random Forest', **metrics(yte, rf.predict(X.iloc[te]))))
        # GB
        gb = GradientBoostingClassifier(random_state=seed, **bp['Gradient Boosting'])
        gb.fit(X.iloc[tr], ytr, sample_weight=compute_sample_weight('balanced', ytr))
        rows.append(dict(split=mode, seed=seed, model='Gradient Boosting', **metrics(yte, gb.predict(X.iloc[te]))))
        print(mode, seed, 'xong', round(time.time() - t0), 's', flush=True)
        pd.DataFrame(rows).to_csv(TABLES_DIR / 'extra_results_runs.csv', index=False)

runs = pd.DataFrame(rows)
g = runs.groupby(['split', 'model'])[['accuracy', 'f1_macro', 'mae_ordinal']].agg(['mean', 'std']).round(4)
g.to_csv(TABLES_DIR / 'extra_results_summary.csv')
print(g.to_string())
