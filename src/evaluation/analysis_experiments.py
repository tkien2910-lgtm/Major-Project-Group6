"""
ANALYSIS_EXPERIMENTS.PY - thuc nghiem bo sung cho Methodology va Results & analysis.

Tra loi 4 cau hoi ma bao cao truoc do chua kiem chung:
  A. Nhom dac trung nao (ha tang / thoi gian / lich su van toc) dong gop bao nhieu?   -> ablation_runs.csv
     (kem: RF tham so mac dinh vs tham so da tuning, de uoc luong anh huong cua viec tuning)
  B. Bien nao that su anh huong du doan? (permutation importance, doi chieu voi
     impurity importance cua RF)                                                      -> permutation_runs.csv
  C. Mo hinh co tong quat hoa sang NGAY chua thay khong? (chia theo ngay, 5 fold,
     StratifiedGroupKFold, nhom = ngay lich theo gio VN)                              -> date_cv_runs.csv, date_cv_folds.csv
  D. "Thu 5 / Thu 6 kho du doan" la hieu ung cua thu hay cua tung ngay cu the?        -> per_date_accuracy.csv
  E. Khi chia theo NGAY, bo nhom dac trung nao thi giam nhieu nhat? (ablation o che do   -> date_ablation_runs.csv
     tong quat hoa sang ngay chua thay; dac biet weekday/is_weekend)
  F. (Tham do) Neu them "lich su nhan cua doan duong" (target encoding chong ro ri, tinh theo fold
     trong tap huan luyen) thi RF co vuot baseline theo segment khi chia theo ngay?       -> date_segprior_runs.csv

Dac diem:
  - RF/GB dung sieu tham so trong best_params.json (khong tuning lai), giong extra_experiments.py.
  - Co the chay tiep neu bi ngat: moi phan ghi ket qua ngay vao CSV va bo qua muc da co.
  - FAST=1: chay thu nhanh (1 seed, 1 fold).
Chay: python analysis_experiments.py [A B C D E F]   (mac dinh chay ca 6 phan)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (
    CONFIG, PROCESSED_DATA, PROCESSED_META, BEST_PARAMS_JSON,
    SPLIT_TEST_IDX, SPLIT_Y_TEST, PREDICTIONS_DIR, TABLES_DIR, ensure_dirs
)

ensure_dirs()
FAST = os.environ.get('FAST') == '1'
SEEDS = [CONFIG['random_state']] if FAST else CONFIG['seeds']
N_REPEATS = 2 if FAST else 3            # so lan hoan vi cho permutation importance
DATE_FOLDS = CONFIG['split']['date_cv_folds']
DATE_CV_SEED = CONFIG['split']['date_cv_seed']
PARTS = [a.upper() for a in sys.argv[1:]] or ['A', 'B', 'C', 'D', 'E', 'F']

df = pd.read_csv(PROCESSED_DATA)
meta = pd.read_csv(PROCESSED_META, parse_dates=['date', 'utc_ts'])
assert len(df) == len(meta)
X = df.drop(columns=['LOS', 'segment_id'], errors='ignore')
y = LabelEncoder().fit_transform(df['LOS'])
bp = json.load(open(BEST_PARAMS_JSON))['params']

TIME = ['hour', 'weekday', 'is_weekend', 'is_peak_hour']
HIST = [c for c in X.columns if c.startswith('hist_vel_')] + ['no_history_flag']
STATIC = [c for c in X.columns if c not in TIME + HIST]
GROUPS = {'ha tang (tinh)': STATIC, 'thoi gian': TIME, 'lich su van toc': HIST}
print(f"Nhom dac trung: ha tang={len(STATIC)} | thoi gian={len(TIME)} | lich su van toc={len(HIST)}", flush=True)


def make_rf(seed, params=None):
    return RandomForestClassifier(class_weight='balanced', random_state=seed, n_jobs=-1,
                                  **(params or bp['Random Forest']))


def make_gb(seed):
    return GradientBoostingClassifier(random_state=seed, **bp['Gradient Boosting'])


def fit_gb(model, Xtr, ytr):
    return model.fit(Xtr, ytr, sample_weight=compute_sample_weight('balanced', ytr))


def metrics(yt, yp):
    return dict(accuracy=accuracy_score(yt, yp), f1_macro=f1_score(yt, yp, average='macro'),
                mae_ordinal=float(np.mean(np.abs(yt - yp))))


def load_or_empty(path, cols):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=cols)


def split(seed):
    return train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y)


# =====================================================================
# A. ABLATION THEO NHOM DAC TRUNG (RF, 3 seed, cung tap test voi bang ket qua chinh)
# =====================================================================
if 'A' in PARTS:
    path = TABLES_DIR / 'ablation_runs.csv'
    done = load_or_empty(path, ['seed', 'config'])
    configs = {
        'Day du (25 dac trung)': list(X.columns),
        '- ha tang': TIME + HIST,
        '- thoi gian': STATIC + HIST,
        '- lich su van toc': STATIC + TIME,
        'Chi ha tang': STATIC,
        'Chi thoi gian': TIME,
        'Chi lich su van toc': HIST,
    }
    rows = done.to_dict('records')
    for seed in SEEDS:
        tr, te = split(seed)
        for name, cols in configs.items():
            if ((done['seed'] == seed) & (done['config'] == name)).any():
                continue
            t0 = time.time()
            rf = make_rf(seed).fit(X.iloc[tr][cols], y[tr])
            rows.append(dict(seed=seed, config=name, n_features=len(cols),
                             **metrics(y[te], rf.predict(X.iloc[te][cols]))))
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"[A] seed {seed} | {name:<24} f1_macro={rows[-1]['f1_macro']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        # Do nhay voi viec tuning: tham so mac dinh (chua tuning) tren cung tap test
        name = 'RF tham so mac dinh (chua tuning)'
        if not ((done['seed'] == seed) & (done['config'] == name)).any():
            default = dict(n_estimators=300, max_depth=18, min_samples_leaf=2)
            rf = make_rf(seed, default).fit(X.iloc[tr], y[tr])
            rows.append(dict(seed=seed, config=name, n_features=X.shape[1],
                             **metrics(y[te], rf.predict(X.iloc[te]))))
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"[A] seed {seed} | {name} f1_macro={rows[-1]['f1_macro']:.4f}", flush=True)

# =====================================================================
# B. PERMUTATION IMPORTANCE (tren tap test; do muc giam F1-macro khi xao tron dac trung)
#    Xao tron CA NHOM dac trung lien quan (vd 5 cot hist_vel_*) vi cac cot tuong quan manh
#    se "chia" importance cho nhau neu xao tron tung cot rieng le.
# =====================================================================
if 'B' in PARTS:
    path = TABLES_DIR / 'permutation_runs.csv'
    done = load_or_empty(path, ['model', 'seed'])
    rows = done.to_dict('records')
    rng = np.random.default_rng(0)

    def perm_run(model_name, model, seed, te):
        Xte = X.iloc[te].reset_index(drop=True)
        yte = y[te]
        base = metrics(yte, model.predict(Xte))
        units = [('feature', c, [c]) for c in X.columns] + [('group', g, c) for g, c in GROUPS.items()]
        for kind, name, cols in units:
            d_f1, d_acc = [], []
            for _ in range(N_REPEATS):
                Xp = Xte.copy()
                order = rng.permutation(len(Xp))
                Xp[cols] = Xte[cols].values[order]          # xao tron cac cot CUNG MOT hoan vi (giu quan he giua chung)
                m = metrics(yte, model.predict(Xp))
                d_f1.append(base['f1_macro'] - m['f1_macro']); d_acc.append(base['accuracy'] - m['accuracy'])
            rows.append(dict(model=model_name, seed=seed, kind=kind, name=name,
                             drop_f1=float(np.mean(d_f1)), drop_acc=float(np.mean(d_acc)),
                             base_f1=base['f1_macro']))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"[B] {model_name} seed {seed}: xong ({len(units)} don vi x {N_REPEATS} lan)", flush=True)

    for seed in SEEDS:
        tr, te = split(seed)
        if not ((done['model'] == 'Random Forest') & (done['seed'] == seed)).any():
            perm_run('Random Forest', make_rf(seed).fit(X.iloc[tr], y[tr]), seed, te)
    if not ((done['model'] == 'Gradient Boosting') & (done['seed'] == 40)).any():   # GB chi seed 40 (cham)
        tr, te = split(40)
        perm_run('Gradient Boosting', fit_gb(make_gb(40), X.iloc[tr], y[tr]), 40, te)

# =====================================================================
# C. CHIA THEO NGAY (5 fold, StratifiedGroupKFold, nhom = ngay lich VN)
#    Cac dong cung ngay chiu chung dieu kien (su kien, thoi tiet, le...) -> chia ngau nhien theo dong
#    cho phep mo hinh "thay" ngay do trong luc huan luyen. Chia theo ngay kiem tra dieu nay.
# =====================================================================
vn_day = (meta['utc_ts'] + pd.Timedelta(hours=7)).dt.normalize()
grp = pd.factorize(vn_day)[0]
folds = list(StratifiedGroupKFold(n_splits=DATE_FOLDS, shuffle=True, random_state=DATE_CV_SEED)
             .split(np.arange(len(y)), y, grp))

if 'C' in PARTS:
    path, fpath = TABLES_DIR / 'date_cv_runs.csv', TABLES_DIR / 'date_cv_folds.csv'
    done = load_or_empty(path, ['fold', 'model'])
    rows = done.to_dict('records')
    frows = load_or_empty(fpath, ['fold']).to_dict('records')
    hour = df['hour'].values.astype(float)
    seg = meta['segment_id'].values

    def mode_pred(keys_tr, y_tr, keys_te, default):
        m = pd.DataFrame({'k': keys_tr, 'y': y_tr}).groupby('k')['y'].agg(lambda v: np.bincount(v).argmax()).to_dict()
        return np.array([m.get(k, default) for k in keys_te])

    for f, (tr, te) in enumerate(folds):
        if f > 0 and FAST:
            break
        if ((done['fold'] == f) & (done['model'] == 'Gradient Boosting')).any():
            continue
        t0 = time.time()
        default = int(np.bincount(y[tr]).argmax())
        res = {
            'Baseline: lop da so': np.full(len(te), default),
            'Baseline: lop pho bien theo gio': mode_pred(np.floor(hour[tr]), y[tr], np.floor(hour[te]), default),
            'Baseline: lop pho bien theo segment': mode_pred(seg[tr], y[tr], seg[te], default),
            'Random Forest': make_rf(f).fit(X.iloc[tr], y[tr]).predict(X.iloc[te]),
            'Gradient Boosting': fit_gb(make_gb(f), X.iloc[tr], y[tr]).predict(X.iloc[te]),
        }
        for name, pred in res.items():
            rows.append(dict(fold=f, model=name, **metrics(y[te], pred)))
        dist = np.bincount(y[te], minlength=6) / len(te)
        frows = [r for r in frows if r.get('fold') != f]
        frows.append(dict(fold=f, n_test=len(te), n_test_days=len(set(grp[te])),
                          **{f'pct_{c}': float(d) for c, d in zip('ABCDEF', dist)}))
        pd.DataFrame(rows).to_csv(path, index=False)
        pd.DataFrame(frows).to_csv(fpath, index=False)
        print(f"[C] fold {f}: RF f1={metrics(y[te], res['Random Forest'])['f1_macro']:.4f} | "
              f"GB f1={metrics(y[te], res['Gradient Boosting'])['f1_macro']:.4f} ({time.time()-t0:.0f}s)", flush=True)

# =====================================================================
# D. DO CHENH LECH GIUA CAC NGAY (dung ket qua RF seed 40 co san: y_pred_Random_Forest.npy)
# =====================================================================
rf_pred_path = PREDICTIONS_DIR / 'y_pred_Random_Forest.npy'
if 'D' in PARTS and not (SPLIT_TEST_IDX.exists() and SPLIT_Y_TEST.exists() and rf_pred_path.exists()):
    print("[D] BO QUA: can test_idx.npy, y_test.npy, y_pred_Random_Forest.npy (chay src/models/model.py truoc)", flush=True)
elif 'D' in PARTS:
    te_idx = np.load(SPLIT_TEST_IDX)
    y_te, p_te = np.load(SPLIT_Y_TEST), np.load(rf_pred_path)
    t = pd.DataFrame({'day': vn_day.iloc[te_idx].values, 'ok': (y_te == p_te), 'los': y_te})
    t['weekday'] = pd.to_datetime(t['day']).dt.dayofweek
    g = t.groupby('day').agg(weekday=('weekday', 'first'), n=('ok', 'size'),
                             accuracy=('ok', 'mean'), mean_los=('los', 'mean')).reset_index()
    g.to_csv(TABLES_DIR / 'per_date_accuracy.csv', index=False)
    big = g[g['n'] >= 30]
    print(f"[D] {len(g)} ngay co mau test, {len(big)} ngay >=30 mau | accuracy theo ngay: "
          f"min={big['accuracy'].min():.2f} max={big['accuracy'].max():.2f} std={big['accuracy'].std():.3f}", flush=True)
    by_wd = big.groupby('weekday')['accuracy'].agg(['mean', 'std', 'count'])
    print(by_wd.round(3).to_string(), flush=True)


# =====================================================================
# E. ABLATION TRONG CHE DO CHIA THEO NGAY (RF, cung 5 fold voi phan C)
# =====================================================================
if 'E' in PARTS:
    path = TABLES_DIR / 'date_ablation_runs.csv'
    done = load_or_empty(path, ['fold', 'config'])
    rows = done.to_dict('records')
    time_no_wd = [c for c in TIME if c not in ('weekday', 'is_weekend')]
    configs = {
        'Day du (25 dac trung)': list(X.columns),
        '- weekday, is_weekend': [c for c in X.columns if c not in ('weekday', 'is_weekend')],
        '- thoi gian (4)': STATIC + HIST,
        '- lich su van toc': STATIC + TIME,
    }
    for f, (tr, te) in enumerate(folds):
        if f > 0 and FAST:
            break
        for name, cols in configs.items():
            if ((done['fold'] == f) & (done['config'] == name)).any():
                continue
            rf = make_rf(f).fit(X.iloc[tr][cols], y[tr])
            rows.append(dict(fold=f, config=name, **metrics(y[te], rf.predict(X.iloc[te][cols]))))
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"[E] fold {f} | {name:<24} f1_macro={rows[-1]['f1_macro']:.4f}", flush=True)

# =====================================================================
# F. THAM DO: THEM "LICH SU NHAN CUA DOAN DUONG" (target encoding CHONG RO RI)
#    Baseline theo segment manh vi no biet doan duong nao; mo hinh khong co dac trung nao ma hoa dieu do.
#    Voi dong train: encoding tinh tu cac dong train KHAC (GroupKFold 5 theo ngay ben trong tap train,
#    tranh ro ri nhan cua chinh no va cua cung ngay). Voi dong test: tinh tu toan bo tap train.
#    Dac trung them: seg_prior_mean (trung binh bac LOS 0..5 cua doan duong), seg_prior_n (so dong cung segment).
# =====================================================================
if 'F' in PARTS:
    from sklearn.model_selection import GroupKFold
    path = TABLES_DIR / 'date_segprior_runs.csv'
    done = load_or_empty(path, ['fold'])
    rows = done.to_dict('records')
    seg = meta['segment_id'].values

    def seg_stats(src, dst):
        st = pd.DataFrame({'s': seg[src], 'y': y[src]}).groupby('s')['y'].agg(['mean', 'size'])
        s_dst = pd.Series(seg[dst])
        return s_dst.map(st['mean']).values, s_dst.map(st['size']).fillna(0).values

    for f, (tr, te) in enumerate(folds):
        if f > 0 and FAST:
            break
        if (done['fold'] == f).any():
            continue
        prior_tr, n_tr = np.full(len(tr), np.nan), np.zeros(len(tr))
        for a, b in GroupKFold(n_splits=5).split(tr, groups=grp[tr]):
            prior_tr[b], n_tr[b] = seg_stats(tr[a], tr[b])
        prior_te, n_te = seg_stats(tr, te)
        gmean = y[tr].mean()
        Xtr = X.iloc[tr].assign(seg_prior_mean=np.where(np.isnan(prior_tr), gmean, prior_tr), seg_prior_n=n_tr)
        Xte = X.iloc[te].assign(seg_prior_mean=np.where(np.isnan(prior_te), gmean, prior_te), seg_prior_n=n_te)
        rf = make_rf(f).fit(Xtr, y[tr])
        rows.append(dict(fold=f, **metrics(y[te], rf.predict(Xte)), pct_test_with_segment_history=float((n_te > 0).mean())))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"[F] fold {f}: RF + lich su nhan segment f1={rows[-1]['f1_macro']:.4f} acc={rows[-1]['accuracy']:.4f} "
              f"(test co lich su segment: {rows[-1]['pct_test_with_segment_history']:.0%})", flush=True)

print("\nXONG cac phan:", PARTS)
