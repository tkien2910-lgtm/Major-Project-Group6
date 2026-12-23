"""
MODEL.PY (co hyperparameter tuning)
===================================
Tinh chinh sieu tham so cho Random Forest va Gradient Boosting bang
RandomizedSearchCV (toi uu f1_macro), sau do danh gia tren tap test giu rieng.

SPLIT_MODE:
  'random' : chia ngau nhien theo dong  -> du doan doan duong DA BIET o thoi diem moi
  'group'  : chia theo segment_id       -> du doan doan duong CHUA TAP THAY (tong quat hoa khong gian)
             (segment_id lay tu dataset_meta.csv do fullclean.py tao ra; KHONG dua vao feature)

Luu y khi chay cung LSTM:
  - lstm_model.py chi so sanh cong bang voi RF/GB khi SPLIT_MODE = 'random' (cung cach chia).
  - model.py chi cap nhat muc 'Random Forest' va 'Gradient Boosting' trong model_results.json,
    giu nguyen muc 'LSTM' neu da co -> thu tu chay model.py / lstm_model.py khong con quan trong.
"""

import json
import os
import time
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.model_selection import (train_test_split, GroupShuffleSplit,
                                     StratifiedKFold, StratifiedGroupKFold,
                                     RandomizedSearchCV)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

RANDOM_STATE = 40
SPLIT_MODE = 'random'      # 'random' hoac 'group'
CV_FOLDS = 3
N_ITER_RF = 2 if os.environ.get('FAST') == '1' else 25   # FAST=1: chay thu nhanh (xem run_all.py)
N_ITER_GB = 1 if os.environ.get('FAST') == '1' else 8              # GIAM tu 15 -> 8: moi truong chi 1 CPU core, GB cham + de bi ngat giua chung
SCORING = 'f1_macro'

# ============================================================
# 1. DOC DU LIEU + CHIA TRAIN/TEST
# ============================================================
df = pd.read_csv('dataset_processed.csv')
meta = pd.read_csv('dataset_meta.csv')            # do fullclean.py tao, cung thu tu dong voi dataset_processed.csv
assert len(df) == len(meta), "dataset_meta.csv lech dong voi dataset_processed.csv -> chay lai fullclean.py"
groups = meta['segment_id']
X = df.drop(columns=['LOS', 'segment_id'], errors='ignore')

le = LabelEncoder()
y = le.fit_transform(df['LOS'])
class_names = le.classes_

if SPLIT_MODE == 'group':
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    X_train, X_test = X.iloc[tr_idx], X.iloc[te_idx]
    y_train, y_test = y[tr_idx], y[te_idx]
    g_train = groups.iloc[tr_idx].values
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    g_train = None
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

print(f"Split mode: {SPLIT_MODE} | Train: {len(X_train)} | Test: {len(X_test)} | Features: {X.shape[1]}")

# ============================================================
# 2. KHONG GIAN TIM KIEM
# ============================================================
sw_train = compute_sample_weight('balanced', y_train)   # GB khong co class_weight

search_spaces = {
    'Random Forest': (
        RandomForestClassifier(class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1),
        {
            'n_estimators': randint(200, 600),
            'max_depth': [10, 14, 18, 24, 30, None],
            'min_samples_leaf': randint(1, 8),
            'min_samples_split': randint(2, 12),
            'max_features': ['sqrt', 'log2', 0.5],
        },
        N_ITER_RF, None,
    ),
    'Gradient Boosting': (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {
            'n_estimators': randint(100, 250),         # GIAM tran tren (400 -> 250), moi cay GB la tuan tu nen rat ton thoi gian
            'learning_rate': uniform(0.05, 0.15),      # 0.05 -> 0.20
            'max_depth': randint(3, 6),                # GIAM tran tren (8 -> 6)
            'min_samples_leaf': randint(1, 15),
            'subsample': uniform(0.6, 0.4),            # 0.6 -> 1.0
            'max_features': ['sqrt', 0.5, None],
        },
        N_ITER_GB, {'sample_weight': sw_train},
    ),
}

# ============================================================
# 3. TUNING + DANH GIA
# ============================================================
results, predictions, best_params, best_models = {}, {}, {}, {}

for name, (est, space, n_iter, fit_params) in search_spaces.items():
    print(f"\n{'='*60}\nTuning: {name}  ({n_iter} to hop x {CV_FOLDS} folds)\n{'='*60}")
    t0 = time.time()
    search = RandomizedSearchCV(
        est, space, n_iter=n_iter, cv=cv, scoring=SCORING,
        random_state=RANDOM_STATE, n_jobs=-1 if name == 'Gradient Boosting' else 1,
        refit=True, verbose=1,
    )
    search.fit(X_train, y_train, groups=g_train, **(fit_params or {}))
    print(f"Thoi gian: {time.time()-t0:.0f}s | CV {SCORING} tot nhat: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")

    pd.DataFrame(search.cv_results_).sort_values('rank_test_score').to_csv(
        f"cv_results_{name.replace(' ', '_')}.csv", index=False)

    model = search.best_estimator_
    best_models[name] = model
    best_params[name] = {k: (None if v is None else (v.item() if hasattr(v, 'item') else v))
                         for k, v in search.best_params_.items()}

    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    results[name] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
        'f1_weighted': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'cv_f1_macro': float(search.best_score_),
    }
    print(f"Test accuracy: {results[name]['accuracy']:.4f} | Test F1-macro: {results[name]['f1_macro']:.4f}")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    # ---- LUU NGAY sau khi tung mo hinh xong (checkpoint) ----
    # Moi truong chay chi co 1 CPU, GB thuong mat 15-30 phut -> neu tien trinh bi ngat
    # giua chung (vd phien lam viec bi reset) thi KHONG mat ket qua cua mo hinh da xong.
    np.save('y_test.npy', y_test)
    np.save('test_idx.npy', np.asarray(X_test.index))
    np.save(f"y_pred_{name.replace(' ', '_')}.npy", y_pred)
    with open('class_names.json', 'w') as f:
        json.dump(list(class_names), f)
    try:
        with open('model_results.json') as f:
            _merged_ckpt = json.load(f)
    except FileNotFoundError:
        _merged_ckpt = {}
    _merged_ckpt[name] = results[name]
    with open('model_results.json', 'w') as f:
        json.dump(_merged_ckpt, f, indent=2)
    print(f"[checkpoint] Da luu ket qua '{name}' vao model_results.json")

# ============================================================
# 4. FEATURE IMPORTANCE + LUU KET QUA
# ============================================================
importance = pd.Series(best_models['Random Forest'].feature_importances_,
                       index=X.columns).sort_values(ascending=False)
print("\nTop 10 dac trung (Random Forest):")
print(importance.head(10))

np.save('y_test.npy', y_test)
np.save('test_idx.npy', np.asarray(X_test.index))   # vi tri dong trong dataset_processed.csv
for name, pred in predictions.items():
    np.save(f"y_pred_{name.replace(' ', '_')}.npy", pred)
importance.to_csv('feature_importance.csv', header=['importance'])
with open('class_names.json', 'w') as f:
    json.dump(list(class_names), f)
try:                                              # giu lai muc 'LSTM' (neu lstm_model.py da chay truoc)
    with open('model_results.json') as f:
        merged = json.load(f)
except FileNotFoundError:
    merged = {}
merged.update(results)
with open('model_results.json', 'w') as f:
    json.dump(merged, f, indent=2)
with open('best_params.json', 'w') as f:
    json.dump({'split_mode': SPLIT_MODE, 'params': best_params}, f, indent=2, default=str)

print("\nDa luu: y_test.npy, y_pred_*.npy, feature_importance.csv, model_results.json, "
      "best_params.json, cv_results_*.csv")
