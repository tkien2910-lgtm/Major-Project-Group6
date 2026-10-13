"""
MODEL.PY (co hyperparameter tuning)
===================================
Tinh chinh sieu tham so cho Random Forest va Gradient Boosting bang
RandomizedSearchCV (toi uu f1_macro), sau do danh gia tren tap test giu rieng.

SPLIT_MODE:
  'random' : chia ngau nhien theo dong  -> du doan doan duong DA BIET o thoi diem moi
  'group'  : chia theo segment_id       -> du doan doan duong CHUA TAP THAY (tong quat hoa khong gian)
             (can fullclean.py giu lai cot 'segment_id' trong dataset_processed.csv)

Ket qua luu cung ten file nhu ban cu nen diagram.py chay binh thuong.
"""

import json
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
N_ITER_RF = 25
N_ITER_GB = 15             # GB cham hon nen de it hon
SCORING = 'f1_macro'

# ============================================================
# 1. DOC DU LIEU + CHIA TRAIN/TEST
# ============================================================
df = pd.read_csv('dataset_processed.csv')
groups = df['segment_id'] if 'segment_id' in df.columns else None
X = df.drop(columns=['LOS', 'segment_id'], errors='ignore')

le = LabelEncoder()
y = le.fit_transform(df['LOS'])
class_names = le.classes_

if SPLIT_MODE == 'group':
    if groups is None:
        raise ValueError("SPLIT_MODE='group' can cot 'segment_id' trong dataset_processed.csv "
                         "(them 'segment_id' vao final_df trong fullclean.py)")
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
            'n_estimators': randint(100, 400),
            'learning_rate': uniform(0.03, 0.17),      # 0.03 -> 0.20
            'max_depth': randint(3, 8),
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
with open('model_results.json', 'w') as f:
    json.dump(results, f, indent=2)
with open('best_params.json', 'w') as f:
    json.dump({'split_mode': SPLIT_MODE, 'params': best_params}, f, indent=2, default=str)

print("\nDa luu: y_test.npy, y_pred_*.npy, feature_importance.csv, model_results.json, "
      "best_params.json, cv_results_*.csv")
