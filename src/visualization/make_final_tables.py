"""
MAKE_FINAL_TABLES.PY - tao cac bang ket qua cuoi cung cua bao cao TU CAC FILE CHAY (khong gop tay).

Doc:  extra_results_runs.csv (baseline + RF/GB; seed 40-42; chia random / group-segment)
      lstm_multiseed_runs.csv (LSTM seed 41, 42) + model_results.json (LSTM seed 40)
      date_cv_runs.csv, lstm_date_runs.csv (neu da chay: chia theo ngay, 5 fold)
Ghi:  final_results_3seeds_random.csv  (bang 1 cua bao cao: trung binh +/- std qua 3 seed)
      final_results_all_splits.csv     (tat ca cach chia: random / segment / date)
"""
import json, os, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import TABLES_DIR, MODEL_RESULTS_JSON, ensure_dirs

ensure_dirs()
runs = pd.read_csv(TABLES_DIR / 'extra_results_runs.csv')
rand = runs[runs.split == 'random'][['seed', 'model', 'accuracy', 'f1_macro']].copy()

# LSTM: seed 41, 42 tu lstm_multiseed.py; seed 40 tu model_results.json (ket qua chay chinh)
lstm_ms_path = TABLES_DIR / 'lstm_multiseed_runs.csv'
ls = pd.read_csv(lstm_ms_path) if lstm_ms_path.exists() else pd.DataFrame(columns=['seed', 'accuracy', 'f1_macro'])
ls = ls[['seed', 'accuracy', 'f1_macro']]
if 40 not in set(ls['seed']) and MODEL_RESULTS_JSON.exists():
    r = json.load(open(MODEL_RESULTS_JSON)).get('LSTM')
    if r:
        ls = pd.concat([pd.DataFrame([dict(seed=40, accuracy=r['accuracy'], f1_macro=r['f1_macro'])]), ls])
ls = ls.assign(model='LSTM')
allr = pd.concat([rand, ls], ignore_index=True)

# --- bang 1: chia random, theo seed
order = ['Baseline: lop da so', 'Baseline: lop pho bien theo gio', 'Baseline: lop pho bien theo segment',
         'LSTM', 'Gradient Boosting', 'Random Forest']
t1 = allr.groupby('model')[['accuracy', 'f1_macro']].agg(['mean', 'std']).round(4).reindex(order)
t1.index.name = 'model'
t1.to_csv(TABLES_DIR / 'final_results_3seeds_random.csv')
print("=== Bang 1: chia theo dong (random), trung binh +/- std qua seed ===")
for m, r in t1.iterrows():
    n = int((allr.model == m).sum())
    print(f"{m:<40} n={n}  acc {r[('accuracy','mean')]:.4f} +/- {r[('accuracy','std')]:.4f} | "
          f"F1-macro {r[('f1_macro','mean')]:.4f} +/- {r[('f1_macro','std')]:.4f}")

# --- tat ca cach chia (tidy)
parts = [allr.assign(split='random (theo dong)', unit='seed')]
g = runs[runs.split == 'group'][['seed', 'model', 'accuracy', 'f1_macro']]
parts.append(g.assign(split='segment (doan duong chua thay)', unit='seed'))
date_cv_path = TABLES_DIR / 'date_cv_runs.csv'
if date_cv_path.exists():
    d = pd.read_csv(date_cv_path).rename(columns={'fold': 'seed'})[['seed', 'model', 'accuracy', 'f1_macro']]
    parts.append(d.assign(split='date (ngay chua thay, 5 fold)', unit='fold'))
lstm_date_path = TABLES_DIR / 'lstm_date_runs.csv'
if lstm_date_path.exists():
    d = pd.read_csv(lstm_date_path).rename(columns={'fold': 'seed'})[['seed', 'accuracy', 'f1_macro']]
    parts.append(d.assign(model='LSTM', split='date (ngay chua thay, 5 fold)', unit='fold'))
tidy = pd.concat(parts, ignore_index=True)
summ = (tidy.groupby(['split', 'model'])
        .agg(n=('accuracy', 'size'), acc_mean=('accuracy', 'mean'), acc_std=('accuracy', 'std'),
             f1_mean=('f1_macro', 'mean'), f1_std=('f1_macro', 'std')).round(6).reset_index())   # 6 chu so: tranh lam tron 2 lan khi dinh dang bao cao
summ.to_csv(TABLES_DIR / 'final_results_all_splits.csv', index=False)
print("\n=== Tat ca cach chia ===")
print(summ.to_string(index=False))
