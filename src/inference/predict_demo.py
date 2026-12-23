"""
PREDICT_DEMO.PY - demo du doan LOS cho tung doan duong (dung cho buoi bao ve).

Lay N mau tu TAP TEST (seed 40) -> in ten duong, gio VN, nhan thuc te, nhan du doan va xac suat tung lop.
RF duoc huan luyen nhanh (~10 giay) voi sieu tham so trong best_params.json neu chua co models/rf.joblib.

    python predict_demo.py            # 12 mau ngau nhien
    python predict_demo.py 20 7       # 20 mau, seed ngau nhien 7
    python predict_demo.py --save     # luu mo hinh vao models/rf.joblib de lan sau khoi huan luyen lai
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import PROCESSED_DATA, PROCESSED_META, BEST_PARAMS_JSON, CHECKPOINTS_DIR

args = [a for a in sys.argv[1:] if not a.startswith('--')]
N = int(args[0]) if args else 12
RNG = int(args[1]) if len(args) > 1 else 0

df = pd.read_csv(PROCESSED_DATA)
meta = pd.read_csv(PROCESSED_META, parse_dates=['vn_ts'])
le = LabelEncoder(); y = le.fit_transform(df['LOS']); X = df.drop(columns='LOS')
tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=40, stratify=y)   # giong model.py

path = CHECKPOINTS_DIR / 'rf.joblib'
if path.exists():
    import joblib; rf = joblib.load(path); print(f"Da nap mo hinh tu {path}")
else:
    bp = json.load(open(BEST_PARAMS_JSON))['params']['Random Forest']
    print("Huan luyen Random Forest (khoang 10 giay)...")
    rf = RandomForestClassifier(class_weight='balanced', random_state=40, n_jobs=-1, **bp).fit(X.iloc[tr], y[tr])
    if '--save' in sys.argv:
        import joblib; CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True); joblib.dump(rf, path, compress=3); print(f"Da luu {path}")

pick = np.random.default_rng(RNG).choice(te, size=N, replace=False)
proba = rf.predict_proba(X.iloc[pick]); pred = proba.argmax(1)
print(f"\n{'Duong':<28}{'Gio VN':<17}{'Thuc te':<9}{'Du doan':<9}{'P(du doan)':<11}Dung?")
for i, r, p, pr in zip(pick, y[pick], pred, proba.max(1)):
    name = str(meta.at[i, 'street_name'])[:26]
    print(f"{name:<28}{meta.at[i, 'vn_ts']:%d/%m %H:%M}    {le.classes_[r]:<9}{le.classes_[p]:<9}{pr:<11.2f}{'co' if r == p else 'KHONG'}")
print(f"\nDung {(pred == y[pick]).sum()}/{N} mau | toan tap test: accuracy = {(rf.predict(X.iloc[te]) == y[te]).mean():.4f}")
