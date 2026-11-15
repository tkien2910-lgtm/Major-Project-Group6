"""
LSTM_MODEL.PY
=============
Mo hinh LSTM (PyTorch) du doan Level of Service (LOS: A-F) cho tung doan duong.
Chay SAU fullclean.py (can dataset_processed.csv + dataset_meta.csv) va co the chay
truoc/sau model.py deu duoc. Chay xong thi chay lai diagram.py de ve bieu do so sanh 3 mo hinh.

Vi sao khong dung chuoi nhan LOS theo thoi gian?
  Moi segment_id trong train.csv chi co ~3 dong (trung vi 2) -> khong du de tao chuoi LOS.
  Nguoc lai segment_status.csv co ~9 lan do van toc / segment (GPS probe) -> day moi la
  du lieu chuoi thoi gian that su.

Y tuong:
  Voi moi dong (segment_id, date, period) lay T lan do van toc gan nhat cua segment do
  trong segment_status.csv, sap xep theo thoi gian -> dua vao LSTM.
  (Mac dinh CAUSAL_ONLY=True: chi lay cac lan do truoc moc du doan, tranh ro ri nhan.)
  Moi buoc cua chuoi co 3 gia tri: [van toc chuan hoa, khoang cach thoi gian toi moc
  can du doan (co dau, thang log), co-du-lieu-hay-khong].
  Ket qua LSTM duoc noi voi nhanh dac trung tinh (chieu dai, cap duong, loai duong,
  gio, thu...) roi qua MLP de ra 6 lop.

Cach chia train/test GIONG HET model.py khi SPLIT_MODE = 'random' (random_state=40, test 20%, stratify)
-> so sanh cong bang voi Random Forest / Gradient Boosting.
(Neu model.py chay SPLIT_MODE = 'group' thi tap test khac -> LSTM se bao loi o buoc kiem tra y_test.)
"""

import copy
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report)

RANDOM_STATE = 40

# ---------------- Sieu tham so ----------------
SEQ_LEN = 10          # so lan do van toc toi da dua vao LSTM
CAUSAL_ONLY = True    # True (khuyen dung): chi dung cac lan do TRUOC thoi diem bat dau period can du doan.
                      # False: lay SEQ_LEN lan do gan nhat 2 phia -> bao gom ca cac lan do NAM TRONG
                      #        chinh period do (nguon tao ra nhan LOS) => ro ri nhan, accuracy ~0.93 vo nghia.
HIDDEN = 64
NUM_LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 256
EPOCHS = 3 if os.environ.get('FAST') == '1' else 80   # FAST=1: chay thu nhanh (xem run_all.py)
PATIENCE = 10         # early stopping theo F1-macro tren tap validation
LR = 1e-3
# Cach chia du lieu (mac dinh 'random' = nhu cu, de so sanh cong bang voi model.py):
#   LSTM_SPLIT=date  -> chia theo NGAY (StratifiedGroupKFold 5 fold, nhom = ngay lich VN, random_state=40),
#                       LSTM_FOLD=k chon fold lam tap test. Cung cach chia voi analysis_experiments.py.
SPLIT_MODE = os.environ.get('LSTM_SPLIT', 'random')
FOLD = int(os.environ.get('LSTM_FOLD', '0'))
DATE_CV_SEED = 40     # co dinh, KHONG doi theo RANDOM_STATE (lstm_multiseed.py doi RANDOM_STATE)

# ============================================================
# 1. DOC DU LIEU
# ============================================================
df = pd.read_csv('dataset_processed.csv')
keys = pd.read_csv('dataset_meta.csv', parse_dates=['date', 'utc_ts'])    # segment_id, date, utc_ts (cung thu tu dong voi dataset_processed.csv)
status = pd.read_csv('segment_status.csv', parse_dates=['updated_at'])
assert len(df) == len(keys), "dataset_meta.csv khong khop dataset_processed.csv -> chay lai fullclean.py"
assert 'utc_ts' in keys.columns, (
    "dataset_meta.csv thieu cot 'utc_ts' -> chay lai ban moi cua fullclean.py "
    "(ban cu khong xuat cot nay, se tinh target_t SAI vi df['hour'] gio la gio VN khong con la UTC)")

le = LabelEncoder()
y = le.fit_transform(df['LOS'])      # A..F -> 0..5 (giong model.py)
class_names = list(le.classes_)

# Dac trung tinh: bo hist_vel_* (thong tin van toc se do nhanh chuoi LSTM cung cap)
static_cols = [c for c in df.columns if c not in ('LOS', 'segment_id') and not c.startswith('hist_vel_')]
X_static = df[static_cols].values.astype(np.float32)

# ============================================================
# 2. XAY DUNG CHUOI VAN TOC CHO TUNG DONG
#    Moc thoi gian tinh bang "gio ke tu 1970-01-01 (UTC)".
#    CAP NHAT: fullclean.py ban moi da quy doi df['hour'] sang gio VN (de lam feature
#    cho model) nen KHONG the dung lai de dung lai moc UTC nhu ban cu. Dung thang
#    cot 'utc_ts' (fullclean.py da tinh san, chinh xac tung phut) tu dataset_meta.csv.
# ============================================================
# status['updated_at'] duoc parse co tz (UTC); 'utc_ts' tu dataset_meta.csv lai la tz-naive
# (do train['date'] goc khong co tz) -> bo tz cua status de 2 ben cung dang (naive, cung mot
# moc UTC thuc te nen khong lech gio tri, chi bo nhan tz de pandas cho phep tru).
status['updated_at'] = status['updated_at'].dt.tz_localize(None)
status['t'] = (status['updated_at'] - pd.Timestamp('1970-01-01')).dt.total_seconds() / 3600.0
status = status.sort_values(['segment_id', 't'])
seg_t = {sid: g['t'].values for sid, g in status.groupby('segment_id')}
seg_v = {sid: g['velocity'].values.astype(np.float32) for sid, g in status.groupby('segment_id')}

target_t = ((keys['utc_ts'] - pd.Timestamp('1970-01-01')).dt.total_seconds() / 3600.0).values

X_seq = np.zeros((len(df), SEQ_LEN, 3), dtype=np.float32)   # [vel, dt, valid]
n_missing = 0
for i, (sid, tt) in enumerate(zip(keys['segment_id'].values, target_t)):
    t_arr = seg_t.get(sid)
    if t_arr is None:
        n_missing += 1
        continue
    v_arr = seg_v[sid]
    if CAUSAL_ONLY:
        cand = np.where(t_arr <= tt)[0]
        idx = cand[-SEQ_LEN:]                      # SEQ_LEN lan do gan nhat truoc tt (da sap xep theo thoi gian)
    else:
        idx = np.sort(np.argsort(np.abs(t_arr - tt))[:SEQ_LEN])   # gan nhat 2 phia, xep lai theo thoi gian
    k = len(idx)
    if k == 0:
        n_missing += 1
        continue
    dt = t_arr[idx] - tt                           # gio, am = lan do truoc moc du doan
    X_seq[i, SEQ_LEN - k:, 0] = np.clip(v_arr[idx], 0, 100) / 100.0
    X_seq[i, SEQ_LEN - k:, 1] = np.sign(dt) * np.log1p(np.abs(dt)) / 10.0
    X_seq[i, SEQ_LEN - k:, 2] = 1.0                # padding o dau chuoi, co mask

print(f"So dong: {len(df)} | SEQ_LEN={SEQ_LEN} | CAUSAL_ONLY={CAUSAL_ONLY}")
print(f"Dong khong co lan do van toc nao: {n_missing} ({n_missing / len(df):.1%})")
print(f"So dac trung tinh: {len(static_cols)}")

# ============================================================
# 3. CHIA TRAIN / TEST (giong model.py) + VALIDATION de early stopping
# ============================================================
idx_all = np.arange(len(df))
if SPLIT_MODE == 'date':
    from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
    vn_day = (keys['utc_ts'] + pd.Timedelta(hours=7)).dt.normalize()     # ngay lich theo gio VN
    grp = pd.factorize(vn_day)[0]
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=DATE_CV_SEED).split(idx_all, y, grp))
    idx_train, idx_test = folds[FOLD]
    # validation (early stopping) cung tach THEO NGAY de khong ro ri thong tin cung ngay vao viec dung som
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=RANDOM_STATE)
                .split(idx_train, y[idx_train], grp[idx_train]))
    idx_tr, idx_val = idx_train[a], idx_train[b]
    print(f"[SPLIT_MODE=date] fold {FOLD}/5 | so ngay train: {len(set(grp[idx_train]))} | so ngay test: {len(set(grp[idx_test]))}")
else:
    idx_train, idx_test = train_test_split(
        idx_all, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    idx_tr, idx_val = train_test_split(
        idx_train, test_size=0.1, random_state=RANDOM_STATE, stratify=y[idx_train]
    )

scaler = StandardScaler().fit(X_static[idx_tr])     # chi fit tren train
X_static = scaler.transform(X_static).astype(np.float32)

print(f"Train: {len(idx_tr)} | Val: {len(idx_val)} | Test: {len(idx_test)}")

# ============================================================
# 4. MO HINH (PyTorch)
# ============================================================
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
except ImportError:
    raise SystemExit("Chua cai PyTorch. Chay: pip install torch  (hoac xem requirements.txt)")

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")


class TrafficLSTM(nn.Module):
    def __init__(self, seq_in, static_in, n_classes, hidden=HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(seq_in, hidden, num_layers=NUM_LAYERS,
                            batch_first=True, dropout=DROPOUT)
        self.static = nn.Sequential(nn.Linear(static_in, 64), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(hidden + 64, 64), nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(64, n_classes),
        )

    def forward(self, seq, stat):
        _, (h, _) = self.lstm(seq)                 # h: (num_layers, B, hidden)
        z = torch.cat([h[-1], self.static(stat)], dim=1)
        return self.head(z)


def make_loader(idx, shuffle):
    ds = TensorDataset(torch.from_numpy(X_seq[idx]),
                       torch.from_numpy(X_static[idx]),
                       torch.from_numpy(y[idx]).long())
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds = []
    for seq, stat, _ in loader:
        preds.append(model(seq.to(device), stat.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(preds)


train_loader = make_loader(idx_tr, True)
val_loader = make_loader(idx_val, False)
test_loader = make_loader(idx_test, False)

model = TrafficLSTM(seq_in=3, static_in=X_static.shape[1], n_classes=len(class_names)).to(device)

# class weight 'balanced' -> giong class_weight cua Random Forest
cw = compute_class_weight('balanced', classes=np.arange(len(class_names)), y=y[idx_tr])
criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=4)

# ============================================================
# 5. HUAN LUYEN (early stopping theo F1-macro tren validation)
# ============================================================
print(f"\n{'=' * 60}\nHuan luyen: LSTM\n{'=' * 60}")
best_f1, best_state, bad_epochs = -1.0, None, 0
history = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for seq, stat, yb in train_loader:
        seq, stat, yb = seq.to(device), stat.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(seq, stat), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(yb)
    train_loss = total_loss / len(idx_tr)

    val_pred = predict(model, val_loader)
    val_acc = accuracy_score(y[idx_val], val_pred)
    val_f1 = f1_score(y[idx_val], val_pred, average='macro', zero_division=0)
    scheduler.step(val_f1)
    history.append({'epoch': epoch, 'train_loss': train_loss, 'val_acc': val_acc, 'val_f1_macro': val_f1})
    print(f"Epoch {epoch:3d} | loss {train_loss:.4f} | val acc {val_acc:.4f} | val F1-macro {val_f1:.4f}")

    if val_f1 > best_f1:
        best_f1, best_state, bad_epochs = val_f1, copy.deepcopy(model.state_dict()), 0
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f"Early stopping tai epoch {epoch} (best val F1-macro = {best_f1:.4f})")
            break

model.load_state_dict(best_state)

# ============================================================
# 6. DANH GIA TREN TAP TEST
# ============================================================
y_test = y[idx_test]
y_pred = predict(model, test_loader)

res = {
    'accuracy': accuracy_score(y_test, y_pred),
    'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
    'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
    'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
    'f1_weighted': f1_score(y_test, y_pred, average='weighted', zero_division=0),
}
print(f"\nAccuracy          : {res['accuracy']:.4f}")
print(f"Precision (macro) : {res['precision_macro']:.4f}")
print(f"Recall (macro)    : {res['recall_macro']:.4f}")
print(f"F1-score (macro)  : {res['f1_macro']:.4f}")
print(f"F1-score (weighted): {res['f1_weighted']:.4f}")
print("\nBao cao chi tiet theo tung lop:")
print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

# ============================================================
# 7. LUU KET QUA (gop vao model_results.json de diagram.py ve chung)
# ============================================================
# y_test tu model.py trung voi y_test o day (cung cach chia) -> kiem tra de chac chan
try:
    if SPLIT_MODE != 'random':
        raise FileNotFoundError   # chia theo ngay: khong doi chieu voi y_test.npy cua model.py
    y_test_saved = np.load('y_test.npy')
    assert np.array_equal(y_test_saved, y_test), (
        "y_test.npy (tu model.py) khac y_test cua LSTM -> model.py dang chay SPLIT_MODE='group' "
        "hoac dataset da doi sau khi chay model.py. Dat SPLIT_MODE='random' roi chay lai model.py.")
except FileNotFoundError:
    np.save('y_test.npy', y_test)
    with open('class_names.json', 'w') as f:
        json.dump(class_names, f)

np.save('y_pred_LSTM.npy', y_pred)
pd.DataFrame(history).to_csv('lstm_history.csv', index=False)
torch.save(best_state, 'lstm_best.pt')

try:
    with open('model_results.json') as f:
        results = json.load(f)
except FileNotFoundError:
    results = {}
results['LSTM'] = {k: float(v) for k, v in res.items()}
with open('model_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\nDa luu: y_pred_LSTM.npy, lstm_history.csv, lstm_best.pt, model_results.json (them muc 'LSTM')")
