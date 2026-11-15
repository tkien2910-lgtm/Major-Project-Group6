"""
LSTM_MULTISEED.PY - chay lai lstm_model.py voi nhieu seed MA KHONG ghi de ket qua hien co.

Cach hoat dong: voi moi seed, tao thu muc tam, chep lstm_model.py (doi dong RANDOM_STATE = 40
thanh seed) + 3 file du lieu vao do, chay o do, roi doc ket qua LSTM. Seed nao cung dung cung
cach chia train/test (random_state = seed) nhu extra_experiments.py -> so sanh duoc voi RF/GB
cung seed trong extra_results_runs.csv.

Dung (chay trong thu muc du an, da pip install torch):
    python lstm_multiseed.py            # seed 41 42
    python lstm_multiseed.py 41 42 43   # tu chon seed
"""
import json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd

os.chdir(Path(__file__).resolve().parent)   # luon chay trong thu muc chua script, bat ke terminal dang o dau

SEEDS = [int(s) for s in sys.argv[1:]] or [41, 42]
NEED = ['dataset_processed.csv', 'dataset_meta.csv', 'segment_status.csv']
src = Path('lstm_model.py').read_text(encoding='utf-8')
assert re.search(r'^RANDOM_STATE = 40\s*$', src, re.M), "Khong thay dong 'RANDOM_STATE = 40' trong lstm_model.py"

rows = []
for seed in SEEDS:
    tmp = Path(tempfile.mkdtemp(prefix=f'lstm_seed{seed}_'))
    for f in NEED:
        shutil.copy(f, tmp / f)
    (tmp / 'lstm_model.py').write_text(
        re.sub(r'^RANDOM_STATE = 40\s*$', f'RANDOM_STATE = {seed}', src, flags=re.M), encoding='utf-8')
    print(f'\n=== seed {seed} (thu muc tam: {tmp}) ===', flush=True)
    if subprocess.call([sys.executable, 'lstm_model.py'], cwd=tmp) != 0:
        sys.exit(f'LSTM loi o seed {seed}')
    res = json.load(open(tmp / 'model_results.json'))['LSTM']
    hist = pd.read_csv(tmp / 'lstm_history.csv')                 # ghi them so epoch da chay + F1 validation tot nhat
    vcol = [c for c in hist.columns if 'f1' in c.lower() and 'val' in c.lower()]
    rows.append(dict(seed=seed, epochs_run=len(hist), best_epoch=int(hist[vcol[0]].idxmax()) + 1 if vcol else None,
                     best_val_f1=float(hist[vcol[0]].max()) if vcol else None, **res))
    pd.DataFrame(rows).to_csv('lstm_multiseed_runs.csv', index=False)

df = pd.DataFrame(rows)
print('\n', df[['seed', 'accuracy', 'f1_macro', 'f1_weighted']].round(4).to_string(index=False))
print('\nTrung binh:', df[['accuracy', 'f1_macro']].mean().round(4).to_dict())
print("Ket qua da luu: lstm_multiseed_runs.csv (them ket qua seed 40 trong model_results.json: acc 0.5784, F1-macro 0.4815)")
