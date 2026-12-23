"""
LSTM_DATE_SPLIT.PY - chay LSTM voi cach chia THEO NGAY (5 fold, cung fold voi analysis_experiments.py phan C).

Moi fold chay trong thu muc tam (khong ghi de lstm_best.pt / model_results.json goc), ket qua gop vao
lstm_date_runs.csv. Chay tiep duoc neu bi ngat (bo qua fold da co). Can PyTorch.

    python lstm_date_split.py          # ca 5 fold (moi fold vai phut tren CPU)
    python lstm_date_split.py 0 1      # chi fold 0 va 1
    FAST=1 python lstm_date_split.py   # chi fold 0, 3 epoch (chay thu)
"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd

os.chdir(Path(__file__).resolve().parent)

FAST = os.environ.get('FAST') == '1'
FOLDS = [int(a) for a in sys.argv[1:]] or ([0] if FAST else [0, 1, 2, 3, 4])
NEED = ['dataset_processed.csv', 'dataset_meta.csv', 'segment_status.csv', 'lstm_model.py']
OUT = 'lstm_date_runs.csv'

rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) and not FAST else []
done = {int(r['fold']) for r in rows}

for fold in FOLDS:
    if fold in done:
        print(f'fold {fold}: da co ket qua, bo qua', flush=True)
        continue
    tmp = Path(tempfile.mkdtemp(prefix=f'lstm_date_fold{fold}_'))
    for f in NEED:
        shutil.copy(f, tmp / f)
    env = dict(os.environ, LSTM_SPLIT='date', LSTM_FOLD=str(fold))
    print(f'\n=== LSTM chia theo ngay | fold {fold} (thu muc tam: {tmp}) ===', flush=True)
    if subprocess.call([sys.executable, 'lstm_model.py'], cwd=tmp, env=env) != 0:
        sys.exit(f'LSTM loi o fold {fold}')
    res = json.load(open(tmp / 'model_results.json'))['LSTM']
    hist = pd.read_csv(tmp / 'lstm_history.csv')
    rows.append(dict(fold=fold, epochs_run=len(hist), **res))
    pd.DataFrame(rows).to_csv(OUT if not FAST else 'lstm_date_runs_fast.csv', index=False)
    shutil.rmtree(tmp, ignore_errors=True)

df = pd.DataFrame(rows)
print('\n', df[['fold', 'epochs_run', 'accuracy', 'f1_macro']].round(4).to_string(index=False))
print('\nTrung binh:', df[['accuracy', 'f1_macro']].mean().round(4).to_dict())
