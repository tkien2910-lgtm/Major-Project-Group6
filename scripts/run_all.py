"""
RUN_ALL.PY - dieu phoi chay pipeline theo dung thu tu (goi cac module trong src/).

    python scripts/run_all.py                  # PIPELINE CHINH: fullclean -> model -> lstm_model -> error_analysis -> diagram -> check_pipeline
    python scripts/run_all.py extras           # THUC NGHIEM BO SUNG: bang 1, chia theo segment/ngay, ablation, permutation, bang cuoi, hinh
    python scripts/run_all.py all              # chinh + bo sung => tai tao TOAN BO ket qua trong bao cao
    python scripts/run_all.py fullclean model  # chi cac buoc chi dinh (chay theo thu tu chuan)
    FAST=1 python scripts/run_all.py all       # CHAY THU NHANH trong thu muc tam (khong ghi de ket qua that)

Ghi chu:
- model.py (tuning) chay lau, tren 1 CPU khoang 30 phut; lstm_multiseed + lstm_date_split them ~30 phut.
- Cac buoc can PyTorch: lstm_model, lstm_multiseed, lstm_date_split.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STEPS = {
    'fullclean': 'src/data/fullclean.py',
    'model': 'src/models/model.py',
    'lstm_model': 'src/models/lstm_model.py',
    'error_analysis': 'src/evaluation/error_analysis.py',
    'diagram': 'src/visualization/diagram.py',
    'extra_experiments': 'src/evaluation/extra_experiments.py',
    'lstm_multiseed': 'src/models/lstm_multiseed.py',
    'analysis_experiments': 'src/evaluation/analysis_experiments.py',
    'lstm_date_split': 'src/models/lstm_date_split.py',
    'make_final_tables': 'src/visualization/make_final_tables.py',
    'analysis_figures': 'src/visualization/analysis_figures.py',
    'check_pipeline': 'src/data/check_pipeline.py',
}

MAIN = ['fullclean', 'model', 'lstm_model', 'error_analysis', 'diagram', 'check_pipeline']
EXTRAS = [
    'extra_experiments', 'lstm_multiseed', 'analysis_experiments', 'lstm_date_split',
    'make_final_tables', 'analysis_figures', 'check_pipeline',
]
ORDER = list(STEPS.keys())

args = sys.argv[1:]
if not args:
    chosen = MAIN
elif args == ['extras']:
    chosen = EXTRAS
elif args == ['all']:
    chosen = [s for s in ORDER if s in MAIN or s in EXTRAS]
else:
    unknown = [s for s in args if s not in ORDER]
    if unknown:
        sys.exit(f"Buoc khong hop le: {unknown}. Cac buoc: {ORDER} hoac: extras | all")
    chosen = [s for s in ORDER if s in args]

env = dict(os.environ)
workdir = ROOT

if os.environ.get('FAST') == '1':
    # Chay thu nhanh o thu muc tam de KHONG ghi de ket qua that cua du an
    workdir = Path(tempfile.mkdtemp(prefix='smoke_'))
    for rel in [
        'configs/config.json',
        'data/raw/train.csv',
        'data/raw/segment_status.csv',
        'data/raw/segments.csv',
        'data/raw/streets.csv',
        'data/processed/dataset_processed.csv',
        'data/processed/dataset_meta.csv',
        'data/splits/test_idx.npy',
        'data/splits/y_test.npy',
        'artifacts/predictions/y_pred_Random_Forest.npy',
        'artifacts/tables/best_params.json',
        'artifacts/tables/feature_importance.csv',
        'artifacts/tables/model_results.json',
        'artifacts/tables/class_names.json',
    ]:
        src = ROOT / rel
        if src.exists():
            dst = workdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
    env['PROJECT_ROOT'] = str(workdir)
    print(f"[FAST] Chay thu voi PROJECT_ROOT={workdir} (khong dong vao ket qua that).")

for step in chosen:
    script_path = ROOT / STEPS[step]
    print(f"\n{'#' * 70}\n# {STEPS[step]}\n{'#' * 70}", flush=True)
    if subprocess.call([sys.executable, str(script_path)], cwd=ROOT, env=env) != 0:
        sys.exit(f"Loi o buoc {STEPS[step]} -> dung lai.")

print("\nHoan tat." + (f" (thu muc thu nghiem: {workdir})" if workdir != ROOT else ""))
