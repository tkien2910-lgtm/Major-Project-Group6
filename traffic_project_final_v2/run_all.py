"""
RUN_ALL.PY - chay pipeline theo dung thu tu.

    python run_all.py                  # PIPELINE CHINH: fullclean -> model -> lstm_model -> error_analysis -> diagram -> check_pipeline
    python run_all.py extras           # THUC NGHIEM BO SUNG (bang 1, chia theo segment/ngay, ablation, permutation, bang cuoi, hinh)
    python run_all.py all              # chinh + bo sung  => tai tao TOAN BO ket qua trong bao cao
    python run_all.py fullclean model  # chi cac buoc chi dinh (chay theo thu tu chuan)
    FAST=1 python run_all.py all       # CHAY THU NHANH trong thu muc tam (khong ghi de ket qua that)

Ghi chu: model.py (tuning) chay lau, tren 1 CPU khoang 30 phut; lstm_multiseed + lstm_date_split them ~30 phut.
Cac buoc can PyTorch: lstm_model, lstm_multiseed, lstm_date_split.
"""
import os, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = ['fullclean', 'model', 'lstm_model', 'error_analysis', 'diagram', 'check_pipeline']
EXTRAS = ['extra_experiments', 'lstm_multiseed', 'analysis_experiments', 'lstm_date_split',
          'make_final_tables', 'analysis_figures', 'check_pipeline']      # bang truoc, hinh sau (Hinh 3 doc final_results_all_splits.csv)
ORDER = ['fullclean', 'model', 'lstm_model', 'error_analysis', 'diagram', 'extra_experiments', 'lstm_multiseed',
         'analysis_experiments', 'lstm_date_split', 'make_final_tables', 'analysis_figures', 'check_pipeline']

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

workdir = HERE
if os.environ.get('FAST') == '1':
    # Chay thu nhanh o thu muc tam de KHONG ghi de ket qua that cua du an
    workdir = Path(tempfile.mkdtemp(prefix='smoke_'))
    for f in list(HERE.glob('*.py')) + [HERE / n for n in ['train.csv', 'segment_status.csv', 'segments.csv', 'streets.csv', 'best_params.json', 'test_idx.npy', 'y_test.npy', 'y_pred_Random_Forest.npy', 'feature_importance.csv', 'model_results.json', 'dataset_processed.csv', 'dataset_meta.csv'] if (HERE / n).exists()]:
        shutil.copy(f, workdir / f.name)
    print(f"[FAST] Chay thu trong {workdir} (khong dong vao ket qua that). Ket qua chi de kiem tra pipeline chay duoc.")

for step in chosen:
    print(f"\n{'#' * 70}\n# {step}.py\n{'#' * 70}", flush=True)
    if subprocess.call([sys.executable, f'{step}.py'], cwd=workdir) != 0:
        sys.exit(f"Loi o buoc {step}.py -> dung lai.")
print("\nHoan tat." + (f" (thu muc thu nghiem: {workdir})" if workdir != HERE else ""))
