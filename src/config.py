"""Central path and configuration loader for Major-Project-Group6."""
import json
import os
from pathlib import Path

# Allow scripts/run_all.py (FAST=1) to isolate outputs into a temporary directory
_env_root = os.environ.get("PROJECT_ROOT")
PROJECT_ROOT = Path(_env_root).resolve() if _env_root else Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.json"
if CONFIG_PATH.exists():
    with open(CONFIG_PATH, encoding="utf-8") as _f:
        CONFIG = json.load(_f)
else:
    CONFIG = {
        "random_state": 40,
        "seeds": [40, 41, 42],
        "split": {
            "mode": "random",
            "test_size": 0.2,
            "val_size": 0.1,
            "cv_folds": 3,
            "date_cv_folds": 5,
            "date_cv_seed": 40,
        },
        "model": {
            "scoring": "f1_macro",
            "rf_n_iter": 25,
            "gb_n_iter": 8,
            "lstm": {
                "seq_len": 10,
                "causal_only": True,
                "hidden": 64,
                "num_layers": 2,
                "dropout": 0.3,
                "batch_size": 256,
                "epochs": 80,
                "patience": 10,
                "lr": 1e-3,
            },
        },
        "paths": {
            "data_raw": "data/raw",
            "data_processed": "data/processed",
            "data_splits": "data/splits",
            "checkpoints": "artifacts/checkpoints",
            "predictions": "artifacts/predictions",
            "tables": "artifacts/tables",
            "figures": "artifacts/figures",
            "docs": "docs",
            "archive": "experiments_archive",
        },
    }

_paths = CONFIG["paths"]
DATA_RAW = PROJECT_ROOT / _paths["data_raw"]
DATA_PROCESSED = PROJECT_ROOT / _paths["data_processed"]
DATA_SPLITS = PROJECT_ROOT / _paths["data_splits"]
CHECKPOINTS_DIR = PROJECT_ROOT / _paths["checkpoints"]
PREDICTIONS_DIR = PROJECT_ROOT / _paths["predictions"]
TABLES_DIR = PROJECT_ROOT / _paths["tables"]
FIGURES_DIR = PROJECT_ROOT / _paths["figures"]
DOCS_DIR = PROJECT_ROOT / _paths["docs"]
ARCHIVE_DIR = PROJECT_ROOT / _paths["archive"]

# Commonly used files
RAW_TRAIN = DATA_RAW / "train.csv"
RAW_SEG_STATUS = DATA_RAW / "segment_status.csv"
RAW_SEGMENTS = DATA_RAW / "segments.csv"
RAW_STREETS = DATA_RAW / "streets.csv"

PROCESSED_DATA = DATA_PROCESSED / "dataset_processed.csv"
PROCESSED_META = DATA_PROCESSED / "dataset_meta.csv"

SPLIT_TEST_IDX = DATA_SPLITS / "test_idx.npy"
SPLIT_Y_TEST = DATA_SPLITS / "y_test.npy"

MODEL_RESULTS_JSON = TABLES_DIR / "model_results.json"
BEST_PARAMS_JSON = TABLES_DIR / "best_params.json"
CLASS_NAMES_JSON = TABLES_DIR / "class_names.json"
FEATURE_IMPORTANCE_CSV = TABLES_DIR / "feature_importance.csv"


def ensure_dirs():
    """Create all output directories if they do not exist."""
    for d in (DATA_PROCESSED, DATA_SPLITS, CHECKPOINTS_DIR, PREDICTIONS_DIR, TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
