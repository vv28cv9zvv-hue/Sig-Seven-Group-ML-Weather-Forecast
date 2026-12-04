"""Central configuration for the rolling-window weather-forecasting package.

Every path is resolved relative to the package root, so the whole folder can be
copied anywhere (USB stick, another machine) and still run.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
GRIB = DATA / "grib"                      # 14 raw ERA5 files, era5_<year>_<low|high>.grib
REFERENCE = DATA / "reference"            # climate curve + test-period observations
PROCESSED = DATA / "processed"
HOURLY = PROCESSED / "hourly"             # per-year NetCDF written by the decoder
DAILY = PROCESSED / "daily"               # daily fields on the 12x12 grid
TARGETS = PROCESSED / "targets"           # the four targets, one row per day
FEATURES = PROCESSED / "features"         # rolling-window design matrices

MODEL_STORAGE = ROOT / "model_storage"    # output of train_models.py
BEST_MODELS = ROOT / "best_models"        # the four selected models, ready to run
RESULTS = ROOT / "results"                # one sub-folder per run
CONFIG_DIR = ROOT / "config"

# ------------------------------------------------------------------ experiment
TARGETS_LIST = ["Tmax", "Tmin", "Humidity", "Rain"]
WINDOWS = [3, 7, 14, 30]
ALGORITHMS = ["LightGBM", "RandomForest"]

TRAIN_END_YEAR = 2024
VALIDATION_YEAR = 2025
TEST_YEAR = 2026

# 0-based indices of the 2x2 centre block of the 12x12 grid (the target area)
CENTER_ROWS = [5, 6]
CENTER_COLS = [5, 6]

RAIN_THRESHOLD_MM = 0.1

# hyper-parameter search uses one inner chronological split (fit <= 2023, score 2024)
INNER_TRAIN_END = "2023-12-31"
INNER_VAL_YEAR = 2024
HPO_REFERENCE_WINDOW = 7

DROP_COLUMNS = ["date", "Tmax", "Tmin", "Humidity", "Rain", "split"]

UNITS = {"Tmax": "degC", "Tmin": "degC", "Humidity": "%", "Rain": "0/1"}

# short tag used in the name of a result folder
ALGO_TAG = {"LightGBM": "L", "RandomForest": "R"}


def target_column(task):
    return task


def is_classification(task):
    return task == "Rain"


def ensure_dirs():
    for p in (MODEL_STORAGE, RESULTS, FEATURES, DAILY, TARGETS, HOURLY):
        p.mkdir(parents=True, exist_ok=True)
