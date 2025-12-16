from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA = DATA_DIR / 'raw' / 'cardio_train.csv'
PROCESSED_DATA = DATA_DIR / 'processed' / 'cardio_clean.csv'
FEATURE_COLS = [
    'age','height','weight','gender','ap_hi','ap_lo',
    'cholesterol','gluc','smoke','alco','active'
]
TARGET_COL = 'cardio'
