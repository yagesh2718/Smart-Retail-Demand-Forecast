# config.py
import os

# Base Directories
DATA_DIR = 'data'
MODELS_DIR = 'models'
REPORTS_DIR = 'reports'

# Specific File Paths
RAW_TRAIN_PATH = os.path.join(DATA_DIR, 'raw', 'train.csv')
RAW_STORE_PATH = os.path.join(DATA_DIR, 'raw', 'store.csv')

CLEANED_DATA_PATH = os.path.join(DATA_DIR, 'processed', 'cleaned_data.csv')
ENGINEERED_DATA_PATH = os.path.join(DATA_DIR, 'processed', 'engineered_data.csv')

BEST_MODEL_PATH = os.path.join(MODELS_DIR, 'best_model.joblib')
METRICS_DIR = os.path.join(REPORTS_DIR, 'metrics')
FIGURES_DIR = os.path.join(REPORTS_DIR, 'figures')