import os

from dotenv import load_dotenv
from nb_classification.utils.file_utils import ensure_dir
load_dotenv(override = True)

BASE_DATA_DIR = os.getenv("BASE_DATA_DIR", "./data")
RAW_DATA_TYPE = os.getenv("RAW_DATA_TYPE", "excel")
RANDOM_STATE = int(os.getenv("RANDOM_STATE", 42))
TARGET_VARIABLE = os.getenv("TARGET_VARIABLE", "Survival Status")
TEST_SIZE = float(os.getenv("TEST_SIZE", 0.25))
NOMINAL_VARS = ['Primary Tumor Site', 'Stage', 'Metastasis Site', 'Surgical Margin']
ORDINAL_VARS = ['Age', 'Extent of Tumor Resection', 'Differentiation', 'Tumor Size', 'COG']

class DataDirs:
    BASE = ensure_dir(BASE_DATA_DIR)
    ANALYSIS = ensure_dir(BASE_DATA_DIR + f"/analysis/{TARGET_VARIABLE}")
    IMPUTATION = ensure_dir(BASE_DATA_DIR + f"/imputation/{TARGET_VARIABLE}")
    RESULTS = ensure_dir(BASE_DATA_DIR + f"/results/{TARGET_VARIABLE}")
    FIGURES = ensure_dir(BASE_DATA_DIR + f"/figures/{TARGET_VARIABLE}")
    SHAP = ensure_dir(BASE_DATA_DIR + f"shap/{TARGET_VARIABLE}")
    CLASSIFICATION = ensure_dir(BASE_DATA_DIR + f"/classification/{TARGET_VARIABLE}")
    ANALYSIS_ARCHIVE = ensure_dir(BASE_DATA_DIR + f"/archive/analysis/{TARGET_VARIABLE}")
    IMPUTATION_ARCHIVE = ensure_dir(BASE_DATA_DIR + f"/archive/imputation/{TARGET_VARIABLE}")
    RESULTS_ARCHIVE = ensure_dir(BASE_DATA_DIR + f"/archive/results/{TARGET_VARIABLE}")
    FIGURES_ARCHIVE = ensure_dir(BASE_DATA_DIR + f"/archive/figures/{TARGET_VARIABLE}")