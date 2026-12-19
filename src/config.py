"""Paths and constants shared by every step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
SEARCH_ITERATIONS = 20
N_JOBS = 8

TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
PROTECTED = ["gender", "SeniorCitizen"]
