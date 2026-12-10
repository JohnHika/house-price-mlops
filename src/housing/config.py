"""Names, paths and the data contract shared by training and serving."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
HPM_HOME = Path(os.environ.get("HPM_HOME", Path.home() / "hpm"))
RAW_FILE = PROJECT_DIR / "data" / "raw" / "real_estate_valuation.xlsx"
PROCESSED_DIR = HPM_HOME / "data"

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT = "house-price-prediction"
MODEL_NAME = "house-price-regressor"
ALIAS = "champion"
PRIMARY_METRIC = "cv_rmse_mean"  # lower is better
# MLflow saves scikit-learn models in a format that loads only known types.
# Both tree ensembles need this one; nothing else is trusted.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Spreadsheet header -> short column name. "No" (a row number) is dropped.
COLUMNS = {
    "X1 transaction date": "transaction_date",
    "X2 house age": "house_age",
    "X3 distance to the nearest MRT station": "mrt_distance_m",
    "X4 number of convenience stores": "convenience_stores",
    "X5 latitude": "latitude",
    "X6 longitude": "longitude",
    "Y house price of unit area": "price_per_unit_area",
}
TARGET = "price_per_unit_area"
FEATURES = [name for name in COLUMNS.values() if name != TARGET]
PRICE_UNIT = "10,000 New Taiwan Dollars per ping (1 ping = 3.3 square metres)"

# A house that appears in neither the training nor the test data.
UNSEEN_EXAMPLE = {
    "transaction_date": 2013.417,
    "house_age": 12.0,
    "mrt_distance_m": 450.0,
    "convenience_stores": 6,
    "latitude": 24.975,
    "longitude": 121.54,
}
