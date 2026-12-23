"""Central configuration for the House Price Prediction System.

Keeping paths, dataset URLs, column schemas, and modeling constants in a
single module ensures consistency across EDA, preprocessing, training,
evaluation, prediction, and future Streamlit integration.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Directory Paths (OS-independent for Windows 11 / macOS / Linux)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATASET_PATH = DATA_DIR / "house_data.csv"
DB_PATH = PROCESSED_DATA_DIR / "estateiq.db"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessing_pipeline.joblib"

REPORTS_DIR = PROJECT_ROOT / "reports"
VISUALIZATIONS_DIR = REPORTS_DIR / "visualizations"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
CITY_WISE_METRICS_PATH = REPORTS_DIR / "city_wise_metrics.csv"

# ---------------------------------------------------------------------------
# Real-World Indian Metropolitan Housing Dataset Sources
# ---------------------------------------------------------------------------
# Source: Public Indian Metropolitan Areas Housing Dataset (Makaan.com listings)
RAW_CITY_URLS = {
    "Bangalore": "https://raw.githubusercontent.com/anish2105/House-Price-Prediction/master/Bangalore.csv",
    "Chennai": "https://raw.githubusercontent.com/anish2105/House-Price-Prediction/master/Chennai.csv",
    "Delhi": "https://raw.githubusercontent.com/anish2105/House-Price-Prediction/master/Delhi.csv",
    "Hyderabad": "https://raw.githubusercontent.com/anish2105/House-Price-Prediction/master/Hyderabad.csv",
    "Kolkata": "https://raw.githubusercontent.com/anish2105/House-Price-Prediction/master/Kolkata.csv",
    "Mumbai": "https://raw.githubusercontent.com/anish2105/House-Price-Prediction/master/Mumbai.csv",
}

# ---------------------------------------------------------------------------
# Schema Definition (Raw -> Standardized Column Mapping)
# ---------------------------------------------------------------------------
TARGET_COLUMN = "Price"
CITY_COLUMN = "City"
LOCATION_COLUMN = "Location"
CORE_NUMERIC_COLUMNS = ["Area", "No. of Bedrooms"]
BINARY_STATUS_COLUMNS = ["Resale"]

# In this dataset, `9` inside amenity columns means "Not Disclosed / Missing"
AMENITY_MISSING_SENTINEL = 9

# All 35 binary amenity & furnishing-indicator columns in the raw dataset
AMENITY_COLUMNS = [
    "MaintenanceStaff",
    "Gymnasium",
    "SwimmingPool",
    "LandscapedGardens",
    "JoggingTrack",
    "RainWaterHarvesting",
    "IndoorGames",
    "ShoppingMall",
    "Intercom",
    "SportsFacility",
    "ATM",
    "ClubHouse",
    "School",
    "24X7Security",
    "PowerBackup",
    "CarParking",
    "StaffQuarter",
    "Cafeteria",
    "MultipurposeRoom",
    "Hospital",
    "WashingMachine",
    "Gasconnection",
    "AC",
    "Wifi",
    "Children'splayarea",
    "LiftAvailable",
    "BED",
    "VaastuCompliant",
    "Microwave",
    "GolfCourse",
    "TV",
    "DiningTable",
    "Sofa",
    "Wardrobe",
    "Refrigerator",
]

# Subset of amenity columns that serve as furnishing proxies
FURNISHING_INDICATOR_COLUMNS = [
    "WashingMachine",
    "AC",
    "Wifi",
    "BED",
    "Microwave",
    "TV",
    "DiningTable",
    "Sofa",
    "Wardrobe",
    "Refrigerator",
]

# ---------------------------------------------------------------------------
# Supported cities & strict input validation bounds
SUPPORTED_CITIES = [
    "Bangalore",
    "Chennai",
    "Delhi",
    "Hyderabad",
    "Kolkata",
    "Mumbai",
]
MIN_AREA_SQFT = 100.0
MAX_AREA_SQFT = 50000.0
MIN_BEDROOMS = 1
MAX_BEDROOMS = 15

# Reproducibility, Preprocessing & Modeling Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Minimum training-fold count for a (City, Location) pair to get its own OHE column
MIN_LOCATION_FREQUENCY = 10

# Conservative physical sanity bounds (INR/sqft) used ONLY to flag obvious
# scraping/decimal-entry errors in training data (valid luxury homes are kept)
PPS_MIN_THRESHOLD = 800
PPS_MAX_THRESHOLD = 200_000
