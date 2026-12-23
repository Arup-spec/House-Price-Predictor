# House Price Prediction System (Indian Metro Real Estate)

An end-to-end, modular Machine Learning system that predicts residential property selling prices across six major Indian metropolitan cities (**Bangalore, Chennai, Delhi, Hyderabad, Kolkata, and Mumbai**) using **Scikit-learn Pipelines**, leak-free preprocessing, cross-validated regression modeling, saved artifacts, unit tests, and a decoupled Streamlit UI.

---

## Problem Statement & Objectives

Real-world Indian property portals contain duplicate listings, disguised missing values, cross-city neighborhood name collisions, high-cardinality localities, and extreme price skewness. Basic notebook scripts often leak validation data, ignore disguised sentinels, or fail when connected to a live frontend.

**Objectives:**
- Build a reproducible, production-style Python ML pipeline (not a single monolithic notebook).
- Prevent data leakage by fitting all imputers, scalers, and encoders strictly on training data inside `ColumnTransformer` + `Pipeline`.
- Compare **Linear Regression**, **Random Forest Regressor**, and **Gradient Boosting Regressor** objectively using identical 5-fold cross-validation splits.
- Persist the best model and metadata (`artifacts/`) and expose a clean, validated prediction API (`src/predict.py`) consumed by both unit tests and `app.py`.

---

## Technology Stack

- **Language:** Python 3.13
- **Data & Numerics:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`LinearRegression`, `RandomForestRegressor`, `GradientBoostingRegressor`, `Pipeline`, `ColumnTransformer`, `TransformedTargetRegressor`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `train_test_split`, `RandomizedSearchCV`, `cross_validate`)
- **Visualization:** Matplotlib, Seaborn
- **Persistence & Testing:** Joblib, Pytest
- **Frontend:** Streamlit (`app.py`, strictly decoupled from training code)

---

## Dataset Description

The combined dataset ([data/house_data.csv](data/house_data.csv)) merges real residential property listings from six Indian metro CSVs (`Bangalore.csv`, `Chennai.csv`, `Delhi.csv`, `Hyderabad.csv`, `Kolkata.csv`, `Mumbai.csv`):

- **Raw Volume:** `32,963` rows × `41` columns (`3,828` exact duplicates removed → `29,135` unique listings)
- **Target Variable:** `Price` (in INR; ranges from `INR 20.00 Lakh` to `INR 85.46 Cr`, median `INR 67.11 Lakh`, raw skewness `13.92`)
- **Core Features:** `City`, `Location` (`1,790` unique `(City, Location)` pairs; `12` location names overlap across cities), `Area` (sq. ft.), `No. of Bedrooms`, `Resale` (`0` = New, `1` = Resale)
- **Amenities & Furnishing Proxies (35 binary columns):** `CarParking`, `LiftAvailable`, `PowerBackup`, `24X7Security`, `Gymnasium`, `SwimmingPool`, `ClubHouse`, `AC`, `BED`, `Sofa`, `TV`, `Wardrobe`, `Refrigerator`, etc.
- **Disguised Missingness Discovery:** Explicit `NaN` count is `0`, yet **`71.8%` of unique listings** (`20,909` rows) encode undisclosed amenities as sentinel **`9`** — varying from **`4.2%`** in Hyderabad to **`99.1%`** in Kolkata (Missing Not At Random).

---

## Project Architecture

```text
House-Price-Predictor/
├── data/
│   ├── raw/                        # Individual city CSVs
│   └── house_data.csv              # Combined multi-city dataset
├── notebooks/
│   └── exploratory_analysis.ipynb  # Interactive EDA storytelling notebook
├── src/
│   ├── config.py                   # Centralized paths, schemas & constants
│   ├── data_utils.py               # Download, schema validation & inspection
│   ├── eda.py                      # Reproducible EDA & 7 saved plots
│   ├── preprocessing.py            # Custom feature engineer + ColumnTransformer
│   ├── train.py                    # Tuning, 5-fold CV & model selection
│   ├── evaluate.py                 # Metrics, CSV comparison & diagnostic plots
│   └── predict.py                  # Validated inference backend & CLI demo
├── artifacts/
│   ├── best_model.joblib           # Saved winning Pipeline
│   └── metadata.json               # Model config, metrics, feature importances
├── reports/
│   ├── eda_summary.txt
│   ├── model_comparison.csv
│   └── visualizations/             # 11 saved EDA & evaluation charts
├── tests/
│   └── test_prediction.py          # Pytest unit & inference tests
├── app.py                          # Decoupled Streamlit web application
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Data Preprocessing & Feature Engineering Methodology

1. **Deduplication & Core Validity:** Exact duplicates (`3,828`) are removed prior to splitting so repeated listings never leak across train and test sets. Valid high-value luxury properties are intentionally preserved.
2. **City-Stratified Split:** Reproducible `80/20` split (`23,308` train / `5,827` untouched test) stratified by `City`.
3. **Training-Only Sanity Filter:** `114` extreme price-per-sqft scraping typos (`< INR 800/sqft` or `> INR 200,000/sqft`) are filtered **only from `X_train`**, leaving the test set completely untouched.
4. **Stateless Row-Wise Engineering (`HousingFeatureEngineer`):**
   - Resolves cross-city collisions (`CityLocation = City + " - " + Location`).
   - Decodes sentinel `9 -> NaN` in all 35 amenity columns and adds `AmenitiesDisclosed` to preserve MNAR signal.
   - Engineers `AreaPerBedroom`, `TotalAmenities`, and `FurnishingScore`.
5. **Leak-Free `ColumnTransformer` (fit strictly on training data):**
   - Numeric features → `SimpleImputer(strategy="median")` + `StandardScaler()`
   - Binary/amenity features → `SimpleImputer(strategy="most_frequent")`
   - `City` → `OneHotEncoder(handle_unknown="ignore")`
   - `CityLocation` → `OneHotEncoder(handle_unknown="ignore", min_frequency=10)` (compressing `1,790` pairs to `441` stable location columns; `489` total features).

---

## Machine Learning Models & Verified Evaluation Results

All three models were evaluated with identical 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) and scored on the untouched `5,827`-row test set:

| Model | 5-Fold CV RMSE (Lakhs) | 5-Fold CV MAE (Lakhs) | 5-Fold CV R² | Train R² | Test MAE (Lakhs) | Test MedAE (Lakhs) | Test RMSE (Lakhs) | Test R² | Test Log10-R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** *(Selected)* | **179.43** | **56.33** | **0.2326** | 0.2909 | **59.20** | 21.98 | **209.84** | **0.1770** | **0.3613** |
| Random Forest | 180.17 | 56.46 | 0.2253 | 0.3506 | 59.31 | **21.57** | 209.93 | 0.1763 | 0.3506 |
| Linear Regression | 180.53 | 71.69 | 0.2203 | 0.2564 | 75.04 | 35.04 | 212.07 | 0.1594 | -3.3065 |

### Why Gradient Boosting Won & Practical Interpretation
- **Generalization over Training Fit:** Random Forest achieved higher training R² (`0.3506`) than Gradient Boosting (`0.2909`), but Gradient Boosting generalized better on both 5-fold CV and the untouched test set.
- **Log-Target Transformation:** Wrapping tree ensembles in `TransformedTargetRegressor(log1p/expm1)` prevents luxury tail properties from dominating splits and guarantees positive predictions (whereas baseline Linear Regression produced `53` negative test predictions).
- **Interpreting Accuracy:** Median Absolute Error is **`INR 21.98 Lakh`**, with residuals centered cleanly around zero (`log10(Actual/Predicted)` median `-0.015`). Raw RMSE (`INR 209.84 Lakh`) and R² (`0.177`) reflect unobserved structural attributes (floor number, building age, furnishing condition) plus ~0.4–1% scraped order-of-magnitude price typos present in the untouched test split (`R² = 0.2521` on clean price/sqft test rows).

---

## Installation & Execution (Windows 11 / VS Code)

```powershell
cd "c:\vs code\Intership_Projects\House-Price-Predictor"

# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Inspect dataset
python -m src.data_utils

# 4. Generate EDA charts & summary
python -m src.eda

# 5. Verify preprocessing pipeline
python -m src.preprocessing

# 6. Train, tune, evaluate & save model artifacts
python -m src.train

# 7. Run sample CLI predictions
python -m src.predict

# 8. Run unit tests
pytest -v

# 9. Launch optional Streamlit web app
streamlit run app.py
```

---

## Sample Prediction Usage (Python API)

```python
from src.predict import predict_house_price

result = predict_house_price({
    "City": "Mumbai",
    "Location": "Andheri West",
    "Area": 1150,
    "No. of Bedrooms": 2,
    "Resale": 1,
    "CarParking": 1,
    "LiftAvailable": 1,
})
print(result["formatted_price"], "|", result["estimated_price_per_sqft"])
```

---

## Future Improvements

- Add external micro-market features (metro station distance, property age, floor level, builder tier).
- Benchmark **XGBoost / LightGBM / CatBoost** and **Huber / quantile loss** to improve robustness against scraped portal typos and output prediction intervals (e.g., 10th–90th percentile price range).
- Containerize the Streamlit + FastAPI inference service with Docker and add GitHub Actions CI for automated `pytest` checks.
