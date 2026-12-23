# EstateIQ — Stage 1 Technical Audit Report

**Audit Date:** 2026-12-23  
**Repository:** `House-Price-Predictor` (evolving into **EstateIQ**)  
**Runtime Audited:** Python `3.13.3` | `streamlit==1.69.0` | `scikit-learn==1.10.0` | `pandas==3.1.2` | `numpy==2.5.5`

---

## 1. Existing Architecture & Verified Working Features
- **Data Pipeline (`src/config.py`, `src/data_utils.py`, `data/house_data.csv`):**
  - Combines 6 real Indian metro CSVs (`Bangalore`, `Chennai`, `Delhi`, `Hyderabad`, `Kolkata`, `Mumbai`) into `32,963` rows × `41` columns (`3,828` exact duplicates → `29,135` unique listings).
- **EDA (`src/eda.py`, `notebooks/exploratory_analysis.ipynb`, `reports/visualizations/01..07.png`):**
  - Documented severe `Price` skewness (`13.92` raw vs. `0.91` `log10`), cross-city location collisions (`12` shared locality names), and disguised missingness (`9` sentinel in `71.8%` of unique rows, MNAR across cities).
- **Preprocessing (`src/preprocessing.py`):**
  - City-stratified `80/20` split (`23,308` train / `5,827` untouched test), training-only PPS error filter (`114` rows removed → `23,194`), stateless `HousingFeatureEngineer`, and `ColumnTransformer`.
- **Training & Evaluation (`src/train.py`, `src/evaluate.py`, `artifacts/best_model.joblib`, `artifacts/metadata.json`, `reports/model_comparison.csv`):**
  - Trained `LinearRegression`, `RandomForestRegressor`, and `GradientBoostingRegressor`; selected `Gradient Boosting` via lowest 5-fold CV RMSE (`179.43 L`).
- **Inference & Tests (`src/predict.py`, `tests/test_prediction.py`):**
  - `11/11` existing `pytest` unit tests pass.
- **UI (`app.py`, `.streamlit/config.toml`, `static/*.jpg`):**
  - Editorial landing layout with 3 architectural visuals and live prediction forms.

---

## 2. Bugs, Compatibility & Validation Issues Identified

### A. Charting & Dependency Compatibility Issues
1. **Non-portable Chart API (`app.py` lines 898, 919, 945):** Uses `st.echarts_chart()`, which is unavailable on standard Streamlit versions (`>=1.38.0` declared in `requirements.txt`) and fails if deployed on older Streamlit releases. **Fix:** Replace with `plotly` (`st.plotly_chart`) across all pages.
2. **Unpinned `requirements.txt`:** Uses loose `>=` constraints (`pandas>=2.2.0`, `scikit-learn>=1.5.0`, `streamlit>=1.38.0`) while artifacts were serialized under `scikit-learn==1.10.0` / `numpy==2.5.5`. **Fix:** Pin exact tested versions and save explicit `models/best_model.joblib` + `models/preprocessing_pipeline.joblib` (and keep `artifacts/` synced for backward compatibility).
3. **Missing Platform Dependencies:** `plotly`, `shap`, `fpdf2`, `xgboost` are not yet installed.

### B. UI State & Input Validation Issues
4. **Predictor Prefill Bug (`app.py` lines 757–785):** Setting `prefill_city`, `prefill_location`, `prefill_area`, and `prefill_bhk` fails to update widgets once `pred_city`, `pred_loc_select`, `pred_area`, `pred_bhk` already exist in `st.session_state`.
5. **Unbounded Numerical Inputs (`src/predict.py`):** `validate_property_input()` accepts unrealistic values (`Area = 1e8`, `No. of Bedrooms = 500`) and silently accepts unsupported `City` names without warning.
6. **Missing Uncertainty & Explanations:** `predict()` returns only a point estimate with no prediction interval, reliability tier, factor attribution, or valuation disclaimer.
7. **Ephemeral Session History:** Prediction history lives only in `st.session_state` (lost on refresh) rather than user-isolated SQLite persistence.

### C. Machine Learning Performance Diagnosis (`R² = 0.1770`, `MAE = ₹59.20 L`, `RMSE = ₹209.84 L`, `MedAE = ₹21.98 L`)
8. **High-Cardinality Locality Truncation:** `OneHotEncoder(min_frequency=10)` collapses ~`1,350` of `1,790` `(City, Location)` pairs into one generic `"infrequent"` bucket, discarding micro-market pricing signal (e.g., South Mumbai vs. outer suburbs).
9. **Missing Non-Linear Feature Ratios:** Missing `LogArea`, `BedroomDensity`, `City` median/target encoding, and explicit `FurnishingProxyRatio`.
10. **Untouched Test Set Scraping Outliers:** ~`23` extreme test rows (e.g., `700 sqft, 1 BHK` listed at `₹23 Cr`) heavily penalize squared-error metrics (`RMSE` / raw `R²`), even though `MedAE` is `₹21.98 L` and `Log10-R²` is `0.3613`. We will keep the test set untouched AND also report clean-PPS slice + city-wise metrics transparently.
11. **Untested Fast Boosters:** `HistGradientBoostingRegressor` and `XGBRegressor` (plus `TargetEncoder` with internal `KFold` cross-fitting) have not been benchmarked yet.

### D. Dataset Schema Limitations (Honest Scope)
12. `data/house_data.csv` contains `City`, `Location`, `Area`, `No. of Bedrooms`, `Resale`, `Price`, and `35` binary amenity columns (`AC`, `CarParking`, `LiftAvailable`, etc.). It does **not** include `Bathrooms`, `Balconies`, `Property Type`, `Property Age`, `Floor`, or `Latitude/Longitude`.
    - **Honest Strategy:** Derive `FurnishingProxy` from the 10 appliance/furniture columns (`AC`, `BED`, `Sofa`, `TV`, `Wardrobe`, `Refrigerator`, `Microwave`, `DiningTable`, `WashingMachine`, `Wifi`), support optional schema extension when custom CSVs provide extra columns, and render a **City × Locality Interactive Heatmap / Ranked Explorer** rather than inventing fake lat/lon map coordinates.

---

## 3. Missing Platform Modules (Stages 3–12)
- `src/validation.py` — strict shared validation for single & bulk inputs
- `src/explainability.py` — real SHAP (`TreeExplainer`) + permutation/feature attribution
- `src/investment.py` — Rental Yield, Net Cash Flow, Cash-on-Cash Return, Break-Even
- `src/emi.py` — Reducing-balance EMI, amortization schedule, affordability gauge
- `src/market_analysis.py` — Real historical dataset aggregations, filters & city/locality stats
- `src/storage.py` — Session-isolated SQLite prediction history
- `src/report_generator.py` — Downloadable PDF Valuation Report (`fpdf2`)
- `src/assistant.py` — Data-grounded AI Real Estate Assistant (local deterministic engine + optional LLM via env/secrets)
- `pages/1_Property_Valuation.py` through `pages/11_Admin_Monitoring.py` (using `st.navigation`)
- Expanded `tests/` suite covering every module & Streamlit page import.
