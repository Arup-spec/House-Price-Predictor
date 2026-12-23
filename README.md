# EstateIQ — AI-Powered Real Estate Valuation & Investment Intelligence Platform

**EstateIQ** is a production-structured, multi-page Machine Learning real estate analytics platform covering six major Indian metropolitan markets (**Bangalore, Chennai, Delhi, Hyderabad, Kolkata, and Mumbai**). It transforms raw residential listing data into explainable property valuations, side-by-side comparisons, market heatmaps, rental ROI analytics, EMI schedules, downloadable PDF reports, and bulk CSV scoring.

---

## Core Capabilities

| Module | Capability | Implementation |
|---|---|---|
| **Smart Property Valuation** | Point estimate, Price/Sq.Ft., Reliability Tier, 80% empirical OOF interval, local SHAP drivers, PDF export | `pages/1_Property_Valuation.py`, `src/predict.py` |
| **Market Insights & Heatmap** | Interactive Plotly market charts, expensive/affordable localities, Locality × BHK median price heatmap | `pages/2_Market_Insights.py`, `src/market_analysis.py` |
| **Property Comparison Tool** | Side-by-side 2 or 3 property evaluation with lowest price, lowest price/sq. ft., and area highlights | `pages/3_Compare_Properties.py` |
| **Investment & ROI Analyzer** | Gross/Net rental yield, Cash-on-Cash return, break-even horizon, multi-year cash-flow schedule | `pages/4_Investment_Analyzer.py`, `src/investment.py` |
| **Home Loan EMI Calculator** | Reducing-balance EMI, optional monthly prepayment savings, affordability ratio, CSV schedule | `pages/5_EMI_Calculator.py`, `src/emi.py` |
| **Explainable AI & What-If** | Global & local SHAP (`TreeExplainer`) charts plus live baseline vs. modified scenario comparison | `pages/6_Explainable_AI.py`, `src/explainability.py` |
| **AI Real Estate Assistant** | Data-grounded Q&A backed by historical dataset queries, active valuation & financial formulas | `pages/7_AI_Assistant.py`, `src/assistant.py` |
| **Prediction History & PDF** | Session-isolated SQLite persistence (`data/processed/estateiq.db`) + `fpdf2` PDF export | `pages/8_Prediction_History.py`, `src/storage.py`, `src/report_generator.py` |
| **Bulk CSV Prediction** | Row-level schema validation (`validate_bulk_dataframe`), transparent error reporting, batch scoring | `pages/9_Bulk_Prediction.py`, `src/validation.py` |
| **Model Performance Centre** | 5-model CV/test comparison, Nested CV, city-wise metrics, residual & feature diagnostics | `pages/10_Model_Performance.py`, `src/evaluate.py` |
| **Admin & Monitoring** | Dataset quality audit, model metadata, anonymized usage counts, feature drift Z-score checks | `pages/11_Admin_Monitoring.py` |

---

## Project Architecture

```text
House-Price-Predictor/
├── app.py                              # Streamlit st.navigation entrypoint
├── requirements.txt                    # Pinned Python 3.13 tested dependencies
├── .streamlit/
│   └── config.toml                     # Light & Dark themes + static asset serving
├── data/
│   ├── raw/                            # 6 per-city Indian housing CSVs
│   ├── processed/                      # Runtime SQLite history DB (gitignored)
│   └── house_data.csv                  # Combined 32,963-row dataset
├── models/
│   ├── best_model.joblib               # Winning end-to-end Pipeline
│   └── preprocessing_pipeline.joblib   # Standalone fitted preprocessor
├── artifacts/
│   ├── best_model.joblib               # Synced winning Pipeline
│   └── metadata.json                   # Config, metrics, OOF intervals, city stats
├── pages/
│   ├── 0_Overview.py                   # Editorial landing showcase & quick estimate
│   ├── 1_Property_Valuation.py
│   ├── 2_Market_Insights.py
│   ├── 3_Compare_Properties.py
│   ├── 4_Investment_Analyzer.py
│   ├── 5_EMI_Calculator.py
│   ├── 6_Explainable_AI.py
│   ├── 7_AI_Assistant.py
│   ├── 8_Prediction_History.py
│   ├── 9_Bulk_Prediction.py
│   ├── 10_Model_Performance.py
│   └── 11_Admin_Monitoring.py
├── src/
│   ├── config.py                       # OS-safe paths, bounds & constants
│   ├── data_utils.py                   # Dataset loader & inspection report
│   ├── eda.py                          # Reproducible EDA visualizations
│   ├── preprocessing.py                # Feature engineering + TargetEncoder/OHE pipeline
│   ├── validation.py                   # Single & bulk CSV validation
│   ├── train.py                        # 5-model tuning, Nested CV & OOF interval calibration
│   ├── evaluate.py                     # Overall & city-wise metrics + plots
│   ├── predict.py                      # Cached inference, What-If & bulk prediction
│   ├── explainability.py               # SHAP local & global explanations
│   ├── investment.py                   # Rental yield & cash-flow calculations
│   ├── emi.py                          # Reducing-balance EMI & amortization
│   ├── market_analysis.py              # Historical market queries & drift checks
│   ├── storage.py                      # Session-isolated SQLite history
│   ├── report_generator.py             # Downloadable PDF valuation reports
│   ├── assistant.py                    # Data-grounded real estate assistant
│   └── ui_helpers.py                   # Shared Streamlit cache & Plotly styling
├── reports/
│   ├── TECHNICAL_AUDIT.md              # Stage 1 architectural & ML audit
│   ├── model_comparison.csv            # 5-model CV & untouched test metrics
│   ├── city_wise_metrics.csv           # Per-city untouched test metrics
│   └── visualizations/                 # Saved EDA & model diagnostic PNGs
├── static/                             # Architectural showcase images
├── tests/
│   ├── test_prediction.py
│   ├── test_preprocessing.py
│   ├── test_validation.py
│   ├── test_emi.py
│   ├── test_investment.py
│   └── test_app_pages.py
└── notebooks/
    └── exploratory_analysis.ipynb
```

---

## Machine Learning Methodology & Verified Results

### Dataset & Honest Schema Scope
- **Volume:** `32,963` raw rows × `41` columns (`3,828` exact duplicates removed → `29,135` unique listings; `23,194` training rows after training-only extreme PPS typo filtering, `5,827` untouched test rows).
- **Disguised Missingness:** `71.8%` of unique listings encode undisclosed amenities as sentinel `9`. `HousingFeatureEngineer` decodes `9 -> NaN` and adds an `AmenitiesDisclosed` MNAR flag.
- **Schema Boundaries:** The source CSVs do **not** include Bathrooms, Balconies, Property Age, Floor Number, or Latitude/Longitude. EstateIQ derives a `FurnishingProxy` from 10 disclosed appliance indicators and renders a Locality × BHK heatmap instead of synthetic map coordinates.

### 5-Model Benchmark (5-Fold CV & Untouched 20% Test Split)

| Model | 5-Fold CV RMSE (L) | 5-Fold CV MAE (L) | 5-Fold CV R² | Test MAE (L) | Test MedAE (L) | Test RMSE (L) | Test R² | Test Log10-R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** *(Selected)* | **176.98** | **55.59** | **0.2514** | **58.19** | 21.81 | **204.20** | **0.2207** | **0.3656** |
| Gradient Boosting | 178.18 | 56.09 | 0.2425 | 58.65 | 22.05 | 208.74 | 0.1856 | 0.3596 |
| HistGradientBoosting | 179.29 | 55.76 | 0.2329 | 59.10 | 21.63 | 206.49 | 0.2031 | 0.3641 |
| Linear Regression (OHE) | 180.30 | 70.91 | 0.2222 | 74.46 | 33.42 | 212.76 | 0.1539 | -2.2947 |
| Random Forest | 180.81 | 55.97 | 0.2198 | 58.86 | **21.20** | 209.28 | 0.1814 | 0.3540 |

- **Nested Cross-Validation (3 outer × 3 inner folds):** XGBoost achieved `178.30 L` RMSE (`R² = 0.2461`) vs. HistGradientBoosting `181.11 L` (`R² = 0.2228`).
- **Clean-PPS Test Slice (excluding ~0.4% scraped extreme typos):** XGBoost reaches `R² = 0.2925`, `MAE = INR 55.47 L`.
- **City-Wise Test Performance (XGBoost):**
  - **Hyderabad:** `R² = 0.8336`, `Log10-R² = 0.8420`, `MedAE = INR 9.17 L` (95.8% disclosed amenities)
  - **Bangalore:** `R² = 0.4742`, `MedAE = INR 20.33 L`
  - **Chennai:** `R² = 0.4350`, `MedAE = INR 13.98 L`
  - **Delhi:** `Log10-R² = 0.5091`, `MedAE = INR 19.67 L`
  - **Mumbai:** `Log10-R² = 0.2668`, `MedAE = INR 37.99 L`
  - **Kolkata:** `R² = -0.0410`, `MedAE = INR 21.64 L` (99.1% undisclosed amenities)

---

## Local Execution (Windows 11 / macOS / Linux)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. (Optional) Re-run EDA and model training
python -m src.eda
python -m src.train

# 4. Run full automated test suite
pytest -v

# 5. Launch EstateIQ locally
streamlit run app.py
```

---

## Streamlit Community Cloud Deployment

1. Push the repository (`app.py`, `pages/`, `src/`, `models/`, `artifacts/`, `data/house_data.csv`, `static/`, `.streamlit/config.toml`, `requirements.txt`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select repository `Arup-spec/House-Price-Predictor`, branch `main`, and main file path `app.py`.
4. Under **Advanced settings**, select **Python 3.13** (matching `requirements.txt`).
5. Optional secrets (under **App settings → Secrets**):
   ```toml
   ESTATEIQ_ADMIN_PASSWORD = "your-strong-passphrase"
   ```
6. Click **Deploy**. All paths resolve dynamically via `pathlib.Path` with zero hardcoded local OS paths.
