# Enterprise Retail Demand & Inventory Intelligence

An end-to-end Applied Machine Learning system that forecasts next-month unit sales across retail fashion products and translates forecasts into safety-stock-adjusted production recommendations via a containerized FastAPI service.

## Business Problem & Key Findings

- **Objective:** Predict monthly unit demand per product and recommend production quantities (`Forecast + Safety Stock - On-Hand Inventory`).
- **Key Data Discovery:** Products follow a 6-month lifecycle in batches of 2,990 unseen items, meaning test products are completely new to the model.
- **Multiplicative Seasonality:** December sales spike ~3.3× over November and drop ~0.25× in January. Linear models (Ridge) failed (`56.5%` WAPE) because a single additive weight cannot capture multiplicative swings.
- **Cold-Start Breakthrough:** Feature importance revealed that within the same `(Sub Category, Month)`, prior-month sales carry near-zero predictive signal compared to `Sub Category`, `Category`, and `month_of_year`. Training `HistGradientBoostingRegressor` without lag-dependency reduced Oct–Feb error to **11.0% WAPE** and enabled full 12-month coverage—including brand-new launch months (**11.8% WAPE** across all 6 test months).

## Model Progression (Temporal Holdout Evaluation)

| Iteration | Test WAPE | Key Takeaway |
| :--- | :---: | :--- |
| Previous-Month Naive Baseline | 87.1% | Fails completely during seasonal spikes |
| Ridge Regression (+ Product ID) | 56.5% | Additive weights cannot model ×3.3 seasonality |
| Seasonal Baseline (Prior-Year Ratio) | 25.6% | Strong benchmark capturing overall seasonality |
| Sub-Category + Month Multiplier | 14.4% | Separates winter vs. summer category cycles |
| **HistGradientBoosting (12-Month)** | **11.8%** | **11.0% on Oct–Feb; covers 100% of new launches** |

## Project Structure

```text
retail_ml_project/
├── data/
│   ├── monthly_sales_by_product_id_complete_months.csv
│   └── products.csv
├── models/
│   └── sales_forecast_model.joblib
├── src/
│   ├── train.py          # Temporal evaluation + full-data retraining
│   └── predictor.py      # Inference + safety-stock production logic
├── tests/
│   └── test_predictor.py # Automated unit tests (pytest)
├── app.py                # FastAPI service + request logging
├── Dockerfile            # Containerized deployment
├── requirements.txt
└── README.md
```

## Quickstart

### 1. Install Dependencies & Run Tests
```bash
pip install -r requirements.txt
python -m pytest -v
```

### 2. Retrain Model (Optional)
```bash
python -m src.train
```

### 3. Run the FastAPI Service
```bash
uvicorn app:app --reload
```
Open **`http://127.0.0.1:8000/docs`** to test the `/recommend` endpoint interactively.

### 4. Run with Docker
```bash
docker build -t retail-ml-api .
docker run -p 8000:8000 retail-ml-api
```

## Limitations & Responsible Scope

- **Synthetic Data:** All sales and cost figures come from a synthetic retail dataset; cost figures illustrate decision trade-offs and do not represent real financial savings.
- **Simulated Inventory:** The source dataset contains no on-hand, reserved, or lead-time inventory tables; `on_hand_stock` is passed as an explicit runtime parameter (or simulated during batch evaluation).
- **March 2025 Exclusion:** Partial month data (ended March 18, 2025) was excluded from training to prevent downward bias.
