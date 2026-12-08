from pathlib import Path
import joblib
import numpy as np
import pandas as pd


def load_model_bundle(model_path: str | Path) -> dict:
    """Load the saved model, encoder, and settings from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def recommend_production(
    bundle: dict,
    category: str,
    sub_category: str,
    color: str,
    month_of_year: int,
    production_cost: float,
    num_sizes: int,
    on_hand_stock: int = 0,
) -> dict:
    """Predict next-month demand and recommend production quantity."""
    if not 1 <= month_of_year <= 12:
        raise ValueError("month_of_year must be between 1 and 12")
    if production_cost < 0 or num_sizes < 1 or on_hand_stock < 0:
        raise ValueError("Inputs cannot be negative (and num_sizes >= 1)")

    row = pd.DataFrame([{
        "Category": category,
        "Sub Category": sub_category,
        "Color": color if color else "Missing",
        "month_of_year": month_of_year,
        "Production Cost": production_cost,
        "num_sizes": num_sizes,
    }])

    features = bundle["features"]
    cat_cols = bundle["cat_cols"]
    X = row[features].copy()
    X[cat_cols] = bundle["encoder"].transform(X[cat_cols])

    raw_pred = float(bundle["model"].predict(X)[0])
    forecast_units = int(np.ceil(max(raw_pred, 0.0)))
    safety_stock = int(np.ceil(forecast_units * bundle["safety_pct"]))
    target_stock = forecast_units + safety_stock
    recommended_production = max(target_stock - on_hand_stock, 0)
    est_cost = round(recommended_production * production_cost, 2)

    return {
        "forecast_units": forecast_units,
        "safety_stock": safety_stock,
        "target_stock": target_stock,
        "on_hand_stock": on_hand_stock,
        "recommended_production": recommended_production,
        "est_production_cost": est_cost,
    }