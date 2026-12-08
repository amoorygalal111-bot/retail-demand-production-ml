from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder

DATA_DIR = Path("data")
MODEL_PATH = Path("models/sales_forecast_model.joblib")

CAT_COLS = ["Category", "Sub Category", "Color"]
FEATURES = CAT_COLS + ["month_of_year", "Production Cost", "num_sizes"]


def load_training_table(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    monthly = pd.read_csv(data_dir / "monthly_sales_by_product_id_complete_months.csv")
    products = pd.read_csv(data_dir / "products.csv")

    monthly["Month"] = pd.to_datetime(monthly["Month"].astype(str).str[:7] + "-01")
    monthly["Quantity"] = pd.to_numeric(monthly["Quantity"])

    prod_feat = products[
        ["Product ID", "Category", "Sub Category", "Color", "Sizes", "Production Cost"]
    ].copy()
    prod_feat["Color"] = prod_feat["Color"].fillna("Missing")
    prod_feat["num_sizes"] = (
        prod_feat["Sizes"].fillna("").apply(lambda s: len(s.split("|")) if s else 0)
    )

    df = monthly.merge(prod_feat, on="Product ID", how="left")
    df["month_of_year"] = df["Month"].dt.month
    return df


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.abs(actual - forecast).sum() / actual.sum() * 100)


def train_and_save() -> None:
    df = load_training_table()

    # 1. Temporal holdout evaluation (last 6-month batch: 2024-09 to 2025-02)
    train_df = df[df["Month"] < pd.Timestamp("2024-09-01")].copy()
    test_df = df[df["Month"] >= pd.Timestamp("2024-09-01")].copy()

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_tr, X_te = train_df[FEATURES].copy(), test_df[FEATURES].copy()
    X_tr[CAT_COLS] = enc.fit_transform(X_tr[CAT_COLS])
    X_te[CAT_COLS] = enc.transform(X_te[CAT_COLS])

    eval_model = HistGradientBoostingRegressor(categorical_features=[0, 1, 2], random_state=42)
    eval_model.fit(X_tr, train_df["Quantity"])
    preds = np.maximum(eval_model.predict(X_te), 0)
    eval_wape = round(wape(test_df["Quantity"].to_numpy(), preds), 1)
    print(f"Temporal 6-month test WAPE: {eval_wape}%")

    # 2. Refit on all complete months for production deployment
    X_all = df[FEATURES].copy()
    prod_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_all[CAT_COLS] = prod_enc.fit_transform(X_all[CAT_COLS])

    prod_model = HistGradientBoostingRegressor(categorical_features=[0, 1, 2], random_state=42)
    prod_model.fit(X_all, df["Quantity"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": prod_model,
        "encoder": prod_enc,
        "cat_cols": CAT_COLS,
        "features": FEATURES,
        "safety_pct": 0.20,
        "eval_wape_6m": eval_wape,
    }, MODEL_PATH)
    print(f"Saved model bundle to: {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save()