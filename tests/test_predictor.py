import pytest
from src.predictor import load_model_bundle, recommend_production

BUNDLE = load_model_bundle("models/sales_forecast_model.joblib")


def test_recommend_production_basic():
    res = recommend_production(
        BUNDLE,
        category="Masculine",
        sub_category="Sweaters",
        color="BLACK",
        month_of_year=12,
        production_cost=20.0,
        num_sizes=4,
        on_hand_stock=30,
    )
    assert res["forecast_units"] > 0
    assert res["target_stock"] == res["forecast_units"] + res["safety_stock"]
    assert res["recommended_production"] == max(res["target_stock"] - 30, 0)
    assert res["est_production_cost"] == round(res["recommended_production"] * 20.0, 2)


def test_zero_production_when_stock_is_enough():
    res = recommend_production(
        BUNDLE,
        category="Feminine",
        sub_category="T-shirts and Tops",
        color="WHITE",
        month_of_year=5,
        production_cost=10.0,
        num_sizes=3,
        on_hand_stock=10000,
    )
    assert res["recommended_production"] == 0
    assert res["est_production_cost"] == 0.0


def test_invalid_month_raises_error():
    with pytest.raises(ValueError):
        recommend_production(
            BUNDLE,
            category="Masculine",
            sub_category="Sweaters",
            color="BLACK",
            month_of_year=13,  # Invalid month!
            production_cost=20.0,
            num_sizes=4,
        )