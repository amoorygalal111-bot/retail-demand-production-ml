import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.predictor import load_model_bundle, recommend_production

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("retail_api")

app = FastAPI(
    title="Retail Demand & Production API",
    description="Predicts next-month unit demand and recommends production quantities.",
    version="1.0.0",
)

BUNDLE = load_model_bundle("models/sales_forecast_model.joblib")


class ProductRequest(BaseModel):
    category: str = Field(..., example="Masculine")
    sub_category: str = Field(..., example="Sweaters")
    color: str = Field("BLACK", example="BLACK")
    month_of_year: int = Field(..., ge=1, le=12, example=12)
    production_cost: float = Field(..., ge=0, example=22.5)
    num_sizes: int = Field(..., ge=1, example=4)
    on_hand_stock: int = Field(0, ge=0, example=30)


@app.get("/health")
def health_check():
    return {"status": "ok", "eval_wape_6m": BUNDLE.get("eval_wape_6m")}


@app.post("/recommend")
def recommend(req: ProductRequest):
    try:
        result = recommend_production(
            bundle=BUNDLE,
            category=req.category,
            sub_category=req.sub_category,
            color=req.color,
            month_of_year=req.month_of_year,
            production_cost=req.production_cost,
            num_sizes=req.num_sizes,
            on_hand_stock=req.on_hand_stock,
        )
        logger.info(
            "Prediction | %s/%s | month=%s | prod=%s",
            req.category, req.sub_category, req.month_of_year, result["recommended_production"],
        )
        return result
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))