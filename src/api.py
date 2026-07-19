from typing import List
from fastapi import FastAPI
from pydantic import BaseModel
from src.predict import predict, decide, score_accounts

app = FastAPI(title="Churn Prediction API", version="1.0",
              description="Scores an account's 30-day churn risk for the agents team.")


class AccountFeatures(BaseModel):
    model_config = {"extra": "ignore"}
    days_since_last_activity: float = 0
    credits_pct_of_baseline_7d: float = 0
    weeks_below_20pct_baseline: float = 0
    credits_trend_slope: float = 0
    consecutive_zero_days: float = 0
    attainment_current: float = 0
    weeks_no_cumple_consecutive: float = 0
    attainment_vs_best: float = 0
    sentinel_alert_level_numeric: float = 0
    guardian_messages_unanswered: float = 0
    ticket_sentiment_avg: float = 0
    tickets_unresolved_14d: float = 0
    connection_rate_delta_wow: float = 0
    plan_price_usd: float = 0
    payment_failures_90d: float = 0
    echo_causa_codigo: int = 0
    lifecycle_phase: int = 0
    mrr_usd: float = 199.0


class PredictResponse(BaseModel):
    risk_score: float
    top_reasons: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(features: AccountFeatures):
    return predict(features.model_dump())


@app.post("/decide")
def decide_endpoint(features: AccountFeatures):
    return decide(features.model_dump())


class PortfolioRequest(BaseModel):
    accounts: List[dict]


@app.post("/portfolio")
def portfolio_endpoint(req: PortfolioRequest):
    return score_accounts(req.accounts)
