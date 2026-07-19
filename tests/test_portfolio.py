import numpy as np, pandas as pd
from src import portfolio

def test_tier_thresholds():
    assert portfolio.tier_of(0.5) == "critica"
    assert portfolio.tier_of(0.3) == "alta"
    assert portfolio.tier_of(0.1) == "media"
    assert portfolio.tier_of(0.01) == "sana"

def test_forecast_has_ci_and_expected():
    p = np.array([0.1,0.2,0.9,0.05,0.5])
    f = portfolio.churn_forecast(p)
    assert abs(f["expected_count"] - p.sum()) < 1e-9
    assert f["ci_low"] <= f["expected_count"] <= f["ci_high"]

def test_score_portfolio_aggregates():
    df = pd.DataFrame({
        "account_id":[1,2,3,4], "p_cal":[0.6,0.3,0.05,0.5],
        "mrr":[100.0,999.0,50.0,200.0], "echo_causa_codigo":[1,2,1,5]})
    out = portfolio.score_portfolio(df)
    assert out["n"] == 4
    assert out["mrr_at_risk"] > 0
    assert set(out["accounts_by_tier"]) == {"critica","alta","media","sana"}
    assert isinstance(out["top_actions"], list) and len(out["top_actions"]) > 0
    assert "expected_rate" in out["churn_forecast"]
