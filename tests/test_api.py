from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

def test_predict_endpoint():
    r = client.post("/predict", json={
        "days_since_last_activity": 60, "attainment_current": 0.1,
        "attainment_vs_best": 0.1, "ticket_sentiment_avg": -0.9,
        "sentinel_alert_level_numeric": 3, "cancel_at_period_end": True,
        "echo_causa_codigo": 5, "lifecycle_phase": 2,
    })
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert isinstance(body["top_reasons"], list) and len(body["top_reasons"]) <= 3

def test_predict_high_risk_greater_than_low():
    high = client.post("/predict", json={
        "days_since_last_activity": 60, "attainment_current": 0.1,
        "attainment_vs_best": 0.1, "ticket_sentiment_avg": -0.9,
        "sentinel_alert_level_numeric": 3}).json()["risk_score"]
    low = client.post("/predict", json={
        "attainment_current": 1.1, "attainment_vs_best": 1.0,
        "ticket_sentiment_avg": 0.8}).json()["risk_score"]
    assert high > low


def test_decide_endpoint():
    r = client.post("/decide", json={"days_since_last_activity":60,"attainment_vs_best":0.1,"ticket_sentiment_avg":-0.9,"echo_causa_codigo":1,"mrr_usd":999.0})
    assert r.status_code == 200
    b = r.json()
    assert set(["risk_score","p_hat_calibrated","cause_action","expected_mrr_saved"]).issubset(b.keys())


def test_portfolio_endpoint():
    accts = [
        {"account_id":1,"days_since_last_activity":60,"attainment_vs_best":0.1,"ticket_sentiment_avg":-0.9,"mrr_usd":999.0,"echo_causa_codigo":1},
        {"account_id":2,"attainment_current":1.1,"attainment_vs_best":1.0,"ticket_sentiment_avg":0.8,"mrr_usd":49.0,"echo_causa_codigo":4},
    ]
    r = client.post("/portfolio", json={"accounts": accts})
    assert r.status_code == 200
    b = r.json()
    assert b["n"] == 2
    assert "mrr_at_risk" in b and "churn_forecast" in b and "accounts_by_tier" in b
