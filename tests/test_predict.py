# tests/test_predict.py
import pytest
from src import config, predict as predict_mod

def _sample_features():
    return {f: 0 for f in config.MVP_FEATURES} | {
        "days_since_last_activity": 45,
        "credits_pct_of_baseline_7d": 0.05,
        "attainment_current": 0.2,
        "plan_price_usd": 199.0,
        "echo_causa_codigo": 5,
        "lifecycle_phase": 2,
        "cancel_at_period_end": True,
    }

def test_predict_returns_score_and_reasons():
    out = predict_mod.predict(_sample_features())
    assert set(out.keys()) == {"risk_score", "top_reasons"}
    assert 0.0 <= out["risk_score"] <= 1.0
    assert isinstance(out["top_reasons"], list) and len(out["top_reasons"]) <= 3


def test_top_reasons_differ_for_different_accounts():
    disengaged = {f: 0 for f in config.MVP_FEATURES} | {
        "days_since_last_activity": 60, "consecutive_zero_days": 42,
        "credits_pct_of_baseline_7d": 0.0, "attainment_current": 0.1,
        "attainment_vs_best": 0.1, "weeks_no_cumple_consecutive": 6,
        "sentinel_alert_level_numeric": 3, "ticket_sentiment_avg": -0.9,
    }
    healthy = {f: 0 for f in config.MVP_FEATURES} | {
        "days_since_last_activity": 0, "credits_pct_of_baseline_7d": 1.2,
        "attainment_current": 1.1, "attainment_vs_best": 1.0,
        "ticket_sentiment_avg": 0.8, "connection_rate_delta_wow": 0.1,
    }
    r_dis = predict_mod.predict(disengaged)["top_reasons"]
    r_hty = predict_mod.predict(healthy)["top_reasons"]
    assert r_dis != r_hty  # per-account explanations, not a constant


def test_decide_returns_decision_object():
    from src import predict as p, config
    feats = {f: 0 for f in config.MVP_FEATURES} | {"days_since_last_activity":60,"attainment_vs_best":0.1,"ticket_sentiment_avg":-0.9,"echo_causa_codigo":1,"mrr_usd":999.0}
    out = p.decide(feats)
    for k in ["risk_score","p_hat_calibrated","top_reasons","drivers","cause_action","expected_mrr_saved"]:
        assert k in out
    assert 0.0 <= out["p_hat_calibrated"] <= 1.0
    assert out["expected_mrr_saved"] >= 0.0
