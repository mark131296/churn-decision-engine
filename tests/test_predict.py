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
