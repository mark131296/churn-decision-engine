import numpy as np
import pandas as pd
from src import economics, explain

RISK_TIERS = [("critica", 0.40, 1.01), ("alta", 0.20, 0.40), ("media", 0.08, 0.20), ("sana", -0.01, 0.08)]


def tier_of(p):
    for name, lo, hi in RISK_TIERS:
        if lo <= p < hi:
            return name
    return "sana"


def churn_forecast(p_cal):
    p = np.asarray(p_cal, float)
    exp = float(p.sum())
    sd = float(np.sqrt((p * (1 - p)).sum()))
    return {
        "expected_rate": float(p.mean()),
        "expected_count": exp,
        "ci_low": max(0.0, exp - 1.96 * sd),
        "ci_high": exp + 1.96 * sd,
    }


def score_portfolio(scored_df):
    df = scored_df.copy()
    p = df["p_cal"].to_numpy(float)
    mrr = df["mrr"].to_numpy(float)
    df["tier"] = [tier_of(x) for x in p]
    df["expected_mrr_saved"] = economics.expected_mrr_saved(p, mrr)

    by_tier = {name: int((df["tier"] == name).sum()) for name, _, _ in RISK_TIERS}

    # mezcla de causas entre cuentas en riesgo (alta+crítica)
    at_risk = df[df["tier"].isin(["critica", "alta"])]
    cause_mix = {}
    if len(at_risk):
        vc = at_risk["echo_causa_codigo"].value_counts()
        cause_mix = {int(k): int(v) for k, v in vc.items()}

    top = df.sort_values("expected_mrr_saved", ascending=False).head(10)
    top_actions = [{
        "account_id": int(r.account_id),
        "expected_mrr_saved": round(float(r.expected_mrr_saved), 2),
        "tier": r.tier,
        "action": explain.CAUSE_ACTION.get(int(r.echo_causa_codigo), "PREVENTION: diagnóstico proactivo."),
    } for r in top.itertuples()]

    out = {
        "n": int(len(df)),
        "mrr_at_risk": round(float((p * mrr).sum()), 2),
        "churn_forecast": churn_forecast(p),
        "accounts_by_tier": by_tier,
        "cause_mix": cause_mix,
        "top_actions": top_actions,
    }
    if "y_true" in df.columns:
        from src import metrics, calibration
        y = df["y_true"].to_numpy(int)
        out["model_health"] = {
            "precision_at_50": metrics.precision_at_k(y, p, 50),
            "pr_auc": metrics.pr_auc(y, p),
            "brier": calibration.brier(y, p),
        }
    return out
