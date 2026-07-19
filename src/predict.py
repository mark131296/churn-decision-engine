# src/predict.py
import pickle
import numpy as np
import pandas as pd
from functools import lru_cache
from src import config


@lru_cache(maxsize=1)
def _load():
    with open(config.MODEL_DIR / "churn_lgbm.pkl", "rb") as f:
        return pickle.load(f)


def predict(features: dict) -> dict:
    bundle = _load()
    model, feats, cats = bundle["model"], bundle["features"], bundle["categorical"]
    row = {f: features.get(f, 0) for f in feats}
    # Note: categorical columns are kept in their native dtype (no .astype("category")
    # cast) to match how src/train.py builds its prediction matrix (see train._cast,
    # which also skips the cast). LightGBM 4.6 raises "categorical_feature do not
    # match" when predict-time data is cast to pandas "category" dtype but doesn't
    # carry the identical category set the model was fit with; native dtypes avoid
    # that mismatch on both the train and predict paths.
    X = pd.DataFrame([row])
    score = float(model.predict_proba(X)[:, 1][0])
    # top_reasons: per-row LightGBM feature contributions (pred_contrib), not
    # global feature_importances_, so each account gets its own explanation.
    contrib = model.predict(X, pred_contrib=True)[0]        # len = n_features + 1
    feat_contrib = contrib[:len(feats)]                     # drop base value
    order = np.argsort(-feat_contrib)[:3]                   # top 3 that raised risk most
    reasons = [feats[i] for i in order]
    return {"risk_score": round(score, 4), "top_reasons": reasons}


from src import explain, economics, calibration, features as _feat


@lru_cache(maxsize=1)
def _calibrated():
    import pandas as pd
    from src import config, train
    from src.generate_data import generate_panel
    wide = _feat.build_training_wide(generate_panel())
    tr, _ = train.split_by_account(wide, seed=config.RANDOM_SEED)
    return train.train_model(tr), calibration.fit_calibrated(tr)


def decide(features: dict) -> dict:
    from src import config
    import pandas as pd
    model, cal = _calibrated()
    row = {f: features.get(f, 0) for f in config.MVP_FEATURES}
    X = pd.DataFrame([row])
    risk = float(model.predict_proba(X)[:, 1][0])
    p_cal = float(cal.predict_proba(X)[:, 1][0])
    drivers = explain.top_drivers(model, features)
    action = explain.recommend_action(features)
    mrr = float(features.get("mrr_usd", 199.0))
    ev = float(economics.expected_mrr_saved([p_cal], [mrr])[0])
    return {
        "risk_score": round(risk, 4),
        "p_hat_calibrated": round(p_cal, 4),
        "top_reasons": [d["feature"] for d in drivers],
        "drivers": drivers,
        "cause_action": action,
        "expected_mrr_saved": round(ev, 2),
    }


def score_accounts(accounts):
    import pandas as pd
    from src import config, portfolio
    model, cal = _calibrated()
    rows = []
    for i, a in enumerate(accounts):
        X = pd.DataFrame([{f: a.get(f, 0) for f in config.MVP_FEATURES}])
        p_cal = float(cal.predict_proba(X)[:, 1][0])
        rows.append({
            "account_id": a.get("account_id", i),
            "p_cal": p_cal,
            "mrr": float(a.get("mrr_usd", 199.0)),
            "echo_causa_codigo": int(a.get("echo_causa_codigo", 0) or 0),
        })
    return portfolio.score_portfolio(pd.DataFrame(rows))


if __name__ == "__main__":
    demo = {"days_since_last_activity": 45, "credits_pct_of_baseline_7d": 0.05,
            "attainment_current": 0.2, "plan_price_usd": 199.0,
            "echo_causa_codigo": 5, "lifecycle_phase": 2, "cancel_at_period_end": True}
    print(predict(demo))
