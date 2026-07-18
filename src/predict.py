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


if __name__ == "__main__":
    demo = {"days_since_last_activity": 45, "credits_pct_of_baseline_7d": 0.05,
            "attainment_current": 0.2, "plan_price_usd": 199.0,
            "echo_causa_codigo": 5, "lifecycle_phase": 2, "cancel_at_period_end": True}
    print(predict(demo))
