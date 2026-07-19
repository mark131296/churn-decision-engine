import numpy as np
import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from src import config


def fit_calibrated(train_df):
    X = train_df[config.MVP_FEATURES]
    y = train_df[config.TARGET].astype(int)
    neg, pos = int((~y.astype(bool)).sum()), max(1, int(y.sum()))
    base = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              scale_pos_weight=neg / pos, random_state=config.RANDOM_SEED, verbose=-1)
    cal = CalibratedClassifierCV(base, method="isotonic", cv=3)
    cal.fit(X, y)
    return cal


def reliability_curve(y_true, p_hat, bins=10):
    y_true = np.asarray(y_true, float); p_hat = np.asarray(p_hat, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p_hat, edges) - 1, 0, bins - 1)
    mids, obs, cnt = [], [], []
    for b in range(bins):
        m = idx == b
        mids.append((edges[b] + edges[b + 1]) / 2)
        obs.append(float(y_true[m].mean()) if m.any() else 0.0)
        cnt.append(int(m.sum()))
    return {"bin_mid": mids, "observed": obs, "count": cnt}


def brier(y_true, p_hat):
    return float(brier_score_loss(np.asarray(y_true, int), np.asarray(p_hat, float)))
