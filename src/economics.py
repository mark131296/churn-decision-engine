import numpy as np
import pandas as pd


def expected_mrr_saved(p_hat, mrr, p_save=0.35):
    return np.asarray(p_hat, float) * np.asarray(mrr, float) * float(p_save)


def prioritize(df, p_hat, mrr, k=50, p_save=0.35):
    ev = expected_mrr_saved(p_hat, mrr, p_save)
    out = df.copy()
    out["p_hat"] = np.asarray(p_hat, float)
    out["mrr"] = np.asarray(mrr, float)
    out["expected_mrr_saved"] = ev
    return out.sort_values("expected_mrr_saved", ascending=False).head(k).reset_index(drop=True)


def total_mrr_saved_at_k(y_true, p_hat, mrr, k=50, p_save=0.35):
    y_true = np.asarray(y_true); p_hat = np.asarray(p_hat, float); mrr = np.asarray(mrr, float)
    k = min(k, len(p_hat))
    top = np.argsort(-p_hat)[:k]
    return float((mrr[top] * y_true[top]).sum() * p_save)
