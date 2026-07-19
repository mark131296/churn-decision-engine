import numpy as np
from src import economics


def _sorted_ev(p_cal, mrr, p_save):
    ev = economics.expected_mrr_saved(p_cal, mrr, p_save)
    order = np.argsort(-ev)
    return ev[order], np.asarray(p_cal, float)[order]


def capacity_curve(p_cal, mrr, p_save=0.35, max_k=200):
    ev, _ = _sorted_ev(p_cal, mrr, p_save)
    k = min(max_k, len(ev))
    cum = np.cumsum(ev[:k])
    marginal = ev[:k]
    return {"k": list(range(1, k + 1)),
            "cumulative_mrr": [round(float(x), 2) for x in cum],
            "marginal": [round(float(x), 2) for x in marginal]}


def recommend_capacity(p_cal, mrr, p_save=0.35, marginal_floor=20.0):
    ev, p_sorted = _sorted_ev(p_cal, mrr, p_save)
    below = np.where(ev < marginal_floor)[0]
    k = int(below[0]) if len(below) else len(ev)
    k = max(1, k)
    return {"recommended_k": k,
            "threshold_p": round(float(p_sorted[k - 1]), 4),
            "total_mrr_saved": round(float(ev[:k].sum()), 2)}
