import numpy as np
from src import capacity


def test_capacity_curve_monotonic():
    p = np.array([0.9, 0.6, 0.3, 0.1, 0.05])
    mrr = np.array([100., 999., 50., 200., 80.])
    c = capacity.capacity_curve(p, mrr, max_k=5)
    assert c["cumulative_mrr"] == sorted(c["cumulative_mrr"])   # acumulado no decrece
    assert len(c["k"]) == len(c["cumulative_mrr"]) == len(c["marginal"])


def test_recommend_capacity_shape():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 300)
    mrr = rng.uniform(50, 2000, 300)
    r = capacity.recommend_capacity(p, mrr)
    assert 1 <= r["recommended_k"] <= 300
    assert 0.0 <= r["threshold_p"] <= 1.0
    assert r["total_mrr_saved"] > 0
