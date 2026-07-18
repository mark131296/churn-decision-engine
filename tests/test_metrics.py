import numpy as np
from src import metrics

def test_precision_at_k_perfect_ranking():
    y = np.array([0, 0, 1, 1, 1])
    score = np.array([0.1, 0.2, 0.9, 0.8, 0.7])  # los 3 positivos arriba
    assert metrics.precision_at_k(y, score, k=3) == 1.0

def test_precision_at_k_half():
    y = np.array([1, 0, 1, 0])
    score = np.array([0.9, 0.8, 0.2, 0.1])  # top-2 = [pos, neg]
    assert metrics.precision_at_k(y, score, k=2) == 0.5

def test_pr_auc_range():
    y = np.array([0, 1, 0, 1, 1])
    score = np.array([0.2, 0.7, 0.3, 0.8, 0.6])
    val = metrics.pr_auc(y, score)
    assert 0.0 <= val <= 1.0
