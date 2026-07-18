import numpy as np
from sklearn.metrics import average_precision_score


def precision_at_k(y_true, y_score, k=50):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    k = min(k, len(y_score))
    top = np.argsort(-y_score)[:k]
    return float(y_true[top].sum() / k)


def pr_auc(y_true, y_score):
    return float(average_precision_score(y_true, y_score))


def evaluate(y_true, y_score, k=50):
    return {
        "precision_at_k": precision_at_k(y_true, y_score, k),
        "pr_auc": pr_auc(y_true, y_score),
        "base_rate": float(np.mean(y_true)),
    }
