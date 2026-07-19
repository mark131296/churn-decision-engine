import numpy as np, pandas as pd
from src import economics

def test_expected_value_ranks_by_money_not_risk():
    # cuenta A: riesgo alto, MRR bajo; cuenta B: riesgo medio, MRR alto
    p = np.array([0.9, 0.5]); mrr = np.array([49.0, 999.0])
    ev = economics.expected_mrr_saved(p, mrr, p_save=0.4)
    assert ev[1] > ev[0]   # la cuenta cara importa más pese a menor riesgo

def test_prioritize_returns_top_k_sorted():
    df = pd.DataFrame({"account_id":[1,2,3]})
    p = np.array([0.2,0.9,0.6]); mrr = np.array([1000.0,50.0,800.0])
    out = economics.prioritize(df, p, mrr, k=2)
    assert list(out["account_id"]) == [3,1]   # 3: .6*800=480 ; 1: .2*1000=200 ; 2: .9*50=45
    assert len(out) == 2

def test_total_mrr_saved_counts_only_true_churners():
    y = np.array([1,0,1]); p = np.array([0.9,0.8,0.7]); mrr = np.array([100.0,100.0,100.0])
    # top-2 por p = idx0(churner) e idx1(no churner) -> solo idx0 cuenta
    val = economics.total_mrr_saved_at_k(y, p, mrr, k=2, p_save=0.5)
    assert val == 50.0
