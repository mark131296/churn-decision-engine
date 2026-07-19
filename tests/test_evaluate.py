# tests/test_evaluate.py
from src import evaluate, features
from src.generate_data import generate_panel

def _wide():
    return features.build_training_wide(generate_panel(n_accounts=600, n_weeks=26, seed=42))

def test_walk_forward_is_temporal():
    tr, te = evaluate.walk_forward_split(_wide(), train_weeks=18)
    assert tr["snapshot_date"].max() <= te["snapshot_date"].min()
    assert len(tr) > 0 and len(te) > 0

def test_full_report_keys_and_model_beats_baseline():
    r = evaluate.full_report(_wide())
    for k in ["precision_at_50","pr_auc","brier_calibrated","baseline_dsa_p50","baseline_best_feature_p50","mrr_saved_at_50"]:
        assert k in r
    assert r["precision_at_50"] >= r["baseline_dsa_p50"]   # el modelo supera la regla trivial
