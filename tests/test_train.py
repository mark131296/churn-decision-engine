# tests/test_train.py
import pandas as pd
from src.generate_data import generate_panel
from src import features, train

def _wide():
    return features.build_training_wide(generate_panel(n_accounts=400, n_weeks=26, seed=42))

def test_split_has_no_shared_accounts():
    tr, te = train.split_by_account(_wide(), seed=42, test_size=0.25)
    assert set(tr["account_id"]).isdisjoint(set(te["account_id"]))
    assert len(te) > 0 and len(tr) > 0

def test_model_trains_and_predicts_proba():
    tr, te = train.split_by_account(_wide(), seed=42)
    model = train.train_model(tr)
    proba = model.predict_proba(te[train.config.MVP_FEATURES])[:, 1]
    assert len(proba) == len(te)
    assert ((proba >= 0) & (proba <= 1)).all()
