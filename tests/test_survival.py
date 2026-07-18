import pandas as pd
from src.generate_data import generate_panel
from src import survival

def _ds():
    return survival.build_survival_dataset(generate_panel(n_accounts=400, n_weeks=26, seed=42))

def test_dataset_has_events_and_censoring():
    df = _ds()
    assert df["event"].isin([0, 1]).all()
    assert df["event"].sum() > 0            # hay churns (eventos)
    assert (df["event"] == 0).sum() > 0     # hay censurados
    assert (df["duration"] > 0).all()

def test_dataset_columns():
    df = _ds()
    for c in survival.SURVIVAL_FEATURES + ["duration", "event"]:
        assert c in df.columns

def test_cox_beats_random():
    df = _ds()
    cph = survival.fit_cox(df)
    assert 0.5 < cph.concordance_index_ <= 1.0
