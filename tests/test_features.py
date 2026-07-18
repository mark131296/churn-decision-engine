# tests/test_features.py
import numpy as np
import pandas as pd
from src.generate_data import generate_panel
from src import features, config

def test_label_backfill_within_30d():
    panel = generate_panel(n_accounts=300, n_weeks=26, seed=42)
    labeled = features.build_labels(panel)
    # toda fila con churn_next_30d=True debe tener churn_date dentro de 30 días
    pos = labeled[labeled["churn_next_30d"] == True]
    delta = (pos["churn_date"] - pos["snapshot_date"]).dt.days
    assert (delta.between(0, 30)).all()
    # y debe haber positivos
    assert len(pos) > 0

def test_no_leakage_columns_in_output():
    panel = generate_panel(n_accounts=100, n_weeks=26, seed=42)
    wide = features.build_training_wide(panel)
    forbidden = {"churn_date", "churn_cause_echo", "rescue_last_outcome",
                 "is_tbc_at_snapshot", "health", "account_status"}
    assert forbidden.isdisjoint(wide.columns)

def test_wide_has_all_mvp_features_and_target():
    panel = generate_panel(n_accounts=100, n_weeks=26, seed=42)
    wide = features.build_training_wide(panel)
    for col in config.MVP_FEATURES + [config.TARGET]:
        assert col in wide.columns, f"falta {col}"

def test_days_since_last_activity_monotonic_when_inactive():
    # construir un panel mínimo de 1 cuenta con actividad en semana 0 y luego nada
    rows = []
    for w in range(4):
        rows.append({"account_id": 1, "snapshot_date": pd.Timestamp("2025-01-06") + pd.Timedelta(weeks=w),
                     "activity_this_week": w == 0, "credits_this_week": 100 if w == 0 else 0,
                     "credits_baseline_weekly": 100, "attainment_current": 1.0,
                     "attainment_best": 1.0, "connection_rate": 0.9, "health": 0.5,
                     "account_status": "ACTIVE"})
    panel = pd.DataFrame(rows)
    feat = features.build_features(panel).sort_values("snapshot_date")
    vals = feat["days_since_last_activity"].tolist()
    assert vals == sorted(vals)  # no decrece mientras siga inactiva
