import numpy as np
import pandas as pd
from src.generate_data import generate_panel

def test_panel_shape_and_columns():
    df = generate_panel(n_accounts=200, n_weeks=26, seed=42)
    # una fila por cuenta-semana como máximo (menos si cancelan y salen del panel)
    assert df["account_id"].nunique() == 200
    assert {"account_id", "snapshot_date", "health", "account_status",
            "credits_this_week", "attainment_current"}.issubset(df.columns)
    assert df["health"].between(0, 1).all()

def test_reproducible():
    a = generate_panel(n_accounts=50, n_weeks=10, seed=42)
    b = generate_panel(n_accounts=50, n_weeks=10, seed=42)
    pd.testing.assert_frame_equal(a, b)

def test_low_health_reduces_credits():
    # La señal debe existir: salud baja -> menos créditos relativos
    df = generate_panel(n_accounts=500, n_weeks=26, seed=42)
    low = df[df["health"] < 0.3]["credits_this_week"].mean()
    high = df[df["health"] > 0.7]["credits_this_week"].mean()
    assert low < high * 0.6  # cuentas enfermas consumen claramente menos

def test_some_accounts_cancel():
    df = generate_panel(n_accounts=500, n_weeks=26, seed=42)
    assert (df["account_status"] == "CANCELLED").any()

def test_low_health_accounts_have_zero_weeks():
    df = generate_panel(n_accounts=500, n_weeks=26, seed=42)
    low = df[df["health"] < 0.3]
    high = df[df["health"] > 0.7]
    # cuentas enfermas tienen muchas más semanas en cero que las sanas
    assert (low["credits_this_week"] == 0).mean() > 0.25
    assert (high["credits_this_week"] == 0).mean() < 0.10

def test_mrr_present_and_tiered():
    df = generate_panel(n_accounts=300, n_weeks=26, seed=42)
    assert "mrr_usd" in df.columns
    assert (df["mrr_usd"] > 0).all()
    # MRR correlaciona con el precio de plan (tiers más caros pagan más)
    hi = df[df["plan_price_usd"] >= 999]["mrr_usd"].mean()
    lo = df[df["plan_price_usd"] <= 199]["mrr_usd"].mean()
    assert hi > lo * 2

def test_cold_start_flag():
    df = generate_panel(n_accounts=300, n_weeks=26, seed=42)
    assert "is_cold_start" in df.columns
    # cada cuenta tiene algunas semanas de cold-start al inicio
    first = df.sort_values(["account_id","snapshot_date"]).groupby("account_id").head(1)
    assert first["is_cold_start"].mean() > 0.8
