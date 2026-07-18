from pathlib import Path

RANDOM_SEED = 42
N_ACCOUNTS = 1000
N_WEEKS = 26  # ~6 meses de historia semanal

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

# Features del MVP (nombres verbatim del .md base)
NUMERIC_FEATURES = [
    "days_since_last_activity",
    "credits_pct_of_baseline_7d",
    "weeks_below_20pct_baseline",
    "credits_trend_slope",
    "consecutive_zero_days",
    "attainment_current",
    "weeks_no_cumple_consecutive",
    "attainment_vs_best",
    "sentinel_alert_level_numeric",
    "guardian_messages_unanswered",
    "ticket_sentiment_avg",
    "tickets_unresolved_14d",
    "connection_rate_delta_wow",
    "plan_price_usd",
    "payment_failures_90d",
]
CATEGORICAL_FEATURES = [
    # cancel_at_period_end se EXCLUYE a propósito: es una señal confirmatoria
    # (el cliente ya avisó que no renueva), no predictiva. Ver README / limitaciones.
    "echo_causa_codigo",      # int 1-8
    "lifecycle_phase",        # 0=Onboarding,1=Ramp,2=Established
]
MVP_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churn_next_30d"
