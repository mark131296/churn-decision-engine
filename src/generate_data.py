import math
import numpy as np
import pandas as pd
from datetime import date, timedelta
from src import config


def _health_trajectory(rng, n_weeks):
    """Salud latente 0-1 por semana. Algunas cuentas entran en declive."""
    start = rng.uniform(0.55, 0.95)
    traj = np.empty(n_weeks)
    traj[0] = start
    declines = rng.random() < 0.35  # 35% de cuentas se deterioran
    decline_start = rng.integers(4, n_weeks - 2) if declines else n_weeks + 1
    drift = rng.normal(0, 0.03, n_weeks)
    for w in range(1, n_weeks):
        step = drift[w]
        if w >= decline_start:
            step -= rng.uniform(0.04, 0.10)  # caída sostenida
        traj[w] = np.clip(traj[w - 1] + step, 0.0, 1.0)
    return traj


def generate_panel(n_accounts=config.N_ACCOUNTS, n_weeks=config.N_WEEKS,
                   seed=config.RANDOM_SEED):
    rng = np.random.default_rng(seed)
    monday0 = date(2025, 1, 6)  # un lunes
    plans = np.array([49, 199, 499, 999, 1999])
    rows = []
    for acc in range(n_accounts):
        health = _health_trajectory(rng, n_weeks)
        plan_price = float(rng.choice(plans))
        baseline = int(rng.integers(400, 4000))
        best_att = rng.uniform(0.6, 1.2)
        causa = int(rng.integers(1, 9))
        go_live_offset = int(rng.integers(0, 40))
        cancelled = False
        for w in range(n_weeks):
            if cancelled:
                break
            h = health[w]
            snap = monday0 + timedelta(weeks=w)
            # features crudas condicionadas a la salud (con ruido)
            # dormancy: cuentas enfermas dejan de usar el producto (créditos -> 0)
            inactive = rng.random() < (1 - h) ** 2   # prob crece al caer la salud
            seasonal = 1.0 + 0.05 * math.sin(2 * math.pi * (w % 13) / 13)
            credits = 0 if inactive else max(0, int(rng.normal(baseline * h * seasonal, baseline * 0.15)))
            activity = credits > 0
            attainment = float(np.clip(best_att * h + rng.normal(0, 0.05), 0, 2))
            sentinel = int(np.clip(round((1 - h) * 3 + rng.normal(0, 0.4)), 0, 3))
            guardian_unans = int(max(0, rng.poisson((1 - h) * 3)))
            ticket_sent = float(np.clip((h - 0.5) * 2 + rng.normal(0, 0.2), -1, 1))
            tickets_unres = int(max(0, rng.poisson((1 - h) * 2)))
            conn_rate = float(np.clip(h + rng.normal(0, 0.08), 0, 1))
            pay_fails = int(rng.poisson((1 - h) * 1.5))
            cancel_flag = bool(h < 0.35 and rng.random() < 0.5)
            days_go_live = go_live_offset + w * 7
            lifecycle = 0 if days_go_live < 30 else (1 if days_go_live < 60 else 2)
            # MRR coherente con el tier. Determinístico (no consume rng) para no
            # desplazar el stream aleatorio de las señales — jitter estable por cuenta.
            mrr_usd = float(round(plan_price * (0.9 + 0.2 * ((acc % 11) / 10.0)), 2))
            # cold-start: primeras 4 semanas de vida de la cuenta
            is_cold_start = bool(w < 4)

            rows.append({
                "account_id": acc,
                "workspace_id": acc,
                "snapshot_date": pd.Timestamp(snap),
                "snapshot_week": snap.isocalendar().week,
                "snapshot_year": snap.year,
                "health": h,
                "account_status": "ACTIVE",
                "credits_this_week": credits,
                "credits_baseline_weekly": baseline,
                "activity_this_week": activity,
                "attainment_current": attainment,
                "attainment_best": best_att,
                "sentinel_alert_level_numeric": sentinel,
                "guardian_messages_unanswered": guardian_unans,
                "ticket_sentiment_avg": ticket_sent,
                "tickets_unresolved_14d": tickets_unres,
                "connection_rate": conn_rate,
                "plan_price_usd": plan_price,
                "payment_failures_90d": pay_fails,
                "cancel_at_period_end": cancel_flag,
                "echo_causa_codigo": causa,
                "lifecycle_phase": lifecycle,
                "days_since_go_live": days_go_live,
                "mrr_usd": mrr_usd,
                "is_cold_start": is_cold_start,
            })
            # regla de cancelación: salud baja sostenida (+ sorpresas por ruido)
            churn_prob = 0.35 if h < 0.30 else (0.05 if h < 0.45 else 0.005)
            if rng.random() < churn_prob:
                rows[-1]["account_status"] = "CANCELLED"
                cancelled = True
    return pd.DataFrame(rows)


if __name__ == "__main__":
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_panel()
    df.to_parquet(config.DATA_DIR / "raw_synthetic.parquet", index=False)
    print(f"Panel generado: {len(df)} filas, {df['account_id'].nunique()} cuentas, "
          f"{(df['account_status']=='CANCELLED').sum()} cancelaciones")
