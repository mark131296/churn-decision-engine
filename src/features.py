# src/features.py
import numpy as np
import pandas as pd
from src import config


def build_labels(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    # churn_date por cuenta = primer snapshot con status CANCELLED
    cancel = (df[df["account_status"] == "CANCELLED"]
              .groupby("account_id")["snapshot_date"].min()
              .rename("churn_date"))
    df = df.merge(cancel, on="account_id", how="left")
    delta = (df["churn_date"] - df["snapshot_date"]).dt.days
    df["days_to_churn"] = delta.where(delta >= 0)
    df["churn_next_30d"] = delta.between(0, 30, inclusive="both").fillna(False)
    # no entrenar sobre el propio snapshot ya cancelado
    return df


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["account_id", "snapshot_date"]).copy()

    def _acc(g):
        g = g.copy()
        # days_since_last_activity: semanas*7 desde la última semana con actividad
        last_active_week = -1
        dsa = []
        for i, active in enumerate(g["activity_this_week"].tolist()):
            if active:
                last_active_week = i
                dsa.append(0)
            else:
                dsa.append((i - last_active_week) * 7 if last_active_week >= 0 else i * 7 + 7)
        g["days_since_last_activity"] = dsa

        # consecutive_zero_days: racha de semanas con 0 créditos * 7
        zero = (g["credits_this_week"] == 0).astype(int).tolist()
        streak, out = 0, []
        for z in zero:
            streak = streak + 1 if z else 0
            out.append(streak * 7)
        g["consecutive_zero_days"] = out

        # ratios vs baseline
        g["credits_pct_of_baseline_7d"] = g["credits_this_week"] / g["credits_baseline_weekly"].replace(0, np.nan)
        below = (g["credits_pct_of_baseline_7d"] < 0.20).astype(int).tolist()
        streak, wbb = 0, []
        for b in below:
            streak = streak + 1 if b else 0
            wbb.append(streak)
        g["weeks_below_20pct_baseline"] = wbb

        # credits_trend_slope: pendiente OLS de últimas 4 semanas
        vals = g["credits_this_week"].tolist()
        slopes = []
        for i in range(len(vals)):
            window = vals[max(0, i - 3):i + 1]
            if len(window) >= 2:
                x = np.arange(len(window))
                slopes.append(float(np.polyfit(x, window, 1)[0]))
            else:
                slopes.append(0.0)
        g["credits_trend_slope"] = slopes

        # attainment
        g["attainment_vs_best"] = g["attainment_current"] / g["attainment_best"].replace(0, np.nan)
        no_cumple = (g["attainment_current"] < 0.5).astype(int).tolist()
        streak, wnc = 0, []
        for c in no_cumple:
            streak = streak + 1 if c else 0
            wnc.append(streak)
        g["weeks_no_cumple_consecutive"] = wnc

        # connection_rate delta week-over-week
        g["connection_rate_delta_wow"] = g["connection_rate"].diff().fillna(0.0)
        return g

    grouped = df.groupby("account_id", group_keys=False).apply(_acc)
    # pandas >= 3.0 excludes the grouping column from the frame passed to/returned
    # by apply(); restore it via the preserved row index (order/index untouched by _acc).
    if "account_id" not in grouped.columns:
        grouped["account_id"] = df.loc[grouped.index, "account_id"]
    df = grouped
    df["credits_pct_of_baseline_7d"] = df["credits_pct_of_baseline_7d"].fillna(0.0)
    df["attainment_vs_best"] = df["attainment_vs_best"].fillna(0.0)
    return df


def build_training_wide(panel: pd.DataFrame) -> pd.DataFrame:
    df = build_labels(panel)
    df = build_features(df)
    # excluir el snapshot que ya está CANCELLED (el churn ya ocurrió ahí)
    df = df[df["account_status"] != "CANCELLED"]
    # mrr_usd se conserva para la capa económica (NO es feature del modelo — train.py
    # usa solo config.MVP_FEATURES; aquí viaja como metadato, igual que days_to_churn).
    keep = ["account_id", "snapshot_date"] + config.MVP_FEATURES + [config.TARGET, "days_to_churn"]
    if "mrr_usd" in df.columns:
        keep = keep + ["mrr_usd"]
    return df[keep].reset_index(drop=True)


if __name__ == "__main__":
    from src.generate_data import generate_panel
    panel = pd.read_parquet(config.DATA_DIR / "raw_synthetic.parquet")
    wide = build_training_wide(panel)
    wide.to_parquet(config.DATA_DIR / "training_wide.parquet", index=False)
    rate = wide[config.TARGET].mean()
    print(f"training_wide: {len(wide)} filas, churn rate = {rate:.1%}")
