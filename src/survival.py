import pickle
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from src import config, features

LANDMARK_WEEK = 8
# features para Cox: numéricas sin la colineal consecutive_zero_days,
# + binaria cancel_at_period_end + ordinal lifecycle_phase.
# echo_causa_codigo se excluye (es nominal, no ordinal → un HR no tendría sentido).
SURVIVAL_FEATURES = [f for f in config.NUMERIC_FEATURES if f != "consecutive_zero_days"] + \
    ["cancel_at_period_end", "lifecycle_phase"]


def build_survival_dataset(panel, landmark_week=LANDMARK_WEEK):
    labeled = features.build_features(features.build_labels(panel))
    rows = []
    for _, g in labeled.groupby("account_id"):
        g = g.sort_values("snapshot_date").reset_index(drop=True)
        if len(g) <= landmark_week:
            continue                       # churned/exited before the landmark
        lm = g.iloc[landmark_week]
        lm_date = lm["snapshot_date"]
        churn_date = lm["churn_date"]
        last_date = g["snapshot_date"].max()
        if pd.notna(churn_date):
            if churn_date <= lm_date:
                continue                   # already churned by the landmark
            duration = (churn_date - lm_date).days
            event = 1
        else:
            duration = (last_date - lm_date).days
            event = 0
        if duration <= 0:
            continue
        row = {f: lm[f] for f in SURVIVAL_FEATURES}
        row["duration"] = float(duration)
        row["event"] = int(event)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["cancel_at_period_end"] = df["cancel_at_period_end"].astype(int)
    return df


def fit_cox(surv_df, penalizer=0.5):
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(surv_df, duration_col="duration", event_col="event")
    return cph


def main():
    panel = pd.read_parquet(config.DATA_DIR / "raw_synthetic.parquet")
    df = build_survival_dataset(panel)
    n_ev = int(df["event"].sum())
    print(f"Survival dataset: {len(df)} cuentas, {n_ev} eventos (churn), "
          f"{len(df) - n_ev} censuradas")
    cph = fit_cox(df)
    print(f"C-index: {cph.concordance_index_:.3f}")
    hr = cph.hazard_ratios_.sort_values(ascending=False)
    print("Top hazard ratios (>1 = mas riesgo):")
    print(hr.head(6).to_string())
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.MODEL_DIR / "churn_cox.pkl", "wb") as f:
        pickle.dump({"model": cph, "features": SURVIVAL_FEATURES,
                     "landmark_week": LANDMARK_WEEK}, f)


if __name__ == "__main__":
    main()
