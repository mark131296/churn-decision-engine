import numpy as np
from src import config, train, metrics, economics, calibration


def walk_forward_split(wide, train_weeks=18):
    wide = wide.sort_values("snapshot_date")
    cutoff = wide["snapshot_date"].drop_duplicates().sort_values().iloc[train_weeks]
    tr = wide[wide["snapshot_date"] < cutoff].copy()
    te = wide[wide["snapshot_date"] >= cutoff].copy()
    return tr, te


def full_report(wide):
    tr, te = train.split_by_account(wide, seed=config.RANDOM_SEED)
    yte = te[config.TARGET].astype(int).values
    mrr = te["mrr_usd"].values if "mrr_usd" in te else np.full(len(te), 199.0)

    model = train.train_model(tr)
    p = model.predict_proba(te[config.MVP_FEATURES])[:, 1]

    cal = calibration.fit_calibrated(tr)
    p_cal = cal.predict_proba(te[config.MVP_FEATURES])[:, 1]

    dsa = te["days_since_last_activity"].values.astype(float)
    best_feat = -te["attainment_vs_best"].values.astype(float)

    return {
        "precision_at_50": metrics.precision_at_k(yte, p, 50),
        "pr_auc": metrics.pr_auc(yte, p),
        "brier_calibrated": calibration.brier(yte, p_cal),
        "baseline_dsa_p50": metrics.precision_at_k(yte, dsa, 50),
        "baseline_best_feature_p50": metrics.precision_at_k(yte, best_feat, 50),
        "mrr_saved_at_50": economics.total_mrr_saved_at_k(yte, p, mrr, 50),
    }
