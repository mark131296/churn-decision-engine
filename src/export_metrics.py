import json
import numpy as np
import pandas as pd
from src import config, features, train, metrics, calibration, economics, evaluate, survival
from src.generate_data import generate_panel


def build_dashboard_json():
    panel = generate_panel()
    wide = features.build_training_wide(panel)
    tr, te = train.split_by_account(wide, seed=config.RANDOM_SEED)
    yte = te[config.TARGET].astype(int).values
    mrr = te["mrr_usd"].values if "mrr_usd" in te else np.full(len(te), 199.0)

    model = train.train_model(tr)
    p = model.predict_proba(te[config.MVP_FEATURES])[:, 1]
    cal = calibration.fit_calibrated(tr)
    p_cal = cal.predict_proba(te[config.MVP_FEATURES])[:, 1]

    # precision@k curve
    ks = [10, 25, 50, 75, 100, 150, 200]
    pk_model = [metrics.precision_at_k(yte, p, k) for k in ks]
    pk_rule = [metrics.precision_at_k(yte, te["days_since_last_activity"].values.astype(float), k) for k in ks]

    # top-10 por expected MRR saved (cuentas únicas: una fila por account_id, la de mayor EV)
    top = economics.prioritize(te[["account_id"]].assign(mrr=mrr), p_cal, mrr, k=len(te))
    top = top.drop_duplicates("account_id", keep="first").head(10)

    out = {
        "synthetic": evaluate.full_report(wide),
        "reliability": calibration.reliability_curve(yte, p_cal, bins=10),
        "precision_at_k": {"ks": ks, "model": pk_model, "rule": pk_rule},
        "top_mrr": top[["account_id", "expected_mrr_saved"]].round(2).to_dict(orient="records"),
        "base_rate": float(yte.mean()),
    }
    # motor de cartera: agregados, uplift, capacidad, scatter riesgo×MRR
    from src import portfolio, uplift, capacity
    mrr_te = te["mrr_usd"].to_numpy(float) if "mrr_usd" in te else np.full(len(te), 199.0)
    scored = pd.DataFrame({
        "account_id": te["account_id"].to_numpy(),
        "p_cal": p_cal, "mrr": mrr_te,
        "echo_causa_codigo": te["echo_causa_codigo"].to_numpy(int),
        "y_true": yte,
    })
    out["portfolio"] = portfolio.score_portfolio(scored)
    out["uplift"] = uplift.retention_scenario(p_cal, effectiveness=0.35)
    out["capacity"] = capacity.capacity_curve(p_cal, mrr_te, max_k=150)
    # scatter de las cuentas EN RIESGO (media/alta/crítica) — el set accionable —
    # repartidas en su rango de p̂, para mostrar "prioriza por MRR, no solo por riesgo".
    atrisk = np.array([portfolio.tier_of(float(x)) != "sana" for x in p_cal])
    ar_idx = np.where(atrisk)[0]
    if len(ar_idx) > 120:
        o = ar_idx[np.argsort(p_cal[ar_idx])]
        ar_idx = o[np.linspace(0, len(o) - 1, 120).astype(int)]
    out["scatter"] = [{"p": round(float(p_cal[i]), 3), "mrr": round(float(mrr_te[i]), 0),
                       "tier": portfolio.tier_of(float(p_cal[i]))} for i in ar_idx]

    try:
        from src import telco
        out["telco"] = telco.telco_report()
    except Exception as e:
        out["telco"] = {"error": str(e)}
    return out


if __name__ == "__main__":
    data = build_dashboard_json()
    with open(config.DATA_DIR / "dashboard_metrics.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print("dashboard_metrics.json escrito")
    print(json.dumps({k: v for k, v in data.items() if k in ("synthetic", "telco", "base_rate")}, indent=2))
