import numpy as np


def retention_scenario(p_cal, effectiveness=0.35, horizon_days=120, step=10):
    p = np.asarray(p_cal, float)
    h = float(p.mean())                    # hazard mensual base ~ churn esperado
    h_t = h * (1.0 - float(effectiveness))  # hazard con intervención
    days = list(range(0, horizon_days + 1, step))
    control = [float((1 - h) ** (d / 30.0)) for d in days]
    treated = [float((1 - h_t) ** (d / 30.0)) for d in days]
    return {
        "days": days,
        "control": control,
        "treated": treated,
        "lift_final": round(treated[-1] - control[-1], 4),
    }
