import numpy as np
import pandas as pd
from src import config

# causa (echo_causa_codigo 1-8) -> acción recomendada (lenguaje ChurnControl)
CAUSE_ACTION = {
    1: "PREVENTION: reactivación de uso — mostrar quick-win y agendar sesión de valor.",
    2: "RETENTION: revisar costo/outcome — recalibrar plan o alcance con el KAM.",
    3: "RETENTION: objeción de precio — ofrecer ajuste/anualidad antes del vencimiento.",
    4: "PREVENTION: soporte — escalar tickets abiertos y hacer follow-up humano.",
    5: "RETENTION: competidor — llamada del KAM con caso de valor diferencial.",
    6: "PREVENTION: producto — recoger feedback y priorizar gap con producto.",
    7: "RETENTION: cambio interno — reonboarding del nuevo owner de la cuenta.",
    8: "PREVENTION: causa no declarada — diagnóstico proactivo (Type B/C).",
}


def top_drivers(model, features_dict, k=3):
    feats = config.MVP_FEATURES
    row = {f: features_dict.get(f, 0) for f in feats}
    X = pd.DataFrame([row])
    contrib = model.predict(X, pred_contrib=True)[0][:len(feats)]  # sin el base value
    order = np.argsort(-contrib)[:k]
    return [{"feature": feats[i], "shap": float(contrib[i]), "value": float(row[feats[i]])} for i in order]


def recommend_action(features_dict):
    causa = int(features_dict.get("echo_causa_codigo", 0) or 0)
    if causa in CAUSE_ACTION:
        return CAUSE_ACTION[causa]
    return "PREVENTION: diagnóstico proactivo — revisar drivers y contactar antes del churn intent."
