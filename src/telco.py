import numpy as np
import pandas as pd
import lightgbm as lgb
from lifelines import CoxPHFitter
from sklearn.model_selection import train_test_split
from src import config, metrics


def load_telco(path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["Churn"] = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)
    return df


def _features(df):
    num = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
           "OnlineSecurity", "PaperlessBilling", "SeniorCitizen"]
    cat = [c for c in cat if c in df.columns]
    X = df[num].copy()
    for c in cat:
        X[c] = df[c].astype("category").cat.codes
    return X


def telco_report(path="data/telco.csv"):
    df = load_telco(path)
    X = _features(df); y = df["Churn"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=config.RANDOM_SEED, stratify=y)
    neg, pos = int((ytr == 0).sum()), max(1, int(ytr.sum()))
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                           scale_pos_weight=neg / pos, random_state=config.RANDOM_SEED, verbose=-1)
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    # survival sobre tenure
    surv = df[["tenure", "Churn", "MonthlyCharges", "TotalCharges"]].copy()
    surv = surv[surv["tenure"] > 0]
    cph = CoxPHFitter(penalizer=0.1).fit(surv, duration_col="tenure", event_col="Churn")
    return {
        "precision_at_50": metrics.precision_at_k(yte.values, p, 50),
        "pr_auc": metrics.pr_auc(yte.values, p),
        "churn_rate": float(y.mean()),
        "c_index": float(cph.concordance_index_),
    }
