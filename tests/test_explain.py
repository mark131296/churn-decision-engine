from src import explain, config, features, train
from src.generate_data import generate_panel

def _model():
    wide = features.build_training_wide(generate_panel(n_accounts=400, n_weeks=26, seed=42))
    tr, _ = train.split_by_account(wide, seed=42)
    return train.train_model(tr)

def test_top_drivers_are_per_account():
    m = _model()
    dis = {f: 0 for f in config.MVP_FEATURES} | {"days_since_last_activity":60,"attainment_current":0.1,"attainment_vs_best":0.1,"ticket_sentiment_avg":-0.9}
    hty = {f: 0 for f in config.MVP_FEATURES} | {"attainment_current":1.1,"attainment_vs_best":1.0,"ticket_sentiment_avg":0.8}
    d1 = explain.top_drivers(m, dis); d2 = explain.top_drivers(m, hty)
    assert len(d1) <= 3 and all("feature" in x and "shap" in x for x in d1)
    assert [x["feature"] for x in d1] != [x["feature"] for x in d2]

def test_recommend_action_returns_string():
    m = _model()
    feats = {f: 0 for f in config.MVP_FEATURES} | {"echo_causa_codigo": 1}
    a = explain.recommend_action(feats)
    assert isinstance(a, str) and len(a) > 0
