import numpy as np
from src import calibration, config, features, train
from src.generate_data import generate_panel

def _split():
    wide = features.build_training_wide(generate_panel(n_accounts=500, n_weeks=26, seed=42))
    return train.split_by_account(wide, seed=42)

def test_calibrated_proba_in_range():
    tr, te = _split()
    m = calibration.fit_calibrated(tr)
    p = m.predict_proba(te[config.MVP_FEATURES])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()

def test_reliability_curve_shape():
    y = np.array([0,0,1,1,1,0,1,0,1,1]); p = np.array([.1,.2,.9,.8,.7,.3,.6,.2,.95,.85])
    rc = calibration.reliability_curve(y, p, bins=5)
    assert len(rc["bin_mid"]) == len(rc["observed"]) == len(rc["count"])

def test_brier_range():
    y = np.array([0,1,1,0]); p = np.array([.2,.8,.7,.3])
    assert 0.0 <= calibration.brier(y, p) <= 1.0
