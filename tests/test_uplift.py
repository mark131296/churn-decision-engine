import numpy as np
from src import uplift

def test_treated_survives_better():
    p = np.full(500, 0.15)
    r = uplift.retention_scenario(p, effectiveness=0.4)
    assert len(r["days"]) == len(r["control"]) == len(r["treated"])
    # en cada punto (salvo t=0) treated >= control
    assert all(t >= c - 1e-9 for t, c in zip(r["treated"], r["control"]))
    assert r["lift_final"] > 0

def test_curves_start_at_one():
    r = uplift.retention_scenario(np.full(100, 0.1))
    assert abs(r["control"][0] - 1.0) < 1e-9 and abs(r["treated"][0] - 1.0) < 1e-9
