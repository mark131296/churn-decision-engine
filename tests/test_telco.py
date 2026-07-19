import pathlib, pytest
from src import telco

DATA = pathlib.Path("data/telco.csv")

@pytest.mark.skipif(not DATA.exists(), reason="telco.csv no descargado")
def test_load_telco_clean():
    df = telco.load_telco(str(DATA))
    assert df["Churn"].isin([0,1]).all()
    assert df["TotalCharges"].dtype.kind == "f"
    assert len(df) > 5000

@pytest.mark.skipif(not DATA.exists(), reason="telco.csv no descargado")
def test_telco_report_beats_random():
    r = telco.telco_report()
    assert 0.5 < r["pr_auc"] <= 1.0
    assert r["precision_at_50"] > r["churn_rate"]
    assert 0.5 < r["c_index"] <= 1.0
