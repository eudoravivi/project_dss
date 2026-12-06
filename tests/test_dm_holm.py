"""Test jednostkowy: korekta Holma, rodziny porównań (15 par ML vs klasyczny), werdykty."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dss_app.forecasting_engine import ForecastingPipelineService as S


def main():
    adj = S._holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02]), adj          # przykład policzony ręcznie
    assert np.all(S._holm_adjust([0.2, 0.9]) >= np.array([0.2, 0.9]))   # korekta nigdy nie zmniejsza p
    assert np.isnan(S._holm_adjust([np.nan, 0.01])[0]) and S._holm_adjust([np.nan, 0.01])[1] == 0.01

    names = ["Naive (y[t-h])", "Średnia krocząca (MA7)", "Wygładzanie wykładnicze (SES)", "Croston (SBA)", "SARIMAX",
             "Random Forest (Optuna)", "XGBoost (Optuna)", "LightGBM (Optuna)"]
    pairs = S._comparison_pairs(names, "LightGBM (Optuna)")
    fam1 = [p for p in pairs if p[2] == S.FAMILY_ML_CLASSICAL]
    fam2 = [p for p in pairs if p[2] == S.FAMILY_ML_ML]
    assert len(fam1) == 15 and len(fam2) == 3
    assert all(S._is_ml_model_name(a) and not S._is_ml_model_name(b) for a, b, _ in fam1)

    assert S._winner(-3.0, 0.01) == "model_1" and S._winner(3.0, 0.01) == "model_2"
    assert S._winner(-3.0, 0.2) == "brak" and S._winner(0.0, 0.01) == "brak"

    # Test DM: model_1 wyraźnie lepszy => ujemna statystyka i mała p
    rng = np.random.default_rng(0)
    d = rng.normal(-1.0, 1.0, 140)
    r = S._diebold_mariano_from_loss_diff(d, h=28)
    assert r["dm_stat"] < 0 and r["p_value"] < 0.05
    print("DM/Holm OK")


if __name__ == "__main__":
    main()