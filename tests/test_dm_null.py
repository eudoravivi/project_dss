"""Test kontrolny rozmiaru testu: przy braku różnicy między modelami (H0) odsetek odrzuceń
łącznego testu (max z p-HLN i p-testu na średnich okien) nie może istotnie przekraczać poziomu α.
Struktura błędów odwzorowuje rolling-origin: K okien x h dni, silna korelacja wewnątrz okna."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dss_app.forecasting_engine import ForecastingPipelineService as S


def rejection_rate(alpha=0.05, K=10, h=28, n_sim=1500, seed=1):
    rng = np.random.default_rng(seed)
    rej = 0
    for _ in range(n_sim):
        win = rng.normal(0, 1, (K, 1))                      # wspólny składnik okna (korelacja wewnątrz okna)
        d = (win * 0.8 + rng.normal(0, 1, (K, h))).ravel()  # E[d]=0 (H0)
        p_h = S._diebold_mariano_from_loss_diff(d, h=h)["p_value_one_sided"]
        p_w = S._window_level_t_p(d, K)["p_one"]
        rej += max(p_h, p_w) < alpha
    return rej / n_sim


def test_null_rejection_rate_not_above_alpha():
    r = rejection_rate()
    assert r <= 0.065, f"odsetek odrzuceń H0 = {r:.3f} > 0.065 (nominalnie 0.05)"


if __name__ == "__main__":
    print("rozmiar testu:", rejection_rate())