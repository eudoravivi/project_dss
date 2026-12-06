"""Testy poprawności uzgadniania prognoz hierarchicznych (przykłady liczone ręcznie + własności)."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dss_app.hierarchy import (build_summing_matrix, reconcile_forecasts, aggregate_base_forecast,
                               evaluate_reconciliation, RECON_METHODS)


def test_ols_hand_example():
    # hierarchia: suma = a + b. S=[[1,1],[1,0],[0,1]]. Prognozy bazowe: suma=10, a=3, b=4.
    S = np.array([[1, 1], [1, 0], [0, 1]], float)
    out = reconcile_forecasts(S, np.array([[10.0, 3.0, 4.0]]), np.ones(3))
    # ręcznie: (S'S)^-1 S' y = 1/3 [[2,-1],[-1,2]] [13,14] = [4,5]; suma = 9
    assert np.allclose(out, [[9.0, 4.0, 5.0]])


def test_wls_hand_example():
    # wagi W = diag(2,1,1) (suma ma wariancję 2): ręcznie wyliczone rozwiązanie
    S = np.array([[1, 1], [1, 0], [0, 1]], float)
    W = np.array([2.0, 1.0, 1.0])
    out = reconcile_forecasts(S, np.array([[10.0, 3.0, 4.0]]), W)
    Winv = np.diag(1 / W)
    b = np.linalg.inv(S.T @ Winv @ S) @ S.T @ Winv @ np.array([10.0, 3.0, 4.0])
    assert np.allclose(out[0], S @ b)
    assert np.isclose(out[0][0], out[0][1] + out[0][2])            # spójność


def test_coherent_base_unchanged():
    S, names, lv = build_summing_matrix(np.array(["s1", "s1", "s2"]), np.array(["A", "B", "A"]))
    b = np.array([[1.0, 2.0, 3.0]])
    base = b @ S.T
    for w in (np.ones(S.shape[0]), S.sum(axis=1)):
        assert np.allclose(reconcile_forecasts(S, base, w), base)


def test_coherence_random():
    rng = np.random.default_rng(0)
    S, names, lv = build_summing_matrix(np.array(["s1", "s1", "s2", "s2"]), np.array(["A", "B", "A", "B"]))
    base = rng.normal(5, 2, size=(6, S.shape[0]))
    out = reconcile_forecasts(S, base, S.sum(axis=1))
    nb = 4
    assert np.allclose(out[:, 0], out[:, -nb:].sum(axis=1))         # suma = suma szeregów
    assert np.allclose(out[:, 1], out[:, -nb:-nb + 2].sum(axis=1))  # sklep s1 = szeregi 0,1


def test_aggregate_base_nonnegative_and_weekly():
    d = pd.date_range("2024-01-01", periods=140)
    y = 10 + 5 * (d.dayofweek == 5)
    f = aggregate_base_forecast(np.asarray(y, float), d.to_numpy(), pd.date_range("2024-05-20", periods=7).to_numpy())
    assert (f >= 0).all() and f.max() > f.min()


def test_evaluate_reconciliation_runs():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2024-01-01", periods=120)
    sids = ["a", "b", "c", "d"]
    st = {"a": "s1", "b": "s1", "c": "s2", "d": "s2"}
    ct = {"a": "X", "b": "Y", "c": "X", "d": "Y"}
    rows = [(d, s, st[s], ct[s], float(rng.poisson(5 + 3 * (d.dayofweek == 4)))) for d in dates for s in sids]
    df = pd.DataFrame(rows, columns=["date", "sid", "store", "cat", "y"])
    hist, test = df[df.date < "2024-04-02"], df[df.date >= "2024-04-02"].reset_index(drop=True)
    preds = {"M": test["y"].to_numpy() + rng.normal(0, 1, len(test))}
    res = evaluate_reconciliation(hist, test, preds)
    assert set(res["method"]) == {"bottom-up", *RECON_METHODS}
    assert set(res["level"]) == {"SUMA", "Sklepy", "Kategorie", "Szeregi jednostkowe"}
    assert np.isfinite(res["RMSE"]).all()


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("OK", n)