"""
Konsekwencje biznesowe prognoz: zapas bezpieczeństwa oraz efekt byczego bicza (bullwhip).

Polityka zamówień „order-up-to" (Chen, Drezner, Ryan, Simchi-Levi 2000, Management Science 46(3);
uogólnienie GOUTP: Chen & Lee 2009; Bray & Mendelson 2012, Management Science 58(5), §2.1):

    S_t = (prognoza popytu w czasie dostawy L) + z · σ_e · sqrt(L)      poziom docelowy (order-up-to level)
    O_t = S_t − S_{t−1} + D_{t−1}                                       zamówienie

Zamówienia NIE są obcinane do zera: model Bray & Mendelson zakłada, że firma może dowolnie
zwracać nadwyżki (O_t może być ujemne).

Prognoza popytu w czasie dostawy:
    - u Chen i in. (popyt stacjonarny, μ̂_t = estymata poziomu) wynosi L · μ̂_t;
    - dla prognoz dziennych z wyraźną sezonowością (np. cykl tygodniowy) poprawnym uogólnieniem
      jest suma prognoz:  F^L_t = F_t + F_{t+1} + … + F_{t+L−1}  (to samo, gdy prognoza jest płaska).
      Literalne L · F_t mnoży skoki dnia tygodnia (np. zamknięte niedziele) przez L, przez co
      nawet prognoza idealna dawała BWE ≈ 90 (patrz `bullwhip_ratio_flat`). W modelu Bray &
      Mendelson sygnały sezonowe są znane z dużym wyprzedzeniem i firma w pełni je antycypuje
      (Propozycja 3: sezonowy bicz β_∞ ≤ 0), co odpowiada użyciu sumy prognoz.
      UWAGA: uogólnienie na sumę prognoz jest adaptacją autorki systemu, nie wzorem z tych prac.

Miary:
    BWE = Var(O) / Var(D)                    (iloraz, jak u Chen i in. 2000; BWE > 1 = wzmocnienie)
    β%  = 100 · (Var(O) − Var(D)) / Var(D)   (różnica wariancji w % wariancji popytu, jak w Bray & Mendelson, wzór (7))
          = 100 · (BWE − 1)

To symulacja polityki order-up-to na prognozach ocenianych modeli, a NIE estymator β_l z pracy
Bray & Mendelson (ten szacuje bicz z wariancji błędów prognoz dla wielu firm i kwartałów).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def _ratio(orders: np.ndarray, demand: np.ndarray) -> float:
    if len(orders) < 3:
        return float("nan")
    vd = float(np.var(demand, ddof=1))
    if vd < 1e-12:
        return float("nan")
    return float(np.var(orders, ddof=1)) / vd


def bullwhip_analysis(
    dates: np.ndarray,
    series_ids: np.ndarray,
    y_true: np.ndarray,
    preds: Dict[str, np.ndarray],
    lead_time_steps: int = 7,
    z: float = 1.645,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    base = pd.DataFrame(
        {"d": pd.to_datetime(dates), "sid": np.asarray(series_ids).astype(str), "y": np.asarray(y_true, float)}
    )
    L = max(1, int(lead_time_steps))
    nan = float("nan")

    for name, p in preds.items():
        df = base.copy()
        df["p"] = np.asarray(p, dtype=float)
        df["e"] = df["y"] - df["p"]

        # Zapas bezpieczeństwa na poziomie SKU (suma po szeregach)
        sigma_sku = df.groupby("sid", observed=True)["e"].std(ddof=1).fillna(0.0)
        ss_sku_sum = float(z * np.sqrt(L) * sigma_sku.sum())

        daily = df.groupby("d")[["y", "p"]].sum().sort_index()
        D = daily["y"].to_numpy()
        F = daily["p"].to_numpy()
        n_days = int(len(D))
        empty = {
            "bullwhip_ratio": nan, "bullwhip_pct": nan, "bullwhip_ratio_flat": nan,
            "safety_stock_aggregate": nan, "safety_stock_sku_sum": ss_sku_sum,
            "mean_order": nan, "n_days": n_days,
        }
        if n_days < L + 3 or np.var(D, ddof=1) < 1e-12:
            out[name] = empty
            continue

        sigma_e = float(np.std(D - F, ddof=1))
        ss = z * sigma_e * np.sqrt(L)

        # Główna miara: prognoza popytu w czasie dostawy = suma prognoz z L kolejnych dni
        n_s = n_days - L + 1
        S = np.array([F[t : t + L].sum() for t in range(n_s)]) + ss
        Dm = D[:n_s]
        orders = S[1:] - S[:-1] + Dm[:-1]
        bwe = _ratio(orders, Dm)

        # Odniesienie: literalny wzór Chen i in. (L · F_t) — zawyżany przez sezonowość dzienną
        S_flat = L * F + ss
        bwe_flat = _ratio(S_flat[1:] - S_flat[:-1] + D[:-1], D)

        out[name] = {
            "bullwhip_ratio": bwe,
            "bullwhip_pct": 100.0 * (bwe - 1.0) if np.isfinite(bwe) else nan,
            "bullwhip_ratio_flat": bwe_flat,
            "safety_stock_aggregate": float(ss),
            "safety_stock_sku_sum": ss_sku_sum,
            "mean_order": float(np.mean(orders)) if len(orders) else nan,
            "n_days": n_days,
        }
    return out