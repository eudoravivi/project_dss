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

Zapas bezpieczeństwa (SS) — metoda nieparametryczna (empiryczny kwantyl):
    Wzór normalny SS = z · σ_e · sqrt(L) zakłada normalność i niezależność błędów w kolejnych dniach,
    co dla przerywanego, skośnego popytu pojedynczych SKU jest nietrafne. Główną miarą jest dlatego
    SS_i = max(0, Q_P(C_i)), gdzie C_i = Σ_{k=0}^{L-1} (D_{t+k} − F_{t+k}) to błąd skumulowany popytu w czasie
    dostawy L (okna kroczące po L kolejnych dniach w obrębie szeregu), a Q_P — empiryczny kwantyl rzędu P
    (interpolacja „higher”, czyli nie niżej niż docelowy poziom obsługi). Kwantyl jest kalibrowany na błędach
    z okresu PRZED oknem oceny (okna kroczące), a gdy ich brak — na błędach okna ocenianego (wtedy
    `ss_basis` = "okno_testowe"). Wzór normalny jest zachowany wyłącznie jako odniesienie (`*_normal`).
    `service_level_validation` mierzy osiągnięty cykliczny poziom obsługi (CSL) obu metod na oknie
    ocenianym względem docelowego P.

To symulacja polityki order-up-to na prognozach ocenianych modeli, a NIE estymator β_l z pracy
Bray & Mendelson (ten szacuje bicz z wariancji błędów prognoz dla wielu firm i kwartałów).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

MIN_CALIBRATION_WINDOWS = 10  # minimalna liczba okien L-dniowych na szereg do estymacji kwantyla


def _ratio(orders: np.ndarray, demand: np.ndarray) -> float:
    if len(orders) < 3:
        return float("nan")
    vd = float(np.var(demand, ddof=1))
    if vd < 1e-12:
        return float("nan")
    return float(np.var(orders, ddof=1)) / vd


def _lead_time_windows(
    dates: np.ndarray, sids: np.ndarray, e: np.ndarray, L: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Błędy skumulowane w czasie dostawy: C = Σ e po L kolejnych krokach w obrębie szeregu.
    Zwraca (C, data_początku_okna, data_końca_okna, kod_szeregu, nazwy_szeregów); uwzględnia tylko
    okna ciągłe w czasie (bez luk kalendarza) i w obrębie jednego szeregu.
    """
    empty = (np.array([]), np.array([], dtype="datetime64[ns]"), np.array([], dtype="datetime64[ns]"),
             np.array([], dtype=np.int64), np.array([], dtype=object))
    dts = pd.to_datetime(pd.Series(dates)).to_numpy()
    codes, uniq = pd.factorize(pd.Series(np.asarray(sids)).astype(str), sort=False)
    e = np.asarray(e, dtype=float)
    n = len(e)
    L = max(1, int(L))
    if n < L:
        return empty
    order = np.lexsort((dts, codes))
    dts, codes, e = dts[order], codes[order], e[order]
    ud = np.unique(dts)
    step = int(np.median(np.diff(ud).astype("timedelta64[D]").astype(np.int64))) if len(ud) > 1 else 1
    step = max(1, step)
    cs = np.cumsum(e)
    idx = np.arange(L - 1, n)
    start = idx - (L - 1)
    prev = np.where(start > 0, cs[np.maximum(start - 1, 0)], 0.0)
    c = cs[idx] - prev
    gap_days = (dts[idx] - dts[start]).astype("timedelta64[D]").astype(np.int64)
    ok = (codes[idx] == codes[start]) & (gap_days == (L - 1) * step)
    return c[ok], dts[start][ok], dts[idx][ok], codes[idx][ok], np.asarray(uniq, dtype=object)


def _empirical_ss_by_series(
    c: np.ndarray, codes: np.ndarray, names: np.ndarray, service_level: float,
    min_windows: int = MIN_CALIBRATION_WINDOWS,
) -> pd.Series:
    """SS_i = max(0, Q_P(C_i)) per szereg (NaN, gdy szereg ma < min_windows okien)."""
    if len(c) == 0:
        return pd.Series(dtype=float)
    frame = pd.DataFrame({"code": codes, "c": c})
    grp = frame.groupby("code")["c"]
    q = grp.quantile(float(service_level), interpolation="higher")
    cnt = grp.size()
    q = q.where(cnt >= int(min_windows))
    q = q.clip(lower=0.0)
    q.index = [names[i] for i in q.index]
    return q


def _normal_ss_by_series(df: pd.DataFrame, L: int, z: float) -> pd.Series:
    sigma = df.groupby("sid", observed=True)["e"].std(ddof=1).fillna(0.0)
    return z * np.sqrt(max(1, int(L))) * sigma


def service_level_validation(
    dates: np.ndarray,
    series_ids: np.ndarray,
    y_true: np.ndarray,
    preds: Dict[str, np.ndarray],
    split_date: Any,
    lead_time_steps: int = 7,
    service_level: float = 0.95,
) -> List[Dict[str, Any]]:
    """
    Walidacja zapasu bezpieczeństwa: kalibracja na okresie < split_date, ocena na okresie >= split_date.
    Dla każdego modelu porównuje wzór normalny z kwantylem empirycznym pod kątem osiągniętego
    cyklicznego poziomu obsługi CSL = P(C <= SS) (cel: P), sumy zapasu po SKU i oczekiwanego niedoboru.
    Okna kalibracyjne kończą się przed split_date, okna oceny zaczynają się nie wcześniej niż split_date.
    """
    L = max(1, int(lead_time_steps))
    z = float(stats.norm.ppf(service_level))
    split = np.datetime64(pd.Timestamp(split_date))
    rows: List[Dict[str, Any]] = []
    y = np.asarray(y_true, dtype=float)
    for name, p in preds.items():
        e = y - np.asarray(p, dtype=float)
        c, d0, d1, codes, names = _lead_time_windows(dates, series_ids, e, L)
        if len(c) == 0:
            continue
        cal = d1 < split
        ev = d0 >= split
        if cal.sum() == 0 or ev.sum() == 0:
            continue
        # kalibracja: wzór normalny (σ dziennych błędów sprzed split) i kwantyl empiryczny
        dts = pd.to_datetime(pd.Series(dates)).to_numpy()
        df_all = pd.DataFrame({"sid": np.asarray(series_ids).astype(str), "e": e})
        sigma = df_all[dts < split].groupby("sid", observed=True)["e"].std(ddof=1).fillna(0.0)
        ss_norm = pd.Series(z * np.sqrt(L) * sigma.to_numpy(), index=sigma.index)
        ss_emp = _empirical_ss_by_series(c[cal], codes[cal], names, service_level)
        ss_emp = ss_emp.reindex(ss_norm.index)
        n_fallback = int(ss_emp.isna().sum())
        ss_emp = ss_emp.fillna(ss_norm)             # szeregi bez dość długiej kalibracji: wzór normalny
        sid_ev = names[codes[ev]]
        c_ev = c[ev]
        s_norm = ss_norm.reindex(sid_ev).to_numpy(dtype=float)
        s_emp = ss_emp.reindex(sid_ev).to_numpy(dtype=float)
        ok_mask = np.isfinite(s_norm) & np.isfinite(s_emp)
        c_ev, s_norm, s_emp = c_ev[ok_mask], s_norm[ok_mask], s_emp[ok_mask]
        if len(c_ev) == 0:
            continue
        rows.append({
            "model": name,
            "service_level_target": float(service_level),
            "lead_time_steps": L,
            "n_eval_windows": int(len(c_ev)),
            "n_series": int(len(ss_norm)),
            "n_series_fallback_normal": n_fallback,
            "csl_normal": float(np.mean(c_ev <= s_norm)),
            "csl_empirical": float(np.mean(c_ev <= s_emp)),
            "csl_gap_normal_pp": float((np.mean(c_ev <= s_norm) - service_level) * 100.0),
            "csl_gap_empirical_pp": float((np.mean(c_ev <= s_emp) - service_level) * 100.0),
            "ss_sku_sum_normal": float(ss_norm.sum()),
            "ss_sku_sum_empirical": float(ss_emp.sum()),
            "shortage_per_window_normal": float(np.mean(np.maximum(c_ev - s_norm, 0.0))),
            "shortage_per_window_empirical": float(np.mean(np.maximum(c_ev - s_emp, 0.0))),
        })
    return rows


def bullwhip_analysis(
    dates: np.ndarray,
    series_ids: np.ndarray,
    y_true: np.ndarray,
    preds: Dict[str, np.ndarray],
    lead_time_steps: int = 7,
    z: Optional[float] = None,
    calibration: Optional[Dict[str, pd.DataFrame]] = None,
    service_level: float = 0.95,
) -> Dict[str, Dict[str, Any]]:
    """
    Symulacja order-up-to (BWE, β%) oraz zapas bezpieczeństwa. SS: główna miara = empiryczny kwantyl
    błędu skumulowanego w czasie dostawy (kalibracja na `calibration[model]` — ramce z kolumnami d, sid, e
    z okresu przed oknem oceny; brak kalibracji = błędy okna ocenianego); wzór normalny tylko jako odniesienie.
    BWE nie zależy od poziomu SS (stała znosi się w różnicy S_t − S_{t−1}).
    """
    if z is None:
        z = float(stats.norm.ppf(service_level))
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

        # Zapas bezpieczeństwa na poziomie SKU (suma po szeregach):
        # (a) odniesienie — wzór normalny z·σ·sqrt(L); (b) główna miara — kwantyl empiryczny błędu w czasie dostawy
        ss_norm_s = _normal_ss_by_series(df, L, z)
        ss_sku_sum_normal = float(ss_norm_s.sum())
        cal_df = (calibration or {}).get(name)
        if cal_df is not None and len(cal_df) > 0:
            c_cal, _, _, cd_codes, cd_names = _lead_time_windows(
                cal_df["d"].to_numpy(), cal_df["sid"].to_numpy(), cal_df["e"].to_numpy(), L)
            ss_basis = "kalibracja_okna_kroczace"
        else:
            c_cal, _, _, cd_codes, cd_names = _lead_time_windows(
                df["d"].to_numpy(), df["sid"].to_numpy(), df["e"].to_numpy(), L)
            ss_basis = "okno_testowe"
        ss_emp_s = _empirical_ss_by_series(c_cal, cd_codes, cd_names, service_level).reindex(ss_norm_s.index)
        n_fb = int(ss_emp_s.isna().sum())
        ss_sku_sum = float(ss_emp_s.fillna(ss_norm_s).sum())

        daily = df.groupby("d")[["y", "p"]].sum().sort_index()
        D = daily["y"].to_numpy()
        F = daily["p"].to_numpy()
        n_days = int(len(D))
        extra_ss = {
            "safety_stock_sku_sum_normal": ss_sku_sum_normal, "ss_basis": ss_basis,
            "ss_method": "kwantyl_empiryczny", "ss_series_fallback_normal": n_fb,
            "service_level": float(service_level),
        }
        empty = {
            "bullwhip_ratio": nan, "bullwhip_pct": nan, "bullwhip_ratio_flat": nan,
            "safety_stock_aggregate": nan, "safety_stock_sku_sum": ss_sku_sum,
            "mean_order": nan, "n_days": n_days, **extra_ss,
        }
        if n_days < L + 3 or np.var(D, ddof=1) < 1e-12:
            out[name] = empty
            continue

        sigma_e = float(np.std(D - F, ddof=1))
        ss_normal = z * sigma_e * np.sqrt(L)
        # SS zagregowany: empiryczny kwantyl błędu skumulowanego szeregu zagregowanego (suma po SKU)
        if cal_df is not None and len(cal_df) > 0:
            agg_e = cal_df.groupby("d")["e"].sum().sort_index()
        else:
            agg_e = pd.Series(D - F, index=daily.index)
        c_agg, _, _, _, _ = _lead_time_windows(
            agg_e.index.to_numpy(), np.zeros(len(agg_e), dtype=int), agg_e.to_numpy(), L)
        if len(c_agg) >= MIN_CALIBRATION_WINDOWS:
            ss = float(max(0.0, np.quantile(c_agg, service_level, method="higher")))
        else:
            ss = float(ss_normal)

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
            "safety_stock_aggregate_normal": float(ss_normal),
            "safety_stock_sku_sum": ss_sku_sum,
            "mean_order": float(np.mean(orders)) if len(orders) else nan,
            "n_days": n_days,
            **extra_ss,
        }
    return out