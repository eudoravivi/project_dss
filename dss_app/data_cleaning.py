"""
Moduł Data Cleaning & Imputation.

Odpowiada za:
1. Eliminację wartości odstających (outliers) w zmiennej celu:
   - metoda `iqr`   : górna granica Q3 + k·IQR liczona na dodatnich obserwacjach każdego szeregu,
   - metoda `zscore`: granica średnia + z·σ w skali log1p (rozkłady skośne popytu),
   - obserwacje są winsoryzowane (obcinane do granicy), a nie usuwane — zachowuje to ciągłość
     kalendarza dziennego potrzebną do poprawnych przesunięć `shift(h)`.
2. Matematyczną estymację brakujących danych:
   - `seasonal_ffill` (domyślnie, przyczynowa): wartość z poprzedniego okresu sezonowego,
     następnie ostatnia znana obserwacja (bez użycia przyszłości),
   - `ffill`, `zero`.
   Interpolacja liniowa (korzystająca z przyszłych wartości szeregu) została usunięta, aby
   deklaracja wyłącznie przyczynowej imputacji była prawdziwa; zgłoszenie `interpolate`
   jest zastępowane metodą `seasonal_ffill` (z ostrzeżeniem w logu).
   Zmienne egzogeniczne: ceny — propagacja wartości w obrębie szeregu; flagi — zero.

WAŻNE (brak przecieku informacji): progi odstających są estymowane wyłącznie na danych
historycznych (`date < fit_end`), a obserwacje zbioru testowego NIGDY nie są modyfikowane,
dzięki czemu metryki out-of-sample liczone są względem prawdziwej sprzedaży.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .ts_ops import group_bounds, grouped_shift

LOGGER = logging.getLogger(__name__)

PRICE_LIKE = ("price", "sell_price", "dcoilwtico")
FLAG_LIKE = (
    "promo_flag",
    "holiday",
    "is_open",
    "snap_flag",
    "school_holiday",
)


@dataclass
class CleaningConfig:
    outlier_method: str = "iqr"  # "none" | "iqr" | "zscore"
    iqr_k: float = 3.0
    z_thresh: float = 4.0
    imputation: str = "seasonal_ffill"  # "seasonal_ffill" | "ffill" | "zero" (wszystkie przyczynowe)
    season_steps: int = 7
    clip_negative: bool = True
    min_positive_obs: int = 8


def _ffill_grouped(values: np.ndarray, row_start: np.ndarray) -> np.ndarray:
    """Propagacja ostatniej znanej wartości w obrębie szeregu (bez przecieku między SKU)."""
    n = len(values)
    idx = np.arange(n, dtype=np.int64)
    last = np.maximum.accumulate(np.where(~np.isnan(values), idx, -1))
    ok = last >= row_start
    out = values.copy()
    fill_mask = np.isnan(out) & ok
    out[fill_mask] = values[last[fill_mask]]
    return out


def _impute_target(
    y: np.ndarray, row_start: np.ndarray, codes: np.ndarray, method: str, season: int
) -> Tuple[np.ndarray, int]:
    n_missing = int(np.isnan(y).sum())
    if n_missing == 0:
        return y, 0

    out = y.astype(np.float32, copy=True)
    if method == "interpolate":  # metoda nieprzyczynowa — usunięta
        logging.getLogger(__name__).warning(
            "Imputacja 'interpolate' korzysta z przyszłości szeregu i nie jest już wspierana — użyto 'seasonal_ffill'.")
        method = "seasonal_ffill"
    if method == "zero":
        out[np.isnan(out)] = 0.0
    elif method == "ffill":
        out = _ffill_grouped(out, row_start)
        out[np.isnan(out)] = 0.0
    else:  # seasonal_ffill (przyczynowa)
        seasonal = grouped_shift(out, row_start, max(1, season))
        miss = np.isnan(out)
        out[miss] = seasonal[miss]
        out = _ffill_grouped(out, row_start)
        out[np.isnan(out)] = 0.0
    return out, n_missing


def _outlier_upper_bounds(
    y: np.ndarray,
    codes: np.ndarray,
    hist_mask: np.ndarray,
    n_series: int,
    cfg: CleaningConfig,
) -> np.ndarray:
    """Górne progi per szereg liczone wyłącznie z historii (hist_mask) i dodatnich wartości."""
    bounds = np.full(n_series, np.inf, dtype=np.float64)
    pos = hist_mask & (y > 0)
    if not pos.any():
        return bounds

    frame = pd.DataFrame({"sid": codes[pos], "y": y[pos].astype(np.float64)})
    counts = frame.groupby("sid")["y"].size()

    if cfg.outlier_method == "iqr":
        q = frame.groupby("sid")["y"].quantile([0.25, 0.75]).unstack()
        q1, q3 = q[0.25], q[0.75]
        upper = q3 + cfg.iqr_k * (q3 - q1)
        # Szereg o stałej dodatniej wartości (IQR = 0): próg minimalny = 2·mediana
        median = frame.groupby("sid")["y"].median()
        upper = np.maximum(upper, 2.0 * median)
    else:  # zscore w skali log1p
        logv = np.log1p(frame["y"])
        g = logv.groupby(frame["sid"])
        upper = np.expm1(g.mean() + cfg.z_thresh * g.std(ddof=1).fillna(0.0))
        median = frame.groupby("sid")["y"].median()
        upper = np.maximum(upper, 2.0 * median)

    enough = counts[counts >= cfg.min_positive_obs].index
    bounds[enough.to_numpy()] = upper.reindex(enough).to_numpy()
    return bounds


def clean_panel(
    df: pd.DataFrame,
    fit_end: Optional[pd.Timestamp] = None,
    cfg: Optional[CleaningConfig] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Czyści panel (kolumny: date, series_id, target + opcjonalne egzogeniczne).
    `fit_end` — pierwsza data zbioru testowego; wiersze z `date >= fit_end` nie są zmieniane
    (poza imputacją braków), a progi odstających powstają tylko z `date < fit_end`.
    Zwraca (df_oczyszczony, raport).
    """
    cfg = cfg or CleaningConfig()
    report: Dict[str, Any] = {
        "outlier_method": cfg.outlier_method,
        "imputation_method": cfg.imputation,
        "n_rows": int(len(df)),
        "missing_target_imputed": 0,
        "negative_clipped": 0,
        "outliers_winsorized": 0,
        "outlier_share_pct": 0.0,
        "series_with_outliers": 0,
        "exog_filled": {},
        "fit_end": None if fit_end is None else str(pd.Timestamp(fit_end).date()),
    }
    if len(df) == 0 or "target" not in df.columns or "series_id" not in df.columns:
        return df, report

    df = df.copy()

    def _factorize(frame: pd.DataFrame):
        c, u = pd.factorize(frame["series_id"].astype(str), sort=False)
        return c.astype(np.int64), u

    codes, uniques = _factorize(df)
    d_int = pd.to_datetime(df["date"]).to_numpy().astype("int64")
    same = codes[1:] == codes[:-1]
    contiguous = (1 + int((~same).sum())) == len(uniques)
    if not (contiguous and bool(np.all(d_int[1:][same] >= d_int[:-1][same]))):
        df = df.sort_values(["series_id", "date"], kind="mergesort").reset_index(drop=True)
        codes, uniques = _factorize(df)
    _, _, row_start = group_bounds(codes)

    y = pd.to_numeric(df["target"], errors="coerce").to_numpy(dtype=np.float32, copy=True)

    y, n_missing = _impute_target(y, row_start, codes, cfg.imputation, cfg.season_steps)
    report["missing_target_imputed"] = n_missing

    if cfg.clip_negative:
        neg = y < 0
        report["negative_clipped"] = int(neg.sum())
        if neg.any():
            y[neg] = 0.0

    if cfg.outlier_method in ("iqr", "zscore"):
        dates = pd.to_datetime(df["date"]).to_numpy()
        hist_mask = (
            np.ones(len(df), dtype=bool)
            if fit_end is None
            else dates < np.datetime64(pd.Timestamp(fit_end))
        )
        bounds = _outlier_upper_bounds(y, codes, hist_mask, len(uniques), cfg)
        upper_row = bounds[codes]
        out_mask = hist_mask & (y > upper_row)
        n_out = int(out_mask.sum())
        if n_out:
            y[out_mask] = upper_row[out_mask].astype(np.float32)
            report["series_with_outliers"] = int(len(np.unique(codes[out_mask])))
        report["outliers_winsorized"] = n_out
        report["outlier_share_pct"] = float(n_out / max(1, int(hist_mask.sum())) * 100.0)

    df["target"] = y

    # Zmienne egzogeniczne: ceny -> propagacja w szeregu; flagi -> 0
    for col in df.columns:
        low = col.lower()
        if low in PRICE_LIKE and pd.api.types.is_numeric_dtype(df[col]):
            vals = df[col].to_numpy(dtype=np.float32, copy=True)
            n_nan = int(np.isnan(vals).sum())
            if n_nan:
                filled = _ffill_grouped(vals, row_start)
                if np.isnan(filled).any():  # braki na początku szeregu -> pierwsza znana cena
                    rev_codes = codes[::-1]
                    _, _, rs_rev = group_bounds(rev_codes)
                    filled = _ffill_grouped(filled[::-1].copy(), rs_rev)[::-1]
                df[col] = filled.astype(np.float32)
                report["exog_filled"][col] = n_nan
        elif low in FLAG_LIKE and pd.api.types.is_numeric_dtype(df[col]):
            n_nan = int(df[col].isna().sum())
            if n_nan:
                df[col] = df[col].fillna(0)
                report["exog_filled"][col] = n_nan

    LOGGER.info(
        "Czyszczenie danych: imputacja=%d, ujemne=%d, outliery=%d (%.3f%%).",
        report["missing_target_imputed"],
        report["negative_clipped"],
        report["outliers_winsorized"],
        report["outlier_share_pct"],
    )
    return df, report