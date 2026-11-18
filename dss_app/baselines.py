"""
Modele referencyjne (baseline) — w pełni zwektoryzowane, liczone w tym samym protokole
h-kroków naprzód co modele ML (prognoza w punkcie t korzysta wyłącznie z obserwacji do t - h):

- Naive      : ŷ_t = y_{t-h}                  (dla h = 28: ŷ_t = y_{t-28}),
- MA7        : średnia krocząca 7-dniowa obserwacji kończąca się w t - h,
- SES        : proste wygładzanie wykładnicze (poziom z obserwacji do t - h),
               stała wygładzania wybierana z siatki na oknie treningowym.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .ts_ops import (
    group_bounds,
    grouped_ewm,
    grouped_rolling_moments,
    grouped_shift,
    to_regular_order,
)

SES_ALPHA_GRID: Tuple[float, ...] = (0.05, 0.1, 0.2, 0.35)


def _series_major_view(
    y_all: np.ndarray, timestamps: np.ndarray, series_ids: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    codes, _ = pd.factorize(np.asarray(series_ids).astype(str), sort=False)
    ts = pd.to_datetime(timestamps).to_numpy()
    order, inverse = to_regular_order(codes.astype(np.int64), ts)
    y_sorted = np.asarray(y_all, dtype=np.float32)[order]
    codes_sorted = codes[order].astype(np.int64)
    starts, ends, row_start = group_bounds(codes_sorted)
    return y_sorted, codes_sorted, row_start, order, inverse


def compute_baseline_predictions(
    y_all: np.ndarray,
    timestamps: np.ndarray,
    series_ids: np.ndarray,
    h_steps: int,
    step_days: int,
    kinds: Sequence[str],
    fit_mask: np.ndarray,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Zwraca {nazwa_modelu: {"pred": ŷ, "meta": ...}} w oryginalnym porządku wierszy.
    `fit_mask` wskazuje wiersze treningowe (dobór α dla SES i kwantyle reszt).
    """
    y_s, codes_s, row_start, order, inverse = _series_major_view(y_all, timestamps, series_ids)
    starts, ends, _ = group_bounds(codes_s)
    fit_sorted = np.asarray(fit_mask, dtype=bool)[order]
    out: Dict[str, Dict[str, np.ndarray]] = {}

    first_val = y_s[row_start]  # wartość pierwszej obserwacji szeregu (rezerwa przy braku historii)

    if "naive" in kinds:
        pred = grouped_shift(y_s, row_start, h_steps)
        pred = np.where(np.isnan(pred), first_val, pred)
        out["Naive (y[t-h])"] = {"pred": pred[inverse], "meta": {"h_steps": h_steps}}

    if "ma7" in kinds:
        w = max(1, int(round(7 / max(1, step_days))))
        y_sh = grouped_shift(y_s, row_start, h_steps)
        mean, _, _ = grouped_rolling_moments(y_sh, row_start, max(w, 2) if step_days == 1 else w)
        pred = np.where(np.isnan(mean), first_val, mean)
        out["Średnia krocząca (MA7)"] = {
            "pred": pred[inverse],
            "meta": {"window_steps": max(w, 2) if step_days == 1 else w, "h_steps": h_steps},
        }

    if "ses" in kinds:
        best_alpha, best_mse, best_level = SES_ALPHA_GRID[0], np.inf, None
        for alpha in SES_ALPHA_GRID:
            level = grouped_ewm(y_s, starts, ends, alpha)
            pred = grouped_shift(level, row_start, h_steps)
            pred = np.where(np.isnan(pred), first_val, pred)
            err = (y_s - pred)[fit_sorted]
            mse = float(np.mean(err**2)) if len(err) else np.inf
            if mse < best_mse:
                best_alpha, best_mse, best_level = alpha, mse, pred
        out["Wygładzanie wykładnicze (SES)"] = {
            "pred": np.asarray(best_level)[inverse],
            "meta": {"alpha": best_alpha, "h_steps": h_steps},
        }
    return out


def residual_interval(
    y_all: np.ndarray, pred_all: np.ndarray, fit_mask: np.ndarray, test_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Empiryczny przedział 95% z kwantyli reszt na oknie treningowym (rozkład nieparametryczny)."""
    resid = (np.asarray(y_all, dtype=float) - np.asarray(pred_all, dtype=float))[fit_mask]
    if len(resid) < 5:
        sigma = float(np.std(resid)) if len(resid) else 0.0
        q_lo, q_hi = -1.96 * sigma, 1.96 * sigma
    else:
        q_lo, q_hi = float(np.quantile(resid, 0.025)), float(np.quantile(resid, 0.975))
    p = np.asarray(pred_all, dtype=float)[test_mask]
    return np.maximum(0.0, p + q_lo), p + q_hi
