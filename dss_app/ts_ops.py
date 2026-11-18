"""
Zwektoryzowane operacje na szeregach czasowych w układzie „płaskim” (panel posortowany
po (series_id, date)). Zastępują wolne `groupby().rolling()` / `groupby().shift()`:
- przesunięcia i okna kroczące liczone w jednym przebiegu O(N) przez sumy skumulowane,
- granice szeregów respektowane tablicą `row_start` (brak przecieku między SKU),
- brak pętli po szeregach (poza EWM, które używa `scipy.signal.lfilter`).

Dzięki temu inżynieria cech dla milionów wierszy mieści się w budżecie RAM i czasu.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def group_bounds(codes: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zwraca (starts, ends, row_start) dla kodów szeregów ułożonych blokami."""
    n = len(codes)
    if n == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = codes[1:] != codes[:-1]
    starts = np.flatnonzero(change).astype(np.int64)
    ends = np.append(starts[1:], n).astype(np.int64)
    row_start = np.repeat(starts, ends - starts)
    return starts, ends, row_start


def grouped_shift(values: np.ndarray, row_start: np.ndarray, k: int) -> np.ndarray:
    """Przesunięcie o k kroków w obrębie szeregu (NaN dla wierszy bez historii)."""
    values = np.asarray(values)
    out = np.full(len(values), np.nan, dtype=np.float32)
    if k <= 0:
        return values.astype(np.float32, copy=True)
    idx = np.arange(len(values), dtype=np.int64) - k
    ok = idx >= row_start
    out[ok] = values[idx[ok]]
    return out


def grouped_rolling_moments(
    values: np.ndarray, row_start: np.ndarray, window: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(values)
    vals = np.asarray(values, dtype=np.float64)
    valid = ~np.isnan(vals)
    v = np.where(valid, vals, 0.0)

    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(v, out=cs[1:])
    cs2 = np.empty(n + 1, dtype=np.float64)
    cs2[0] = 0.0
    np.cumsum(v * v, out=cs2[1:])
    cc = np.empty(n + 1, dtype=np.float64)
    cc[0] = 0.0
    np.cumsum(valid, out=cc[1:])

    i = np.arange(n, dtype=np.int64)
    start = np.maximum(i - window + 1, row_start)
    s = cs[i + 1] - cs[start]
    s2 = cs2[i + 1] - cs2[start]
    c = cc[i + 1] - cc[start]

    c_safe = np.maximum(c, 1.0)
    mean = np.where(c > 0, s / c_safe, np.nan)
    var = np.where(c > 1, (s2 - s * s / c_safe) / np.maximum(c - 1.0, 1.0), np.nan)
    std = np.sqrt(np.maximum(var, 0.0))
    std = np.where(np.isnan(var), np.nan, std)
    return mean.astype(np.float32), std.astype(np.float32), c.astype(np.float32)


def grouped_steps_since(cond: np.ndarray, row_start: np.ndarray, cap: int = 365) -> np.ndarray:
    """Liczba kroków od ostatniego wiersza spełniającego `cond` w obrębie szeregu."""
    n = len(cond)
    idx = np.arange(n, dtype=np.int64)
    last = np.maximum.accumulate(np.where(cond, idx, -1))
    valid = last >= row_start
    since = np.where(valid, idx - last, float(cap))
    return np.minimum(since, cap).astype(np.float32)


def grouped_ewm(
    values: np.ndarray, starts: np.ndarray, ends: np.ndarray, alpha: float
) -> np.ndarray:
    """Wykładnicza średnia krocząca (adjust=False) per szereg; NaN przed pierwszą obserwacją."""
    from scipy.signal import lfilter

    out = np.full(len(values), np.nan, dtype=np.float32)
    a = float(np.clip(alpha, 1e-4, 1.0))
    for s, e in zip(starts, ends):
        v = values[s:e]
        ok = np.flatnonzero(~np.isnan(v))
        if len(ok) == 0:
            continue
        f = int(ok[0])
        x = v[f:].astype(np.float64)
        if np.isnan(x).any():
            idx = np.where(~np.isnan(x), np.arange(len(x)), 0)
            np.maximum.accumulate(idx, out=idx)
            x = x[idx]
        y, _ = lfilter([a], [1.0, -(1.0 - a)], x, zi=[(1.0 - a) * x[0]])
        out[s + f : e] = y.astype(np.float32)
    return out


def to_regular_order(
    series_codes: np.ndarray, timestamps: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Zwraca permutację porządkującą wiersze po (seria, data) oraz permutację odwrotną.
    Pozwala liczyć operacje szeregowe na danych posortowanych po dacie (układ silnika ML).
    """
    order = np.lexsort((timestamps, series_codes))
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return order, inverse
