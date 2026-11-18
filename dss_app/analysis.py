"""
Analizy pomocnicze: dekompozycja STL szeregu zagregowanego oraz istotność cech modeli.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.seasonal import STL

    HAS_STL = True
except ImportError:  # pragma: no cover
    STL = None  # type: ignore
    HAS_STL = False


def stl_decompose_aggregate(
    timestamps: np.ndarray, y: np.ndarray, period: int = 7, max_points: int = 1100
) -> Optional[Dict[str, Any]]:
    """
    Dekompozycja STL (trend + sezonowość + reszta) dziennego szeregu zagregowanego (suma po SKU).
    Wywoływana WYŁĄCZNIE na danych treningowych (bez zbioru testowego) — służy do wizualizacji
    i diagnostyki (siła trendu F_T i sezonowości F_S wg Wang, Smith, Hyndman 2006).
    """
    if not HAS_STL or len(y) == 0:
        return None
    s = pd.Series(np.asarray(y, dtype=float), index=pd.to_datetime(timestamps)).groupby(level=0).sum()
    s = s.sort_index()
    if len(s) < 2:
        return None
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    if len(full) > 3 * len(s):  # dane nie-dzienne (np. tygodniowe) -> zachowaj oryginalną siatkę
        period = max(2, min(period, len(s) // 3))
        s_use = s
    else:
        s_use = s.reindex(full, fill_value=0.0)
    period = int(max(2, period))
    if len(s_use) < 2 * period + 2:
        return None
    if len(s_use) > max_points:
        s_use = s_use.iloc[-max_points:]

    res = STL(s_use, period=period, robust=True).fit()
    trend, seas, resid = res.trend.to_numpy(), res.seasonal.to_numpy(), res.resid.to_numpy()
    var_r = float(np.var(resid))
    ft = max(0.0, 1.0 - var_r / max(float(np.var(trend + resid)), 1e-12))
    fs = max(0.0, 1.0 - var_r / max(float(np.var(seas + resid)), 1e-12))
    return {
        "dates": s_use.index.to_numpy(),
        "observed": s_use.to_numpy(),
        "trend": trend,
        "seasonal": seas,
        "resid": resid,
        "period": period,
        "trend_strength": float(ft),
        "seasonal_strength": float(fs),
    }


def feature_importance_table(estimator: Any, feature_names: List[str]) -> Optional[pd.DataFrame]:
    """Znormalizowana istotność cech (gain / impurity) z dopasowanego estymatora drzewiastego."""
    imp = getattr(estimator, "feature_importances_", None)
    if imp is None:
        return None
    imp = np.asarray(imp, dtype=float)
    if len(imp) != len(feature_names):
        return None
    total = float(imp.sum())
    share = imp / total * 100.0 if total > 0 else imp
    return (
        pd.DataFrame({"feature": feature_names, "importance_pct": share})
        .sort_values("importance_pct", ascending=False)
        .reset_index(drop=True)
    )
