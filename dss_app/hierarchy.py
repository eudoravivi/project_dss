"""
Ewaluacja hierarchiczna prognoz: poziom jednostkowy (SKU / SKU×sklep, „Level 12” w M5),
rozbicie ex-post na kategorie produktowe oraz agregacja bottom-up do wyższych poziomów
hierarchii (kategorie, sklepy, suma). Metryki: MAE, RMSE, WAPE (+ Bias).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def _metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "WAPE": np.nan, "Bias": np.nan}
    err = p - y
    denom = float(np.sum(np.abs(y)))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE": float(np.sum(np.abs(err)) / denom * 100.0) if denom > 1e-12 else np.nan,
        "Bias": float(np.mean(err)),
    }


def _aggregate_eval(
    rows: List[Dict], level: str, key: np.ndarray, dates: np.ndarray, y: np.ndarray,
    preds: Dict[str, np.ndarray], max_groups: int = 25,
) -> None:
    frame = pd.DataFrame({"g": key, "d": dates, "y": y})
    for m, p in preds.items():
        frame[m] = p
    agg = frame.groupby(["g", "d"], observed=True).sum(numeric_only=True).reset_index()
    volume = agg.groupby("g", observed=True)["y"].sum().sort_values(ascending=False)
    for g in list(volume.index[:max_groups]):
        sub = agg[agg["g"] == g]
        for m in preds:
            rows.append(
                {"level": level, "group": str(g), "model": m, "n": int(len(sub)),
                 **_metrics(sub["y"].to_numpy(), sub[m].to_numpy())}
            )


def evaluate_hierarchy(
    y_true: np.ndarray,
    preds: Dict[str, np.ndarray],
    dates: np.ndarray,
    categories: Optional[np.ndarray] = None,
    stores: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Zwraca tabelę (level, group, model, n, MAE, RMSE, WAPE, Bias)."""
    rows: List[Dict] = []
    y_true = np.asarray(y_true, dtype=float)
    dates = pd.to_datetime(dates).to_numpy()

    # 1) Poziom jednostkowy (wszystkie szeregi)
    for m, p in preds.items():
        rows.append(
            {"level": "Jednostkowy (SKU)", "group": "wszystkie", "model": m,
             "n": int(len(y_true)), **_metrics(y_true, p)}
        )

    # 2) Rozbicie ex-post na kategorie (prognozy jednostkowe, metryki w obrębie kategorii)
    if categories is not None and len(categories) == len(y_true):
        cats = np.asarray(categories).astype(str)
        for c in np.unique(cats):
            sel = cats == c
            for m, p in preds.items():
                rows.append(
                    {"level": "Kategoria (ex-post)", "group": str(c), "model": m,
                     "n": int(sel.sum()), **_metrics(y_true[sel], np.asarray(p)[sel])}
                )
        _aggregate_eval(rows, "Agregacja bottom-up: kategoria", cats, dates, y_true, preds)

    # 3) Agregacja bottom-up do sklepów
    if stores is not None and len(stores) == len(y_true):
        _aggregate_eval(
            rows, "Agregacja bottom-up: sklep", np.asarray(stores).astype(str), dates, y_true, preds
        )

    # 4) Suma całkowita
    _aggregate_eval(rows, "Agregacja bottom-up: suma", np.full(len(y_true), "SUMA"), dates, y_true, preds)
    return pd.DataFrame(rows)
