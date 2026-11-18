"""
Potok budowy macierzy cech (warstwa pośrednia między loaderem a silnikiem ML).

Zasady:
- cechy zależne od celu używają wyłącznie danych z przeszłości (shift >= horyzont h),
- w macierzy X istnieją tylko zmienne wynikające z faktycznych danych
  (brak promocji / ceny / grup = brak odpowiednich kolumn),
- dla krótkich szeregów stosowany jest tryb zwarty (mniejsze okna, brak lagu rocznego).
"""

from __future__ import annotations

import threading
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .datasets import DatasetBundle
from .feature_engineering import EXOG_WHITELIST, build_unified_features

CALENDAR_COLS = {
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "week_of_year",
    "month",
    "quarter",
    "year",
    "is_month_start",
    "is_month_end",
    "sin_week",
    "cos_week",
    "sin_month",
    "cos_month",
    "days_to_easter",
    "easter_window",
    "days_to_holiday",
    "days_from_holiday",
}


def effective_horizon(requested_h: int, max_len: int) -> int:
    """Horyzont efektywny: dla bardzo krótkich historii skracany (zachowanie zgodne z poprzednią wersją)."""
    if max_len < 60:
        return max(3, max_len // 4)
    if max_len < 90:
        return min(int(requested_h), 14)
    return int(requested_h)


def _sanitize_panel_for_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Odpowiednik `canonical.groupby(['series_id', 'date']).agg(...)`:
    1. Usuwa zduplikowane nazwy kolumn po operacjach merge / mapowaniu ról.
    2. Gdy para (`series_id`, `date`) nie jest unikalna (np. wyższy poziom hierarchii
       jak `StoreType` w Rossmann lub `cat_id` w M5), wykonuje agregację bottom-up
       (suma `target` w dniu t, średnia cech numerycznych).
    """
    clean_df = df.loc[:, ~df.columns.duplicated()].copy().reset_index(drop=True)

    if "series_id" in clean_df.columns and "date" in clean_df.columns:
        clean_df["date"] = pd.to_datetime(clean_df["date"], errors="coerce")
        clean_df = clean_df.dropna(subset=["date"]).reset_index(drop=True)

        if clean_df.duplicated(subset=["series_id", "date"]).any():
            agg_rules: Dict[str, str] = {}
            drop_unit_ids = {"store", "id", "item_id"}

            for col in clean_df.columns:
                if col in ("series_id", "date") or col.lower() in drop_unit_ids:
                    continue
                if col == "target":
                    agg_rules[col] = "sum"
                elif pd.api.types.is_numeric_dtype(clean_df[col]):
                    agg_rules[col] = "mean"
                else:
                    agg_rules[col] = "first"

            clean_df = (
                clean_df.groupby(["series_id", "date"], as_index=False, observed=True)
                .agg(agg_rules)
            )

        clean_df = clean_df.sort_values(["series_id", "date"], kind="mergesort").reset_index(drop=True)

    return clean_df


def detect_present_cols(df: pd.DataFrame) -> Set[str]:
    """Zbiór faktycznie obecnych zmiennych opcjonalnych (steruje budową macierzy X)."""
    present: Set[str] = {c for c in EXOG_WHITELIST if c in df.columns}
    for c in ("group_primary", "group_secondary"):
        if c in df.columns:
            present.add(c)
    present.add("calendar_dates")
    return present


def build_compact_features_fallback(
    bundle: DatasetBundle,
    present_cols: Set[str],
    n_workers: int = 1,
    ram_limit_gb: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
) -> pd.DataFrame:
    """
    Zwarty generator cech dla krótkich szeregów (< 60 obserwacji): mniejsze okna,
    brak lagu rocznego; te same, zgodne nazwy cech co w trybie pełnym.
    """
    df = _sanitize_panel_for_features(bundle.df)
    prev = bundle.df
    bundle.df = df
    try:
        return build_unified_features(
            bundle,
            n_workers=n_workers,
            ram_limit_gb=ram_limit_gb,
            cancel_event=cancel_event,
            compact=True,
        )
    finally:
        bundle.df = prev


def build_features_strict(
    bundle: DatasetBundle,
    max_len: int,
    n_workers: int = 1,
    ram_limit_gb: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[pd.DataFrame, Set[str]]:
    """
    Buduje macierz cech zachowując wyłącznie zmienne wynikające z faktycznych danych.
    Jeśli brakuje np. promocji, ceny lub statusu otwarcia, odpowiednie kolumny nie istnieją w X.
    Po wywołaniu `bundle.horizon` zawiera horyzont efektywny użyty przy budowie cech.
    """
    orig_bundle_df = bundle.df
    sanitized_df = _sanitize_panel_for_features(orig_bundle_df)
    bundle.df = sanitized_df

    try:
        present_cols: Set[str] = set(getattr(bundle, "_present_cols", set()))
        if not present_cols:
            present_cols = detect_present_cols(bundle.df)

        bundle.horizon = effective_horizon(int(bundle.horizon), int(max_len))
        compact = max_len < 90
        feat_df = build_unified_features(
            bundle,
            n_workers=n_workers,
            ram_limit_gb=ram_limit_gb,
            cancel_event=cancel_event,
            compact=compact,
        )
    finally:
        bundle.df = orig_bundle_df

    feat_df = feat_df.loc[:, ~feat_df.columns.duplicated()].copy()

    # Bezpiecznik: usunięcie kolumn, których zmienne źródłowe nie występują w danych
    cols_to_drop: List[str] = []
    for col in feat_df.columns:
        low = col.lower()
        if "promo_flag" not in present_cols and "promo" in low:
            cols_to_drop.append(col)
        elif "price" not in present_cols and "price" in low:
            cols_to_drop.append(col)
        elif "is_open" not in present_cols and "open" in low:
            cols_to_drop.append(col)
        elif "snap_flag" not in present_cols and "snap" in low:
            cols_to_drop.append(col)
        elif "calendar_dates" not in present_cols and col in CALENDAR_COLS:
            cols_to_drop.append(col)

    if cols_to_drop:
        feat_df = feat_df.drop(columns=list(dict.fromkeys(cols_to_drop)), errors="ignore")

    # Kolumny w pełni puste nie niosą informacji (np. lag roczny przy krótkiej historii)
    all_nan = [
        c
        for c in feat_df.columns
        if c not in ("date", "series_id", "target")
        and pd.api.types.is_float_dtype(feat_df[c])
        and feat_df[c].isna().all()
    ]
    if all_nan:
        feat_df = feat_df.drop(columns=all_nan)

    return feat_df, present_cols
