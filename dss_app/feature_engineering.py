"""
Moduł Inżynierii Cech: przekształcenie surowych szeregów czasowych w macierz cech.

Wszystkie cechy zależne od zmiennej celu są liczone na szeregu przesuniętym o horyzont
prognozy h (shift >= h, domyślnie 28 dni), co gwarantuje brak wycieku informacji z przyszłości.

Grupy cech (odpowiadają grupom analizy ablacji):
- Opóźnienia (Lags)                : lag_h, lag_h+7, lag_h+14, ..., opcjonalnie lag roczny,
- Statystyki kroczące              : rolling_mean/std (7, 14, 28, 56), EWM, udział zer, czas od ostatniej sprzedaży,
- Dekompozycja trend/sezonowość    : przyczynowy indeks sezonowy dnia tygodnia, stosunek i wzrost trendu,
- Kalendarz i sezonowość           : dzień tygodnia, miesiąc, rok, kwartał, sinusoidy, święta ruchome (Wielkanoc),
                                     odległość od najbliższego święta,
- Zmienne egzogeniczne             : promocje, ceny (poziom, relacja do średniej, zmiana), SNAP, otwarcie sklepu, itp.
                                     (zmienne nieznane w przyszłości, np. cena ropy, wchodzą z opóźnieniem h)

Implementacja jest w pełni zwektoryzowana (sumy skumulowane na układzie płaskim), liczona
w blokach szeregów (chunking) pod budżet RAM i opcjonalnie równolegle w puli wątków (LPT).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .parallel import run_lpt_tasks
from .ts_ops import (
    group_bounds,
    grouped_ewm,
    grouped_rolling_moments,
    grouped_shift,
    grouped_steps_since,
)

LOGGER = logging.getLogger(__name__)

EXOG_WHITELIST: Tuple[str, ...] = (
    "promo_flag",
    "price",
    "is_open",
    "holiday",
    "snap_flag",
    "school_holiday",
    "dcoilwtico",
)

# Zmienne egzogeniczne, których wartość w dniu prognozowanego popytu NIE jest znana w chwili
# wystawienia prognozy (h kroków wcześniej), np. notowania cen ropy. Do macierzy cech trafia dla
# nich wartość sprzed h kroków (ostatnia znana), a nie z dnia prognozy. Pozostałe zmienne z listy
# (promocje, święta, ferie, SNAP, ceny sklepowe, otwarcie sklepu) są planowane z wyprzedzeniem
# i mogą być użyte z dnia prognozy.
EXOG_UNKNOWN_IN_FUTURE: Tuple[str, ...] = ("dcoilwtico",)

HIERARCHY_PASSTHROUGH: Dict[str, str] = {
    "group_primary": "group_primary",
    "group_secondary": "group_secondary",
    "store_id": "h_store",
    "store_nbr": "h_store",
    "Store": "h_store",
    "state_id": "h_state",
    "dept_id": "h_dept",
}

WINDOWS_DAYS: Tuple[int, ...] = (7, 14, 28, 56)
LAG_OFFSETS_DAYS: Tuple[int, ...] = (0, 7, 14, 21, 28)
YEARLY_LAG_DAYS = 364


@dataclass
class FeatureConfig:
    horizon_days: int
    step_days: int
    h_steps: int
    lag_steps: List[int]
    windows: List[int]
    short_w: int
    long_w: int
    ewm_span: int
    zero_w: int
    season_period: int  # dla indeksu sezonowego (kroki); 7 dla danych dziennych, 0 = wyłączony


# ----------------------------------------------------------------------
# POMOCNICZE: KROK CZASOWY, KONFIGURACJA OKIEN, KALENDARZ
# ----------------------------------------------------------------------


def detect_step_days(dates: np.ndarray, codes: np.ndarray) -> int:
    """Mediana odstępu między kolejnymi obserwacjami tego samego szeregu (w dniach)."""
    if len(dates) < 2:
        return 1
    d = dates.astype("datetime64[D]").astype(np.int64)
    same = codes[1:] == codes[:-1]
    diffs = (d[1:] - d[:-1])[same]
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return 1
    return int(max(1, np.median(diffs)))


def build_feature_config(
    horizon_days: int, step_days: int, max_series_len: int, compact: bool = False
) -> FeatureConfig:
    h_steps = max(1, int(round(horizon_days / max(1, step_days))))

    lag_steps = sorted(
        {h_steps + int(round(off / step_days)) for off in LAG_OFFSETS_DAYS}
    )
    yearly = int(round(YEARLY_LAG_DAYS / step_days))
    if (not compact) and max_series_len >= yearly + h_steps + 30 and yearly > max(lag_steps):
        lag_steps.append(yearly)

    max_w = max(2, max_series_len // 2)
    windows = sorted({max(2, int(round(w / step_days))) for w in WINDOWS_DAYS})
    windows = [w for w in windows if w <= max_w] or [max(2, min(7, max_w))]
    short_w = windows[0]
    target_long = max(2, int(round(28 / step_days)))
    long_w = min(windows, key=lambda w: abs(w - target_long))

    # lagi dłuższe niż długość szeregu są bezużyteczne
    lag_steps = [l for l in lag_steps if l < max_series_len] or [h_steps]

    return FeatureConfig(
        horizon_days=int(horizon_days),
        step_days=int(step_days),
        h_steps=h_steps,
        lag_steps=lag_steps,
        windows=windows,
        short_w=short_w,
        long_w=long_w,
        ewm_span=max(2, long_w),
        zero_w=max(2, long_w),
        season_period=7 if step_days == 1 else 0,
    )


def _easter_distance(dates: pd.DatetimeIndex) -> np.ndarray:
    """Liczba dni do najbliższej Wielkanocy (ujemna = po Wielkanocy); święto ruchome."""
    from dateutil.easter import easter

    years = range(int(dates.year.min()) - 1, int(dates.year.max()) + 2)
    easters = np.array([np.datetime64(easter(y)) for y in years], dtype="datetime64[D]")
    d = dates.to_numpy().astype("datetime64[D]")
    diff = (easters[None, :] - d[:, None]).astype(np.int64)
    pick = np.argmin(np.abs(diff), axis=1)
    return diff[np.arange(len(d)), pick]


def build_calendar_table(
    unique_dates: pd.DatetimeIndex, holiday_by_date: Optional[pd.Series] = None
) -> pd.DataFrame:
    """Cechy kalendarzowe liczone raz na unikalnych datach (oszczędność RAM i czasu)."""
    dt = pd.DatetimeIndex(unique_dates)
    cal = pd.DataFrame(index=dt)
    dow = dt.dayofweek.to_numpy()
    woy = dt.isocalendar().week.to_numpy().astype(np.int16)
    month = dt.month.to_numpy()

    cal["day_of_week"] = dow.astype(np.int8)
    cal["is_weekend"] = (dow >= 5).astype(np.int8)
    cal["day_of_month"] = dt.day.to_numpy().astype(np.int8)
    cal["week_of_year"] = woy.astype(np.int8)
    cal["month"] = month.astype(np.int8)
    cal["quarter"] = dt.quarter.to_numpy().astype(np.int8)
    cal["year"] = dt.year.to_numpy().astype(np.int16)
    cal["is_month_start"] = dt.is_month_start.astype(np.int8)
    cal["is_month_end"] = dt.is_month_end.astype(np.int8)
    cal["sin_week"] = np.sin(2.0 * np.pi * woy / 52.0).astype(np.float32)
    cal["cos_week"] = np.cos(2.0 * np.pi * woy / 52.0).astype(np.float32)
    cal["sin_month"] = np.sin(2.0 * np.pi * month / 12.0).astype(np.float32)
    cal["cos_month"] = np.cos(2.0 * np.pi * month / 12.0).astype(np.float32)

    # Święta ruchome: Wielkanoc
    d_easter = _easter_distance(dt)
    cal["days_to_easter"] = np.clip(d_easter, -30, 30).astype(np.int8)
    cal["easter_window"] = (np.abs(d_easter) <= 7).astype(np.int8)

    # Odległość od najbliższych świąt/wydarzeń z flagi `holiday` (jeśli dostępna)
    if holiday_by_date is not None and len(holiday_by_date) > 0:
        hol_days = pd.DatetimeIndex(holiday_by_date.index[holiday_by_date.to_numpy() > 0]).sort_values()
        if len(hol_days) > 0:
            d64 = dt.to_numpy().astype("datetime64[D]").astype(np.int64)
            h64 = hol_days.to_numpy().astype("datetime64[D]").astype(np.int64)
            pos = np.searchsorted(h64, d64, side="left")
            nxt = np.where(pos < len(h64), h64[np.minimum(pos, len(h64) - 1)] - d64, 30)
            prv_pos = np.searchsorted(h64, d64, side="right") - 1
            prv = np.where(prv_pos >= 0, d64 - h64[np.maximum(prv_pos, 0)], 30)
            cal["days_to_holiday"] = np.clip(nxt, 0, 30).astype(np.int8)
            cal["days_from_holiday"] = np.clip(prv, 0, 30).astype(np.int8)
    return cal




def _chunk_features(
    codes: np.ndarray,
    dates: np.ndarray,
    y: np.ndarray,
    exog: Dict[str, np.ndarray],
    cal_arrays: Dict[str, np.ndarray],
    cfg: FeatureConfig,
) -> Dict[str, np.ndarray]:
    starts, ends, row_start = group_bounds(codes)
    h = cfg.h_steps
    feats: Dict[str, np.ndarray] = {}

    y_sh = grouped_shift(y, row_start, h)

    # --- Opóźnienia (Lags): wszystkie >= h ---
    for lag in cfg.lag_steps:
        feats[f"lag_{lag}"] = y_sh if lag == h else grouped_shift(y, row_start, lag)

    # --- Statystyki kroczące na szeregu przesuniętym o h ---
    means: Dict[int, np.ndarray] = {}
    for w in cfg.windows:
        m, sd, _ = grouped_rolling_moments(y_sh, row_start, w)
        means[w] = m
        feats[f"rolling_mean_{w}"] = m
        if w >= 4 or w == cfg.windows[-1]:
            feats[f"rolling_std_{w}"] = sd

    zero_ind = np.where(np.isnan(y_sh), np.nan, (y_sh <= 0).astype(np.float32))
    zs, _, _ = grouped_rolling_moments(zero_ind, row_start, cfg.zero_w)
    feats[f"rolling_zero_share_{cfg.zero_w}"] = zs
    feats["rolling_since_sale"] = grouped_steps_since(np.nan_to_num(y_sh, nan=0.0) > 0, row_start)

    ewm = grouped_ewm(y_sh, starts, ends, 2.0 / (cfg.ewm_span + 1.0))
    feats[f"ewm_{cfg.ewm_span}"] = ewm

    # --- Dekompozycja trend / sezonowość (przyczynowa) ---
    short_m, long_m = means[cfg.short_w], means[cfg.long_w]
    feats["decomp_trend_ratio"] = ((short_m + 1e-3) / (long_m + 1e-3)).astype(np.float32)
    long_prev = grouped_shift(long_m, row_start, cfg.long_w)
    feats["decomp_trend_growth"] = np.clip(
        (long_m + 1e-3) / (long_prev + 1e-3) - 1.0, -5.0, 5.0
    ).astype(np.float32)

    if cfg.season_period == 7:
        dow_t = cal_arrays["day_of_week"].astype(np.int64)
        dow_src = (dow_t - h * cfg.step_days) % 7
        key = codes.astype(np.int64) * 7 + dow_src
        valid = ~np.isnan(y_sh)
        vals = np.where(valid, y_sh, 0.0).astype(np.float64)
        s_dow = pd.Series(vals).groupby(key).cumsum().to_numpy()
        c_dow = pd.Series(valid.astype(np.float64)).groupby(key).cumsum().to_numpy()
        s_all = pd.Series(vals).groupby(codes).cumsum().to_numpy()
        c_all = pd.Series(valid.astype(np.float64)).groupby(codes).cumsum().to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_dow = np.where(c_dow > 0, s_dow / np.maximum(c_dow, 1), np.nan)
            mean_all = np.where(c_all > 0, s_all / np.maximum(c_all, 1), np.nan)
            feats["decomp_seas_dow"] = ((mean_dow + 1e-3) / (mean_all + 1e-3)).astype(np.float32)

    # --- Zmienne egzogeniczne i interakcje ---
    for name, arr in exog.items():
        if name in EXOG_UNKNOWN_IN_FUTURE:
            # ostatnia wartość znana w chwili prognozy: z dnia t-h (brak wycieku z przyszłości)
            feats[name] = grouped_shift(arr, row_start, h)
        else:
            feats[name] = arr.astype(np.float32)

    if "price" in exog:
        price = exog["price"].astype(np.float32)
        pm, _, _ = grouped_rolling_moments(price, row_start, cfg.long_w)
        feats[f"price_ratio_{cfg.long_w}"] = ((price + 1e-3) / (pm + 1e-3)).astype(np.float32)
        wk = max(1, int(round(7 / cfg.step_days)))
        feats[f"price_change_{wk}"] = np.clip(
            (price + 1e-3) / (grouped_shift(price, row_start, wk) + 1e-3) - 1.0, -1.0, 5.0
        ).astype(np.float32)

    if "promo_flag" in exog:
        promo = exog["promo_flag"].astype(np.float32)
        feats["promo_x_weekend"] = (promo * cal_arrays["is_weekend"]).astype(np.float32)
        feats["promo_x_ewm"] = (promo * np.nan_to_num(ewm, nan=0.0)).astype(np.float32)

    # --- Kalendarz (mapowany z tabeli unikalnych dat) ---
    for name, arr in cal_arrays.items():
        feats[name] = arr

    return feats



def _regularize_grid(df: pd.DataFrame, step_days: int, max_expansion: float = 3.0) -> pd.DataFrame:
    """Uzupełnia brakujące dni (cel = 0, egzogeniczne ffill) tak, aby shift(h) liczył dni kalendarzowe."""
    if step_days != 1 or len(df) == 0:
        return df
    g = df.groupby("series_id", observed=True)["date"]
    spans = (g.max() - g.min()).dt.days + 1
    sizes = g.size()
    if int(spans.sum()) == int(sizes.sum()):
        return df
    if spans.sum() > max_expansion * sizes.sum():
        LOGGER.warning("Pominięto densyfikację siatki (zbyt rzadkie szeregi).")
        return df

    sids = spans.index.to_numpy()
    start = g.min().to_numpy()
    lens = spans.to_numpy().astype(np.int64)
    rep_sid = np.repeat(sids, lens)
    offs = np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens)
    rep_date = np.repeat(start, lens) + offs.astype("timedelta64[D]")
    grid = pd.DataFrame({"series_id": rep_sid, "date": rep_date})
    if isinstance(df["series_id"].dtype, pd.CategoricalDtype):
        grid["series_id"] = pd.Categorical(grid["series_id"], categories=df["series_id"].cat.categories)
    full = grid.merge(df, on=["series_id", "date"], how="left")
    full["target"] = full["target"].fillna(0.0)
    for col in full.columns:
        if col in ("series_id", "date", "target"):
            continue
        if col in ("promo_flag", "holiday", "is_open", "snap_flag", "school_holiday"):
            full[col] = full[col].fillna(0)
        else:
            full[col] = full.groupby("series_id", observed=True)[col].ffill().bfill()
    return full.sort_values(["series_id", "date"], kind="mergesort").reset_index(drop=True)


def build_unified_features(
    bundle: Any,
    n_workers: int = 1,
    ram_limit_gb: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
    compact: bool = False,
) -> pd.DataFrame:
    """
    Buduje pełną macierz cech z `bundle.df` (kolumny: date, series_id, target + opcjonalne).
    Zwraca DataFrame z kolumnami: date, series_id, target, kolumny hierarchii (h_*, group_*)
    oraz cechy numeryczne (float32/int8). Wiersze bez historii o długości h są odrzucane.
    """
    df = bundle.df
    if not {"date", "series_id", "target"}.issubset(df.columns):
        raise KeyError("Brak wymaganych kolumn: date, series_id, target.")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["series_id", "date"], kind="mergesort").reset_index(drop=True)

    codes_full, uniques = pd.factorize(df["series_id"].astype(str), sort=False)
    codes_full = codes_full.astype(np.int64)
    step_days = detect_step_days(df["date"].to_numpy(), codes_full)
    df = _regularize_grid(df, step_days)
    codes, uniques = pd.factorize(df["series_id"].astype(str), sort=False)
    codes = codes.astype(np.int64)

    sizes = np.bincount(codes)
    max_len = int(sizes.max()) if len(sizes) else 0
    cfg = build_feature_config(int(bundle.horizon), step_days, max_len, compact=compact)
    LOGGER.info(
        "Cechy: krok=%d dni, h=%d kroków, lagi=%s, okna=%s",
        cfg.step_days, cfg.h_steps, cfg.lag_steps, cfg.windows,
    )

    dates_all = df["date"].to_numpy()
    unique_dates = pd.DatetimeIndex(np.unique(dates_all))

    hol_by_date: Optional[pd.Series] = None
    if "holiday" in df.columns and pd.api.types.is_numeric_dtype(df["holiday"]):
        hol_by_date = df.groupby("date")["holiday"].max()
    cal_tab = build_calendar_table(unique_dates, hol_by_date)
    cal_idx = np.searchsorted(unique_dates.to_numpy(), dates_all)

    exog_cols = [c for c in EXOG_WHITELIST if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    exog_full: Dict[str, np.ndarray] = {
        c: df[c].to_numpy(dtype=np.float32) for c in exog_cols
    }
    y_full = pd.to_numeric(df["target"], errors="coerce").to_numpy(dtype=np.float32)

    passthrough: Dict[str, pd.Series] = {}
    for src, dst in HIERARCHY_PASSTHROUGH.items():
        if src in df.columns and dst not in passthrough:
            passthrough[dst] = df[src].astype(str).astype("category")

    # --- Podział na bloki szeregów (budżet RAM) ---
    n_feat_est = 36 + len(exog_cols) * 3
    bytes_per_row = n_feat_est * 4 + 8 * 8  # wynik + tablice robocze float64
    budget = (float(ram_limit_gb) if ram_limit_gb else 4.0) * (1024**3) * 0.12
    chunk_rows = int(np.clip(budget // max(bytes_per_row, 1), 50_000, 2_000_000))
    n_workers = max(1, int(n_workers))
    if n_workers > 1:
        chunk_rows = int(min(chunk_rows, max(50_000, len(df) // (n_workers * 2) + 1)))

    starts_all, ends_all, _ = group_bounds(codes)
    bounds: List[Tuple[int, int]] = []
    cur_start, cur_end = 0, 0
    for s, e in zip(starts_all, ends_all):
        if cur_end - cur_start >= chunk_rows and cur_end > cur_start:
            bounds.append((cur_start, cur_end))
            cur_start = int(s)
        cur_end = int(e)
    if cur_end > cur_start:
        bounds.append((cur_start, cur_end))
    if not bounds:
        bounds = [(0, len(df))]

    def work(task_id: str) -> pd.DataFrame:
        i = int(task_id)
        s, e = bounds[i]
        sl = slice(s, e)
        cal_arrays = {c: cal_tab[c].to_numpy()[cal_idx[sl]] for c in cal_tab.columns}
        feats = _chunk_features(
            codes[sl],
            dates_all[sl],
            y_full[sl],
            {k: v[sl] for k, v in exog_full.items()},
            cal_arrays,
            cfg,
        )
        out = pd.DataFrame(feats)
        out.insert(0, "target", y_full[sl])
        out.insert(0, "_orig", np.arange(s, e, dtype=np.int64))
        out.insert(0, "series_id", df["series_id"].iloc[sl].to_numpy())
        out.insert(0, "date", dates_all[sl])
        # usuwamy wiersze bez historii o długości h (brak lag_h)
        out = out.loc[~np.isnan(out[f"lag_{cfg.h_steps}"].to_numpy())]
        return out

    weights = [(str(i), float(e - s)) for i, (s, e) in enumerate(bounds)]
    results, _ = run_lpt_tasks(weights, work, n_workers, cancel_event)
    parts = [results[str(i)] for i in range(len(bounds))]
    feat_df = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0].reset_index(drop=True)
    del parts, results

    # Kolumny hierarchii/grup dopasowane po pozycji wiersza w oryginale
    keep_idx = feat_df.pop("_orig").to_numpy()
    for name, ser in passthrough.items():
        feat_df[name] = ser.iloc[keep_idx].to_numpy()
        feat_df[name] = feat_df[name].astype("category")
    for gp in ("group_primary", "group_secondary"):
        if gp in feat_df.columns:
            feat_df[f"{gp}_code"] = feat_df[gp].cat.codes.astype(np.int16)

    feat_df["series_id"] = feat_df["series_id"].astype(str).astype("category")
    return feat_df.reset_index(drop=True)