from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .datasets import DatasetBundle

MAX_ROWS_HARD_CAP = 6_000_000

DENSIFY_ROW_CAP = 20_000_000

M5_CATEGORY_ROWS_THRESHOLD = 5_000_000

CSV_CHUNK_ROWS = 5_000_000

M5_MELT_CHUNK_ROWS = 1_500_000

FLAG_COLUMNS: Tuple[str, ...] = (
    "onpromotion",
    "promo",
    "Promo",
    "promo_flag",
    "holiday",
    "event_flag",
    "workday_flag",
    "local_holiday",
    "IsHoliday",
    "school_holiday",
    "snap_flag",
)

FAVORITA_DAY_OFF_TYPES = {"Holiday", "Transfer", "Additional", "Bridge"}

ExternalDatasetBundle = None


class MultiCSVDataLoader:

    DATE_CANDIDATES: Tuple[str, ...] = (
        "date",
        "Date",
        "DATE",
        "timestamp",
        "Timestamp",
        "ds",
        "order_date",
        "sales_date",
        "week_date",
    )

    TARGET_CANDIDATES: Tuple[str, ...] = (
        "target",
        "sales",
        "Sales",
        "unit_sales",
        "Weekly_Sales",
        "weekly_sales",
        "demand",
        "Demand",
        "qty",
        "quantity",
        "volume",
    )

    SERIES_CANDIDATES: Tuple[str, ...] = (
        "series_id",
        "sku",
        "SKU",
        "sku_id",
        "item_id",
        "item_nbr",
        "product_id",
        "id",
    )

    def __init__(
        self,
        file_paths: Optional[Sequence[Union[str, Path]]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.default_file_paths = [str(p) for p in file_paths] if file_paths else []
        self.logger = logger or logging.getLogger(__name__)

    def load(
        self, file_paths: Optional[Sequence[Union[str, Path]]] = None, **kwargs: Any
    ) -> DatasetBundle:
        return self.load_and_merge(file_paths=file_paths, **kwargs)

    def load_files(
        self, file_paths: Optional[Sequence[Union[str, Path]]] = None, **kwargs: Any
    ) -> DatasetBundle:
        return self.load_and_merge(file_paths=file_paths, **kwargs)

    def merge(
        self, file_paths: Optional[Sequence[Union[str, Path]]] = None, **kwargs: Any
    ) -> DatasetBundle:
        return self.load_and_merge(file_paths=file_paths, **kwargs)

    def run(
        self, file_paths: Optional[Sequence[Union[str, Path]]] = None, **kwargs: Any
    ) -> DatasetBundle:
        return self.load_and_merge(file_paths=file_paths, **kwargs)

    def load_and_merge(
        self,
        file_paths: Optional[Sequence[Union[str, Path]]] = None,
        dataset_label: str = "custom_csv",
        m_max_gb: float = 4.0,
        horizon: int = 14,
        densify_calendar: bool = True,
        random_state: int = 42,
        max_series: int = 0,
    ) -> DatasetBundle:
        paths = [str(p) for p in (file_paths or self.default_file_paths)]

        # max_series > 0: próba dokładnie max_series szeregów (losowanie warstwowane, ziarno random_state);
        # max_series <= 0: CAŁY zbiór, bez losowania i bez sufitu densyfikacji.
        self._densify_cap: Optional[int] = DENSIFY_ROW_CAP if int(max_series) > 0 else None
        self.logger.info(
            "Tryb wczytywania: %s.",
            f"próba {int(max_series)} szeregów (ziarno {int(random_state)})" if int(max_series) > 0
            else "cały zbiór (bez losowania szeregów)",
        )

        self._fav_national: Optional[pd.DataFrame] = None
        self._fav_local: List[Tuple[str, pd.DataFrame]] = []
        if not paths:
            raise ValueError("Nie wskazano żadnych plików CSV do wczytania.")

        for p in paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Nie znaleziono pliku CSV: {p}")

        classified = self._classify_csv_files(paths)
        main_path = classified["main"]
        aux_paths = classified["aux"]

        main_df, sampling_info = self._read_main_table_series_aware(
            path=main_path,
            m_max_gb=float(m_max_gb),
            random_state=random_state,
            max_series=int(max_series),
        )

        m5_day_cols = [c for c in main_df.columns if c.startswith("d_") and c[2:].isdigit()]
        if len(m5_day_cols) >= 14:
            main_df, m5_sampling_info = self._transform_m5_wide_to_long(
                main_df=main_df,
                day_cols=m5_day_cols,
                aux_paths=aux_paths,
                m_max_gb=float(m_max_gb),
                random_state=random_state,
                max_series=int(max_series),
            )
            if m5_sampling_info.get("sampled"):
                sampling_info = m5_sampling_info

        main_df = self._standardize_flags(main_df)
        main_df = self._coerce_flag_columns(main_df)

        date_col = self._detect_date_column(main_df)
        if date_col is None:
            raise ValueError(
                "Brak rozpoznawalnej kolumny daty w głównym pliku CSV "
                f"('{os.path.basename(main_path)}'). Wykryte kolumny: {list(main_df.columns)}. "
                "Wymagana jest kolumna daty (np. 'date', 'Date', 'timestamp')."
            )

        main_df[date_col] = pd.to_datetime(main_df[date_col], errors="coerce")
        invalid_dates = int(main_df[date_col].isna().sum())
        if invalid_dates > 0:
            self.logger.warning(
                "Usunięto %d wierszy z nieparsowalną datą w kolumnie '%s'.",
                invalid_dates,
                date_col,
            )
            main_df = main_df.dropna(subset=[date_col]).reset_index(drop=True)

        if main_df.empty:
            raise ValueError("Po walidacji dat zbiór danych jest pusty.")

        merged_df, domain_notes = self._merge_auxiliary_tables(
            main_df=main_df,
            main_date_col=date_col,
            aux_paths=aux_paths,
        )
        del main_df
        gc.collect()

        merged_df = merged_df.loc[:, ~merged_df.columns.duplicated()].copy()
        merged_df = self._coerce_flag_columns(merged_df)

        if "dcoilwtico" in merged_df.columns:
            merged_df["dcoilwtico"] = pd.to_numeric(merged_df["dcoilwtico"], errors="coerce")
            merged_df = merged_df.sort_values(date_col).reset_index(drop=True)
            merged_df["dcoilwtico"] = merged_df["dcoilwtico"].ffill().bfill()
        for price_col in ("price", "sell_price"):
            if price_col in merged_df.columns:
                merged_df[price_col] = pd.to_numeric(merged_df[price_col], errors="coerce")

        densification_info: Dict[str, Any] = {"applied": False, "added_zero_rows": 0}
        if densify_calendar:
            merged_df, densification_info = self._densify_daily_panel(
                df=merged_df,
                date_col=date_col,
            )

        series_col = self._detect_series_grouping_column(merged_df)
        sort_cols = (
            [date_col, series_col]
            if series_col and series_col in merged_df.columns
            else [date_col]
        )
        merged_df = merged_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

        merged_df = self._coerce_flag_columns(merged_df)

        merged_df = self._optimize_memory_footprint(
            df=merged_df,
            date_col=date_col,
            m_max_gb=float(m_max_gb),
        )

        metadata: Dict[str, Any] = {
            "dataset_label": dataset_label,
            "main_file": os.path.basename(main_path),
            "auxiliary_files": [os.path.basename(p) for p in aux_paths],
            "detected_date_col": date_col,
            "detected_target_col": self._detect_target_column(merged_df),
            "detected_series_col": series_col,
            "sampling": sampling_info,
            "densification": densification_info,
            "domain_notes": domain_notes,
            "n_rows": int(len(merged_df)),
            "n_cols": int(merged_df.shape[1]),
        }

        if ExternalDatasetBundle is not None:
            try:
                bundle = ExternalDatasetBundle(
                    name=dataset_label,
                    df=merged_df,
                    horizon=int(horizon),
                )
                setattr(bundle, "metadata", metadata)
                return bundle  # type: ignore
            except TypeError:
                pass

        return DatasetBundle(
            name=dataset_label,
            df=merged_df,
            horizon=int(horizon),
            metadata=metadata,
        )

    @staticmethod
    def _standardize_flags(df: pd.DataFrame) -> pd.DataFrame:
        if "StateHoliday" in df.columns:
            df["holiday"] = (df["StateHoliday"].astype(str).str.strip() != "0").astype(np.int8)
            df = df.drop(columns=["StateHoliday"])
        if "SchoolHoliday" in df.columns and "school_holiday" not in df.columns:
            df = df.rename(columns={"SchoolHoliday": "school_holiday"})
        return df

    @staticmethod
    def _to_binary_flag(s: pd.Series) -> pd.Series:
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(object)
        if pd.api.types.is_bool_dtype(s.dtype) or str(s.dtype) == "boolean":
            return s.fillna(False).astype(np.int8)
        if pd.api.types.is_numeric_dtype(s.dtype):
            out = s.fillna(0)
        else:
            txt = s.astype("string").str.strip().str.lower()
            mapped = txt.map({"true": 1, "false": 0, "t": 1, "f": 0,
                              "yes": 1, "no": 0, "y": 1, "n": 0})
            numeric = pd.to_numeric(txt, errors="coerce")
            out = mapped.astype("Float64").fillna(numeric.astype("Float64")).fillna(0)
            out = out.astype(np.float64)
        if float(out.max() if len(out) else 0) <= 127 and float(out.min() if len(out) else 0) >= -128:
            return out.astype(np.int8)
        return out.astype(np.int32)

    @classmethod
    def _coerce_flag_columns(cls, df: pd.DataFrame) -> pd.DataFrame:
        for col in FLAG_COLUMNS:
            if col in df.columns:
                df[col] = cls._to_binary_flag(df[col])
        return df

    @staticmethod
    def _optimize_memory_footprint(
        df: pd.DataFrame,
        date_col: str,
        m_max_gb: float = 4.0,
    ) -> pd.DataFrame:
        for col in df.columns:
            if col == date_col:
                continue
            s = df[col]
            if pd.api.types.is_float_dtype(s) and s.dtype != np.float32:
                df[col] = s.astype(np.float32)
            elif pd.api.types.is_integer_dtype(s) and s.dtype == np.int64:
                c_min = int(s.min()) if len(s) > 0 else 0
                c_max = int(s.max()) if len(s) > 0 else 0
                if -128 <= c_min and c_max <= 127:
                    df[col] = s.astype(np.int8)
                elif -2_147_483_648 <= c_min and c_max <= 2_147_483_647:
                    df[col] = s.astype(np.int32)
        return df


    def _classify_csv_files(self, paths: List[str]) -> Dict[str, Any]:
        if len(paths) == 1:
            return {"main": paths[0], "aux": []}

        scored: List[Tuple[int, int, str]] = []
        for p in paths:
            fname = os.path.basename(p).lower()
            try:
                header = list(pd.read_csv(p, nrows=5).columns)
            except Exception:
                header = []
            cols_low = {c.lower() for c in header}

            score = 0
            if any(t.lower() in cols_low for t in self.TARGET_CANDIDATES):
                score += 100
            if any(c.startswith("d_") and c[2:].isdigit() for c in cols_low):
                score += 100
            if "train" in fname or "sales" in fname or "demand" in fname:
                score += 40
            if any(
                k in fname
                for k in ("store", "oil", "holiday", "calendar", "item", "price", "transaction")
            ):
                score -= 50

            try:
                fsize = os.path.getsize(p)
            except OSError:
                fsize = 0
            scored.append((score, fsize, p))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return {"main": scored[0][2], "aux": [item[2] for item in scored[1:]]}

    def _read_csv_full(self, path: str, sample_df: pd.DataFrame) -> pd.DataFrame:
        """
        Wczytuje CAŁY plik CSV porcjami (CSV_CHUNK_ROWS wierszy), na bieżąco zmniejszając typy
        (int64 -> int32, float64 -> float32, kolumna daty -> datetime64), aby szczytowe zużycie
        pamięci nie przekraczało kilkukrotności rozmiaru wynikowej ramki. Wartości nie są zmieniane.
        """
        dtype: Dict[str, Any] = {}
        if "StateHoliday" in sample_df.columns:
            dtype["StateHoliday"] = str
        date_cols = [c for c in self.DATE_CANDIDATES if c in sample_df.columns][:1]
        parts: List[pd.DataFrame] = []
        for chunk in pd.read_csv(path, chunksize=CSV_CHUNK_ROWS, low_memory=False, dtype=dtype or None):
            for c in date_cols:
                chunk[c] = pd.to_datetime(chunk[c], errors="coerce")
            down: Dict[str, Any] = {}
            for col in chunk.columns:
                dt = chunk[col].dtype
                if dt == np.int64:
                    lo, hi = int(chunk[col].min()), int(chunk[col].max())
                    if -2_147_483_648 <= lo and hi <= 2_147_483_647:
                        down[col] = np.int32
                elif dt == np.float64:
                    down[col] = np.float32
            if down:
                chunk = chunk.astype(down)
            parts.append(chunk)
        df_full = pd.concat(parts, ignore_index=True)
        del parts
        gc.collect()
        if "StateHoliday" in df_full.columns:
            df_full["StateHoliday"] = df_full["StateHoliday"].astype(str)
        self.logger.info("Wczytano cały plik '%s': %d wierszy, %d kolumn.", os.path.basename(path), len(df_full), df_full.shape[1])
        return df_full

    def _read_main_table_series_aware(
        self,
        path: str,
        m_max_gb: float,
        random_state: int = 42,
        max_series: int = 0,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:

        file_bytes = os.path.getsize(path)
        sample_df = pd.read_csv(path, nrows=2000, low_memory=False)
        if sample_df.empty:
            raise ValueError(f"Plik CSV '{os.path.basename(path)}' jest pusty.")

        mem_sample = max(1, int(sample_df.memory_usage(deep=True).sum()))
        bytes_per_row = mem_sample / len(sample_df)
        sample_csv_bytes = max(1, len(sample_df.to_csv(index=False).encode("utf-8")))
        est_total_rows = int((file_bytes / sample_csv_bytes) * len(sample_df))

        budget_bytes = max(32 * (1024**2), m_max_gb * (1024**3) * 0.40)
        max_rows_allowed = max(5_000, int(budget_bytes / max(bytes_per_row, 24.0)))
        max_rows_allowed = min(max_rows_allowed, MAX_ROWS_HARD_CAP)

        # Tryb pełny (max_series <= 0) oraz szeroki format M5 (próbkowany dopiero w melt()):
        # wczytanie całego pliku, bez ograniczeń wierszy i bez losowania.
        is_m5_wide = any(c.startswith("d_") and c[2:].isdigit() for c in sample_df.columns)
        if int(max_series) <= 0 or is_m5_wide:
            df_full = self._read_csv_full(path, sample_df)
            return df_full, {
                "sampled": False,
                "strategy": "full_dataset",
                "rows_loaded": int(len(df_full)),
            }

        key_cols = self._detect_composite_series_cols(sample_df)
        rng = np.random.default_rng(random_state)

        series_counts: Dict[str, int] = {}
        for chunk in pd.read_csv(
            path,
            usecols=key_cols if key_cols else None,
            chunksize=250_000,
            low_memory=False,
        ):
            if key_cols:
                s_keys = self._build_series_key_series(chunk, key_cols)
                vc = s_keys.value_counts()
                for k, cnt in vc.items():
                    series_counts[str(k)] = series_counts.get(str(k), 0) + int(cnt)
            else:
                series_counts["SINGLE_SERIES"] = series_counts.get("SINGLE_SERIES", 0) + len(chunk)

        if not key_cols or len(series_counts) <= 1:
            total_rows = sum(series_counts.values())
            skip_rows = max(0, total_rows - max_rows_allowed)
            df_tail = (
                pd.read_csv(path, skiprows=range(1, skip_rows + 1), low_memory=False)
                if skip_rows > 0
                else pd.read_csv(path, low_memory=False)
            )
            return df_tail, {
                "sampled": True,
                "strategy": "recent_history_window",
                "rows_loaded": int(len(df_tail)),
                "estimated_total_rows": int(total_rows),
            }

        # Sztywny wymiar próby: min(N, liczba szeregów) pełnych szeregów, losowanie warstwowane
        # (alokacja proporcjonalna do liczności warstw; warstwa = pierwsza kolumna klucza,
        # np. sklep), deterministyczne ziarno random_state. Całe historie szeregów zostają nienaruszone.
        target_series = int(max_series)
        rng = np.random.default_rng(int(random_state))
        all_series = sorted(series_counts.keys())
        if len(all_series) <= target_series:
            selected_series = set(all_series)
        else:
            strata: Dict[str, List[str]] = {}
            for sid in all_series:
                strata.setdefault(sid.split("_", 1)[0] if len(key_cols) > 1 else "ALL", []).append(sid)
            total = len(all_series)
            quotas = {k: len(v) * target_series / total for k, v in strata.items()}
            take = {k: int(np.floor(q)) for k, q in quotas.items()}
            rest = target_series - sum(take.values())
            for k in sorted(quotas, key=lambda z: quotas[z] - take[z], reverse=True)[:rest]:
                take[k] += 1
            selected_series = set()
            for k, members in strata.items():
                n_k = min(take[k], len(members))
                if n_k > 0:
                    idx = rng.choice(len(members), size=n_k, replace=False)
                    selected_series.update(members[i] for i in idx)
        accumulated_rows = sum(series_counts[k] for k in selected_series)
        if accumulated_rows > max_rows_allowed:
            self.logger.warning(
                "Próba %d szeregów (%d wierszy) przekracza budżet RAM (%d wierszy); "
                "zwiększ limit M_max, aby zachować jednolity wymiar próby.",
                len(selected_series), accumulated_rows, max_rows_allowed,
            )

        kept_chunks: List[pd.DataFrame] = []
        for chunk in pd.read_csv(path, chunksize=250_000, low_memory=False):
            s_keys = self._build_series_key_series(chunk, key_cols)
            mask = s_keys.isin(selected_series)
            if mask.any():
                kept_chunks.append(chunk.loc[mask])

        df_sampled = pd.concat(kept_chunks, ignore_index=True) if kept_chunks else sample_df
        if "StateHoliday" in df_sampled.columns:
            df_sampled["StateHoliday"] = df_sampled["StateHoliday"].astype(str)
        self.logger.info(
            "Próbkowanie całych szeregów pod limitem RAM (%.2f GB): wybrano %d z %d szeregów (%d wierszy).",
            m_max_gb,
            len(selected_series),
            len(all_series),
            len(df_sampled),
        )
        return df_sampled, {
            "sampled": True,
            "strategy": "complete_series_sampling",
            "selected_series": len(selected_series),
            "total_series": len(all_series),
            "rows_loaded": int(len(df_sampled)),
        }


    def _merge_auxiliary_tables(
        self,
        main_df: pd.DataFrame,
        main_date_col: str,
        aux_paths: List[str],
    ) -> Tuple[pd.DataFrame, List[str]]:
        df = main_df.copy()
        notes: List[str] = []

        cols_low = {c.lower() for c in df.columns}
        if "onpromotion" in cols_low and "store_nbr" in cols_low:
            notes.append(
                "Zbiór Favorita: kolumna 'onpromotion' (mapowana na 'promo_flag') "
                "odzwierciedla liczbę produktów w promocji; zdarzenia/święta z 'holidays_events.csv' "
                "są agregowane do binarnych flag dziennych."
            )

        def _aux_priority(p: str) -> int:
            b = os.path.basename(p).lower()
            if "store" in b:
                return 0
            if "holiday" in b or "event" in b:
                return 2
            return 1

        aux_paths = sorted(aux_paths, key=_aux_priority)

        for aux_path in aux_paths:
            fname = os.path.basename(aux_path).lower()
            try:
                aux_df = pd.read_csv(aux_path, low_memory=False)
            except Exception as exc:
                self.logger.warning("Nie udało się wczytać pliku pomocniczego '%s': %s", fname, exc)
                continue

            if aux_df.empty:
                continue

            aux_cols_low = {c.lower(): c for c in aux_df.columns}

            if ("d" in aux_cols_low and "event_name_1" in aux_cols_low) or (
                "wm_yr_wk" in aux_cols_low and "sell_price" in aux_cols_low
            ):
                continue

            if "dcoilwtico" in aux_cols_low:
                oil_col = aux_cols_low["dcoilwtico"]
                aux_date = self._detect_date_column(aux_df)
                if aux_date:
                    aux_df[aux_date] = pd.to_datetime(aux_df[aux_date], errors="coerce")
                    aux_df = aux_df.dropna(subset=[aux_date]).sort_values(aux_date)
                    full_cal = pd.date_range(
                        min(df[main_date_col].min(), aux_df[aux_date].min()),
                        max(df[main_date_col].max(), aux_df[aux_date].max()),
                        freq="D",
                    )
                    oil_series = (
                        aux_df.groupby(aux_date)[oil_col]
                        .mean()
                        .reindex(full_cal)
                        .ffill()
                        .bfill()
                    )
                    oil_clean = pd.DataFrame(
                        {main_date_col: full_cal, "dcoilwtico": oil_series.values}
                    )
                    df = df.merge(oil_clean, on=main_date_col, how="left")
                    notes.append(
                        "W zbiorze Favorita kolumna 'dcoilwtico' (oraz mapowana 'price') oznacza "
                        "dzienną cenę ropy naftowej WTI [USD/baryłkę], a nie cenę detaliczną SKU; "
                        "weekendowe luki notowań uzupełniono metodą ffill/bfill."
                    )
                continue

            if "holiday" in fname or "event" in fname or "calendar" in fname:
                aux_date = self._detect_date_column(aux_df)
                if aux_date:
                    aux_df[aux_date] = pd.to_datetime(aux_df[aux_date], errors="coerce")
                    aux_df = aux_df.dropna(subset=[aux_date])
                    if {"type", "locale", "locale_name"}.issubset(aux_cols_low):
                        df = self._merge_favorita_holidays(df, main_date_col, aux_df, aux_date, aux_cols_low)
                        notes.append(
                            "Favorita: 'holiday' = krajowy dzień wolny (Holiday/Transfer/Additional/Bridge, "
                            "bez przeniesionych), 'event_flag' = wydarzenie handlowe (Event), "
                            "'workday_flag' = dzień odrobkowy (Work Day), 'local_holiday' = święto "
                            "regionalne/lokalne dopasowane do stanu/miasta sklepu."
                        )
                        continue

                    if "transferred" in aux_cols_low:
                        tr_col = aux_cols_low["transferred"]
                        aux_df = aux_df[aux_df[tr_col].astype(str).str.lower() != "true"]

                    hol_dates = pd.DataFrame(
                        {
                            main_date_col: aux_df[aux_date].unique(),
                            "holiday": 1,
                        }
                    )
                    if "holiday" in df.columns:
                        df = df.drop(columns=["holiday"])
                    df = df.merge(hol_dates, on=main_date_col, how="left")
                    df["holiday"] = df["holiday"].fillna(0).astype(np.int8)
                continue

            # 3. Tabela transakcji dziennych per sklep (`transactions.csv`)
            if "transactions" in aux_cols_low:
                aux_date = self._detect_date_column(aux_df)
                shared_store = [
                    c
                    for c in ("store_nbr", "Store", "store_id")
                    if c in df.columns and c in aux_df.columns
                ]
                if aux_date and shared_store:
                    st_col = shared_store[0]
                    aux_df[aux_date] = pd.to_datetime(aux_df[aux_date], errors="coerce")
                    tx_agg = (
                        aux_df.groupby([st_col, aux_date], as_index=False)[
                            aux_cols_low["transactions"]
                        ]
                        .sum()
                        .rename(columns={aux_date: main_date_col})
                    )
                    df = df.merge(tx_agg, on=[st_col, main_date_col], how="left")
                continue

            join_keys = [
                k
                for k in ("store_nbr", "Store", "store_id", "item_nbr", "item_id", "sku")
                if k in df.columns and k in aux_df.columns
            ]
            if join_keys:
                aux_dedup = aux_df.drop_duplicates(subset=join_keys).copy()
                new_cols = [c for c in aux_dedup.columns if c not in df.columns or c in join_keys]
                if len(new_cols) > len(join_keys):
                    df = df.merge(aux_dedup[new_cols], on=join_keys, how="left")

        return df, notes

    def _merge_favorita_holidays(
        self,
        df: pd.DataFrame,
        main_date_col: str,
        hol: pd.DataFrame,
        hol_date: str,
        cols_low: Dict[str, str],
    ) -> pd.DataFrame:
        c_type, c_loc, c_name = cols_low["type"], cols_low["locale"], cols_low["locale_name"]
        transferred = (
            hol[cols_low["transferred"]].astype(str).str.lower().eq("true")
            if "transferred" in cols_low
            else pd.Series(False, index=hol.index)
        )
        h = pd.DataFrame(
            {
                "__date": hol[hol_date],
                "__loc": hol[c_loc].astype(str),
                "__name": hol[c_name].astype(str),
                "__off": (hol[c_type].isin(FAVORITA_DAY_OFF_TYPES) & ~transferred).astype(np.int8),
                "__event": hol[c_type].eq("Event").astype(np.int8),
                "__work": hol[c_type].eq("Work Day").astype(np.int8),
            }
        )

        for c in ("holiday", "event_flag", "workday_flag", "local_holiday"):
            if c in df.columns:
                df = df.drop(columns=[c])

        nat = (
            h[h["__loc"] == "National"]
            .groupby("__date")[["__off", "__event", "__work"]]
            .max()
            .rename(columns={"__off": "holiday", "__event": "event_flag", "__work": "workday_flag"})
        )
        nat.index.name = main_date_col
        self._fav_national = nat.reset_index()
        df = df.merge(self._fav_national, on=main_date_col, how="left")

        local_parts: List[Tuple[str, pd.DataFrame]] = []
        for locale, store_col in (("Regional", "state"), ("Local", "city")):
            if store_col in df.columns:
                part = (
                    h[(h["__loc"] == locale) & (h["__off"] == 1)][["__date", "__name"]]
                    .drop_duplicates()
                    .rename(columns={"__date": main_date_col, "__name": store_col})
                )
                part[store_col] = part[store_col].astype(str)
                part["local_holiday"] = np.int8(1)
                local_parts.append((store_col, part))
        self._fav_local = local_parts
        df = self._apply_local_holidays(df, main_date_col)

        for c in ("holiday", "event_flag", "workday_flag", "local_holiday"):
            if c in df.columns:
                df[c] = df[c].fillna(0).astype(np.int8)
        return df

    def _apply_local_holidays(self, df: pd.DataFrame, date_col: str) -> pd.DataFrame:
        if not self._fav_local:
            return df
        df["local_holiday"] = np.int8(0)
        for store_col, part in self._fav_local:
            if store_col not in df.columns:
                continue
            hit = pd.MultiIndex.from_arrays([df[date_col], df[store_col].astype(str)]).isin(
                pd.MultiIndex.from_arrays([part.iloc[:, 0], part[store_col]])
            )
            df.loc[hit, "local_holiday"] = 1
        return df

    def _transform_m5_wide_to_long(
        self,
        main_df: pd.DataFrame,
        day_cols: List[str],
        aux_paths: List[str],
        m_max_gb: float = 4.0,
        random_state: int = 42,
        max_series: int = 0,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        total_series = int(len(main_df))
        sampling_meta: Dict[str, Any] = {
            "sampled": False,
            "strategy": "full_m5_wide",
            "total_series": total_series,
        }

        # Konwersja int64 -> int32 jednym wywołaniem (kolumna po kolumnie fragmentowała ramkę
        # o ~1900 kolumnach dni, co powodowało PerformanceWarning przy dodawaniu `series_id`).
        int64_day_cols = {c: np.int32 for c in day_cols if main_df[c].dtype == np.int64}
        if int64_day_cols:
            main_df = main_df.astype(int64_day_cols)
        main_df = main_df.copy()  # konsolidacja bloków pamięci (defragmentacja ramki)

        random_state = int(random_state)
        # max_series <= 0 => cały zbiór (bez losowania); > 0 => dokładnie tyle szeregów
        target_series = int(max_series) if int(max_series) > 0 else total_series
        if total_series > target_series:
            rng = np.random.default_rng(random_state)
            strata_cols = [c for c in ("cat_id", "state_id") if c in main_df.columns]
            if strata_cols:
                grouped = main_df.groupby(strata_cols, observed=True)
                sizes = grouped.size()
                raw_q = sizes / sizes.sum() * target_series
                quota = np.floor(raw_q).astype(int)
                # metoda największych reszt: suma kwot = dokładnie target_series
                for key_ in (raw_q - quota).sort_values(ascending=False).index[: int(target_series - quota.sum())]:
                    quota.loc[key_] += 1
                sampled_parts: List[pd.DataFrame] = []
                for key, grp in grouped:
                    take = int(min(len(grp), max(1, quota.loc[key])))
                    chosen_idx = rng.choice(grp.index.to_numpy(), size=take, replace=False)
                    sampled_parts.append(main_df.loc[chosen_idx])
                main_df = pd.concat(sampled_parts, axis=0).reset_index(drop=True)
            else:
                chosen_idx = rng.choice(
                    main_df.index.to_numpy(), size=target_series, replace=False
                )
                main_df = main_df.loc[chosen_idx].reset_index(drop=True)

            sampling_meta = {
                "sampled": True,
                "strategy": "stratified_m5_series_sampling",
                "selected_series": int(len(main_df)),
                "total_series": total_series,
                "seed": int(random_state),
            }
            self.logger.info(
                "Walmart M5: deterministyczne próbkowanie stratyfikowane przed melt() -> %d z %d szeregów (seed=%d).",
                len(main_df),
                total_series,
                random_state,
            )

        if "item_id" in main_df.columns and "store_id" in main_df.columns:
            main_df["series_id"] = (
                main_df["item_id"].astype(str) + "_" + main_df["store_id"].astype(str)
            )
        selected_pairs = (
            main_df[["item_id", "store_id"]].drop_duplicates()
            if {"item_id", "store_id"}.issubset(main_df.columns)
            else None
        )

        id_vars = [c for c in main_df.columns if c not in day_cols]
        n_series = int(len(main_df))
        n_days = int(len(day_cols))

        cat_dtypes: Dict[str, Any] = {}
        if n_series * n_days > M5_CATEGORY_ROWS_THRESHOLD:
            for c in id_vars:
                if not pd.api.types.is_numeric_dtype(main_df[c].dtype):
                    main_df[c] = main_df[c].astype("category")
                    cat_dtypes[c] = main_df[c].dtype

        cal_df = None
        price_path = None
        for p in aux_paths:
            bname = os.path.basename(p).lower()
            if "calendar" in bname:
                cal_df = pd.read_csv(p, low_memory=False)
            elif "price" in bname:
                price_path = p
        if cal_df is None or "d" not in cal_df.columns or "date" not in cal_df.columns:
            raise ValueError(
                "Wykryto szeroki format Walmart M5 (kolumny d_1, d_2, ...), ale nie dołączono pliku "
                "'calendar.csv' z mapowaniem dni na rzeczywiste daty."
            )
        keep_cal = [
            c
            for c in ("d", "date", "wm_yr_wk", "event_name_1", "snap_CA", "snap_TX", "snap_WI")
            if c in cal_df.columns
        ]

        prices = None
        if price_path is not None and selected_pairs is not None and "wm_yr_wk" in cal_df.columns:
            item_set = set(selected_pairs["item_id"].astype(str))
            store_set = set(selected_pairs["store_id"].astype(str))
            kept: List[pd.DataFrame] = []
            for chunk in pd.read_csv(price_path, chunksize=1_000_000, low_memory=False):
                m = chunk["item_id"].astype(str).isin(item_set) & chunk["store_id"].astype(str).isin(store_set)
                if m.any():
                    kept.append(chunk.loc[m])
            if kept:
                prices = pd.concat(kept, ignore_index=True)
                prices["sell_price"] = prices["sell_price"].astype(np.float32)
                prices = prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]]
                prices["store_id"] = prices["store_id"].astype(str)
                prices["item_id"] = prices["item_id"].astype(str)
            del kept

        rows_per_chunk = max(1, int(M5_MELT_CHUNK_ROWS // max(1, n_days)))
        parts: List[pd.DataFrame] = []
        for start in range(0, n_series, rows_per_chunk):
            sub = main_df.iloc[start : start + rows_per_chunk]
            part = sub.melt(
                id_vars=id_vars,
                value_vars=day_cols,
                var_name="d",
                value_name="sales",
            )
            part["sales"] = part["sales"].astype(np.float32)
            part = part.merge(cal_df[keep_cal], on="d", how="left")
            if "event_name_1" in part.columns:
                part["holiday"] = part["event_name_1"].notna().astype(np.int8)
                part = part.drop(columns=["event_name_1"])

            snap_cols = [c for c in ("snap_CA", "snap_TX", "snap_WI") if c in part.columns]
            if snap_cols and "state_id" in part.columns:
                snap = np.zeros(len(part), dtype=np.int8)
                state_txt = part["state_id"].astype(str)
                for sc in snap_cols:
                    st = sc.split("_")[1]
                    m = (state_txt == st).to_numpy()
                    snap[m] = part.loc[m, sc].fillna(0).to_numpy(dtype=np.int8)
                part["snap_flag"] = snap
                del state_txt
            part = part.drop(columns=snap_cols + ["d"])

            if prices is not None and "wm_yr_wk" in part.columns:
                keys = part[["store_id", "item_id"]].astype(str)
                tmp = pd.DataFrame(
                    {
                        "store_id": keys["store_id"].to_numpy(),
                        "item_id": keys["item_id"].to_numpy(),
                        "wm_yr_wk": part["wm_yr_wk"].to_numpy(),
                    }
                ).merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
                part["sell_price"] = tmp["sell_price"].to_numpy(dtype=np.float32)
                del tmp, keys
            if "wm_yr_wk" in part.columns:
                part = part.drop(columns=["wm_yr_wk"])
            for c, dt in cat_dtypes.items():
                if c in part.columns:
                    part[c] = part[c].astype(dt)
            parts.append(part)

        del main_df
        gc.collect()
        long_df = pd.concat(parts, ignore_index=True)
        del parts
        gc.collect()

        sampling_meta["rows_loaded"] = int(len(long_df))
        return long_df, sampling_meta

    def _densify_daily_panel(
        self,
        df: pd.DataFrame,
        date_col: str,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        target_col = self._detect_target_column(df)
        if target_col is None:
            return df, {"applied": False, "reason": "no_target_column", "added_zero_rows": 0}

        key_cols = self._detect_composite_series_cols(df)
        if not key_cols:
            temp_key = "__tmp_series__"
            df = df.copy()
            df[temp_key] = "SERIES_1"
            key_cols = [temp_key]
            drop_temp = True
        else:
            drop_temp = False

        unique_dates = pd.Series(df[date_col].dropna().unique()).sort_values()
        diffs = unique_dates.diff().dt.days.dropna()
        if diffs.empty or float(diffs.median()) > 2.0:
            if drop_temp:
                df = df.drop(columns=["__tmp_series__"])
            return df, {"applied": False, "reason": "non_daily_frequency", "added_zero_rows": 0}

        original_len = len(df)
        densified_parts: List[pd.DataFrame] = []

        fav_national = getattr(self, "_fav_national", None)
        fav_local = getattr(self, "_fav_local", [])
        fav_nat_cols = (
            [c for c in fav_national.columns if c != date_col and c in df.columns]
            if fav_national is not None and date_col in fav_national.columns
            else []
        )
        fav_local_cols = ["local_holiday"] if fav_local and "local_holiday" in df.columns else []
        date_level_cols = [
            c for c in ("holiday", "event_flag", "workday_flag", "dcoilwtico", "snap_flag_global")
            if c in df.columns and c not in key_cols and c not in fav_nat_cols
        ]
        store_col = next((c for c in ("store_nbr", "Store", "store_id") if c in df.columns), None)
        store_date_cols = [
            c for c in ("local_holiday", "transactions")
            if c in df.columns and store_col is not None and c not in key_cols
            and c not in fav_local_cols
        ]
        date_lookup = (
            df[[date_col] + date_level_cols].drop_duplicates(subset=[date_col])
            if date_level_cols else None
        )
        store_date_lookup = (
            df[[date_col, store_col] + store_date_cols].drop_duplicates(subset=[date_col, store_col])
            if store_date_cols else None
        )
        calendar_cols = (
            set(date_level_cols) | set(store_date_cols) | set(fav_nat_cols) | set(fav_local_cols)
        )

        continuous_cols = [
            c for c in ("price", "sell_price") if c in df.columns and c not in calendar_cols
        ]
        zero_fill_cols = [
            c
            for c in ("promo", "promo_flag", "onpromotion", "IsHoliday", "Promo")
            if c in df.columns and c not in calendar_cols
        ]
        static_cols = [
            c
            for c in df.columns
            if c not in key_cols
            and c != date_col
            and c != target_col
            and c not in continuous_cols
            and c not in zero_fill_cols
            and c not in calendar_cols
        ]

        spans = df.groupby(key_cols, observed=True)[date_col].agg(["min", "max"])
        projected_rows = int(((spans["max"] - spans["min"]).dt.days + 1).sum())
        densify_cap = getattr(self, "_densify_cap", DENSIFY_ROW_CAP)
        allow_sparse = densify_cap is None or projected_rows <= densify_cap
        if not allow_sparse:
            self.logger.warning(
                "Densyfikacja: prognozowana liczba wierszy %d > limit %d — szeregi bardzo "
                "sporadyczne (< 20%% dni ze sprzedażą) pozostaną bez uzupełnienia zerami. "
                "Zmniejsz liczbę szeregów (max_series) lub limit RAM.",
                projected_rows,
                densify_cap,
            )
        skipped_sparse = 0

        for keys, grp in df.groupby(key_cols, observed=True):
            grp_sorted = (
                grp.drop(columns=list(calendar_cols))
                .sort_values(date_col)
                .drop_duplicates(subset=[date_col], keep="last")
            )
            d_min, d_max = grp_sorted[date_col].min(), grp_sorted[date_col].max()
            full_idx = pd.date_range(d_min, d_max, freq="D")

            if len(full_idx) == len(grp_sorted):
                densified_parts.append(grp_sorted)
                continue
            if not allow_sparse and len(full_idx) > len(grp_sorted) * 5:
                skipped_sparse += 1
                densified_parts.append(grp_sorted)
                continue

            reindexed = grp_sorted.set_index(date_col).reindex(full_idx)
            reindexed.index.name = date_col
            reindexed = reindexed.reset_index()

            if not isinstance(keys, tuple):
                keys = (keys,)
            for k_name, k_val in zip(key_cols, keys):
                reindexed[k_name] = k_val

            reindexed[target_col] = pd.to_numeric(reindexed[target_col], errors="coerce").fillna(0.0)

            for c_col in continuous_cols:
                reindexed[c_col] = pd.to_numeric(reindexed[c_col], errors="coerce").ffill().bfill()

            for z_col in zero_fill_cols:
                reindexed[z_col] = self._to_binary_flag(reindexed[z_col])

            for s_col in static_cols:
                reindexed[s_col] = reindexed[s_col].ffill().bfill()

            densified_parts.append(reindexed)

        out_df = pd.concat(densified_parts, ignore_index=True)
        del densified_parts
        gc.collect()

        if date_lookup is not None:
            out_df = out_df.merge(date_lookup, on=date_col, how="left")
            if "dcoilwtico" in out_df.columns:
                out_df = out_df.sort_values(date_col, kind="mergesort")
                out_df["dcoilwtico"] = out_df["dcoilwtico"].ffill().bfill()
        if fav_nat_cols:
            out_df = out_df.merge(fav_national[[date_col] + fav_nat_cols], on=date_col, how="left")
        if fav_local_cols:
            out_df = self._apply_local_holidays(out_df, date_col)
        if store_date_lookup is not None:
            out_df = out_df.merge(store_date_lookup, on=[date_col, store_col], how="left")
            if "transactions" in out_df.columns:
                out_df["transactions"] = pd.to_numeric(out_df["transactions"], errors="coerce").fillna(0)
        for c in ("holiday", "event_flag", "workday_flag", "local_holiday"):
            if c in out_df.columns:
                out_df[c] = out_df[c].fillna(0).astype(np.int8)

        if drop_temp:
            out_df = out_df.drop(columns=["__tmp_series__"])

        added_rows = int(len(out_df) - original_len)
        return out_df, {
            "applied": True,
            "added_zero_rows": added_rows,
            "original_rows": original_len,
            "densified_rows": int(len(out_df)),
            "skipped_sparse_series": int(skipped_sparse),
        }


    @classmethod
    def _detect_date_column(cls, df: pd.DataFrame) -> Optional[str]:
        for cand in cls.DATE_CANDIDATES:
            if cand in df.columns:
                return cand
        for col in df.columns:
            if "date" in col.lower() or "time" in col.lower():
                parsed = pd.to_datetime(df[col].dropna().head(50), errors="coerce")
                if parsed.notna().mean() >= 0.8:
                    return col
        return None

    @classmethod
    def _detect_target_column(cls, df: pd.DataFrame) -> Optional[str]:
        for cand in cls.TARGET_CANDIDATES:
            if cand in df.columns:
                return cand
        return None

    @classmethod
    def _detect_composite_series_cols(cls, df: pd.DataFrame) -> List[str]:
        cols_set = set(df.columns)
        if "series_id" in cols_set:
            return ["series_id"]
        if "store_nbr" in cols_set and "family" in cols_set:
            return ["store_nbr", "family"]
        if "store_nbr" in cols_set and "item_nbr" in cols_set:
            return ["store_nbr", "item_nbr"]
        if "Store" in cols_set and "Dept" in cols_set:
            return ["Store", "Dept"]
        for cand in (
            "sku",
            "SKU",
            "sku_id",
            "item_id",
            "product_id",
            "store_id",
            "Store",
            "store_nbr",
        ):
            if cand in cols_set:
                return [cand]
        return []

    @classmethod
    def _detect_series_grouping_column(cls, df: pd.DataFrame) -> Optional[str]:
        cols = cls._detect_composite_series_cols(df)
        return cols[0] if cols else None

    @staticmethod
    def _build_series_key_series(df: pd.DataFrame, key_cols: List[str]) -> pd.Series:
        if len(key_cols) == 1:
            return df[key_cols[0]].astype(str)
        res = df[key_cols[0]].astype(str)
        for col in key_cols[1:]:
            res = res + "_" + df[col].astype(str)
        return res


def classify_csv_files(
    file_paths: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    paths: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
) -> Dict[str, Any]:
    raw = file_paths if file_paths is not None else paths
    if raw is None:
        norm_paths: List[str] = []
    elif isinstance(raw, (str, Path)):
        norm_paths = [str(raw)]
    else:
        norm_paths = [str(p) for p in raw]

    if not norm_paths:
        return {
            "main": None,
            "sales": None,
            "aux": [],
            "auxiliary": [],
            "roles": {},
            "dataset_label": "Custom CSV",
            "dataset_type": "Custom CSV",
            "date_col": None,
            "target_col": None,
            "group_col": None,
        }

    scored: List[Tuple[int, int, str, List[str]]] = []
    roles: Dict[str, str] = {}
    all_headers_low: set[str] = set()

    for p in norm_paths:
        fname = os.path.basename(p).lower()
        try:
            header = list(pd.read_csv(p, nrows=5).columns)
        except Exception:
            header = []
        cols_low = {c.lower() for c in header}
        all_headers_low.update(cols_low)

        score = 0
        role = "auxiliary"

        if any(t.lower() in cols_low for t in MultiCSVDataLoader.TARGET_CANDIDATES) or any(
            c.startswith("d_") and c[2:].isdigit() for c in cols_low
        ):
            score += 100
            role = "sales"
        elif "dcoilwtico" in cols_low or "oil" in fname:
            score -= 50
            role = "oil"
        elif "holiday" in fname or "event" in fname:
            score -= 50
            role = "holidays"
        elif "calendar" in fname:
            score -= 50
            role = "calendar"
        elif "transaction" in fname or "transactions" in cols_low:
            score -= 50
            role = "transactions"
        elif "store" in fname:
            score -= 50
            role = "stores"
        elif "price" in fname or "sell_price" in cols_low:
            score -= 50
            role = "prices"
        elif "item" in fname:
            score -= 50
            role = "items"

        if "train" in fname or "sales" in fname or "demand" in fname:
            score += 40

        try:
            fsize = os.path.getsize(p)
        except OSError:
            fsize = 0

        roles[p] = role
        scored.append((score, fsize, p, header))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    main_path = scored[0][2]
    main_header = scored[0][3]
    roles[main_path] = "sales"
    aux_paths = [item[2] for item in scored[1:]]

    if "store_nbr" in all_headers_low and (
        "family" in all_headers_low or "onpromotion" in all_headers_low
    ):
        dataset_label = "Favorita"
    elif "store" in all_headers_low and (
        "customers" in all_headers_low or "assortment" in all_headers_low
    ):
        dataset_label = "Rossmann"
    elif (
        any(c.startswith("d_") and c[2:].isdigit() for c in all_headers_low)
        or "item_id" in all_headers_low
    ):
        dataset_label = "Walmart M5"
    else:
        dataset_label = "Custom CSV"

    sample_main_df = pd.DataFrame(columns=main_header)
    date_col = MultiCSVDataLoader._detect_date_column(sample_main_df)
    target_col = MultiCSVDataLoader._detect_target_column(sample_main_df)
    group_col = MultiCSVDataLoader._detect_series_grouping_column(sample_main_df)

    return {
        "main": main_path,
        "sales": main_path,
        "aux": aux_paths,
        "auxiliary": aux_paths,
        "roles": roles,
        "dataset_label": dataset_label,
        "dataset_type": dataset_label,
        "date_col": date_col,
        "target_col": target_col,
        "group_col": group_col,
    }