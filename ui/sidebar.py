"""
Panel boczny aplikacji DSS (SidebarPanel) w pakiecie `ui`.

Odpowiada za:
- wybór wielu plików CSV i rozpoznawanie ich ról (classify_csv_files),
- automatyczne wykrywanie dostępnych kolumn (data, zmienna celu, SKU/sklep),
- konfigurację aktywnych modeli (Croston, SARIMAX, RF, XGBoost, LightGBM),
- walidację parametrów wejściowych i budowę kontraktu `PipelineConfig`,
- emisję zdarzeń uruchomienia/przerwania potoku oraz zmiany motywu.
"""

from __future__ import annotations

import dataclasses
import inspect
import os
from pathlib import Path
from tkinter import filedialog
from typing import Any, Callable, Dict, List, Optional

import customtkinter as ctk
import pandas as pd

from dss_app.data_loader import classify_csv_files
from dss_app.models import FIXED_HORIZON_DAYS, PipelineConfig
from ui.theme import font_body, font_section, font_small, font_title, get_palette

RunCallback = Callable[[PipelineConfig], None]
CancelCallback = Callable[[], None]
ThemeCallback = Callable[[bool], None]
ExportCallback = Callable[[], None]


class SidebarPanel(ctk.CTkScrollableFrame):
    """Przewijalny panel konfiguracyjny po lewej stronie okna głównego."""

    def __init__(
        self,
        master: Any,
        on_run_pipeline: RunCallback,
        on_cancel_pipeline: CancelCallback,
        on_theme_change: Optional[ThemeCallback] = None,
        on_export_report: Optional[ExportCallback] = None,
        dark_mode: bool = True,
        width: int = 330,
        local_mode: bool = False,
        **kwargs: Any,
    ) -> None:
        self._dark_mode = dark_mode
        self._local_mode = bool(local_mode)
        self._themed_labels: List[Any] = []
        self._themed_inputs: List[Any] = []
        palette = get_palette(dark_mode)
        super().__init__(
            master,
            width=width,
            fg_color=palette["sidebar_bg"],
            corner_radius=0,
            **kwargs,
        )

        self._on_run_pipeline = on_run_pipeline
        self._on_cancel_pipeline = on_cancel_pipeline
        self._on_theme_change = on_theme_change
        self._on_export_report = on_export_report

        self._selected_files: List[str] = []
        self._available_columns: List[str] = []
        self._is_running = False

        self._init_variables()
        self._build_ui()

    # ------------------------------------------------------------------
    # INICJALIZACJA ZMIENNYCH FORMULARZA
    # ------------------------------------------------------------------

    def _init_variables(self) -> None:
        default_workers = min(6, max(1, os.cpu_count() or 4))

        self.var_dark_mode = ctk.BooleanVar(value=self._dark_mode)
        self.var_date_col = ctk.StringVar(value="")
        self.var_target_col = ctk.StringVar(value="")
        self.var_group_col = ctk.StringVar(value="(Brak — szereg zagregowany)")

        # Horyzont jest stały (4 tygodnie) wg założeń projektu; okno testowe = horyzont
        self.var_horizon = ctk.StringVar(value=str(FIXED_HORIZON_DAYS))
        self.var_seasonal_period = ctk.StringVar(value="7")
        self.var_test_ratio = ctk.StringVar(value=f"= horyzont ({FIXED_HORIZON_DAYS} d)")

        self.var_use_naive = ctk.BooleanVar(value=True)
        self.var_use_ma7 = ctk.BooleanVar(value=True)
        self.var_use_ses = ctk.BooleanVar(value=True)

        self.var_use_croston = ctk.BooleanVar(value=True)
        self.var_use_sarimax = ctk.BooleanVar(value=True)
        self.var_use_rf = ctk.BooleanVar(value=True)
        self.var_use_xgboost = ctk.BooleanVar(value=True)
        self.var_use_lightgbm = ctk.BooleanVar(value=True)

        self.var_optuna_trials = ctk.StringVar(value="60")
        self.var_max_workers = ctk.StringVar(value=str(default_workers))
        self.var_ram_limit = ctk.StringVar(value="4.0")

        self.var_outlier = ctk.StringVar(value="iqr")
        self.var_imputation = ctk.StringVar(value="seasonal_ffill")
        self.var_tmax = ctk.StringVar(value="")
        self.var_save_models = ctk.BooleanVar(value=True)

    # ------------------------------------------------------------------
    # BUDOWA INTERFEJSU PANELU BOCZNEGO
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        palette = get_palette(self._dark_mode)
        self.grid_columnconfigure(0, weight=1)

        # --- Nagłówek + przełącznik motywu ---
        header_frame = ctk.CTkFrame(self, fg_color="transparent")
        header_frame.grid(row=0, column=0, sticky="ew", padx=14, pady=(14, 6))
        header_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header_frame,
            text="Demand DSS",
            font=font_title(),
            text_color=palette["primary"],
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self.theme_switch = ctk.CTkSwitch(
            header_frame,
            text="Dark",
            font=font_small(),
            variable=self.var_dark_mode,
            command=self._handle_theme_toggle,
            width=60,
        )
        self.theme_switch.grid(row=0, column=1, sticky="e")

        ctk.CTkLabel(
            self,
            text="Konfiguracja danych, modeli i równoległości",
            font=font_small(),
            text_color=palette["muted"],
            anchor="w",
        ).grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 10))

        # --- Sekcja 1: Pliki wejściowe CSV ---
        self._add_section_header(row=2, title="1. Źródła danych (CSV)")

        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.grid(row=3, column=0, sticky="ew", padx=14, pady=(2, 6))
        btn_row.grid_columnconfigure(0, weight=3)
        btn_row.grid_columnconfigure(1, weight=1)

        self.btn_select_files = ctk.CTkButton(
            btn_row,
            text="Wybierz pliki CSV...",
            font=font_body(),
            fg_color=palette["primary"],
            hover_color=palette["primary_hover"],
            command=self._handle_select_files,
        )
        self.btn_select_files.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.btn_clear_files = ctk.CTkButton(
            btn_row,
            text="Wyczyść",
            font=font_body(),
            fg_color="transparent",
            border_width=1,
            border_color=palette["border"],
            text_color=palette["fg"],
            command=self._handle_clear_files,
        )
        self.btn_clear_files.grid(row=0, column=1, sticky="ew")

        self.files_textbox = ctk.CTkTextbox(
            self,
            height=78,
            font=font_small(),
            fg_color=palette["input_bg"],
            border_width=1,
            border_color=palette["border"],
            activate_scrollbars=True,
        )
        self.files_textbox.grid(row=4, column=0, sticky="ew", padx=14, pady=(0, 10))
        self._render_files_list()

        # --- Sekcja 2: Mapowanie kolumn i horyzont ---
        self._add_section_header(row=5, title="2. Parametry szeregu czasowego")

        form_ts = ctk.CTkFrame(self, fg_color="transparent")
        form_ts.grid(row=6, column=0, sticky="ew", padx=14, pady=(2, 10))
        form_ts.grid_columnconfigure(1, weight=1)

        self.combo_date = self._add_combobox_row(
            form_ts, row=0, label="Kolumna daty:", variable=self.var_date_col, values=[]
        )
        self.combo_target = self._add_combobox_row(
            form_ts, row=1, label="Zmienna celu (y):", variable=self.var_target_col, values=[]
        )
        self.combo_group = self._add_combobox_row(
            form_ts,
            row=2,
            label="Grupa / SKU:",
            variable=self.var_group_col,
            values=["(Brak — szereg zagregowany)"],
        )

        self.entry_horizon = self._add_entry_row(
            form_ts, row=3, label="Horyzont (stały) [dni]:", variable=self.var_horizon
        )
        self.entry_season = self._add_entry_row(
            form_ts, row=4, label="Okres sezonowości:", variable=self.var_seasonal_period
        )
        self.entry_test_ratio = self._add_entry_row(
            form_ts, row=5, label="Zbiór testowy:", variable=self.var_test_ratio
        )

        self.entry_horizon.configure(state="disabled")
        self.entry_test_ratio.configure(state="disabled")
        # Zbiór testowy jest stały (= horyzont), więc pole jest ukryte (zmienna zostaje dla spójności konfiguracji)
        for _w in form_ts.grid_slaves(row=5):
            _w.grid_remove()

        # --- Sekcja 3: Wybór modeli i Optuna ---
        self._add_section_header(row=7, title="3. Modele prognostyczne")

        models_frame = ctk.CTkFrame(self, fg_color="transparent")
        models_frame.grid(row=8, column=0, sticky="ew", padx=14, pady=(2, 8))

        model_items = [
            ("Naive y[t-h] (baseline)", self.var_use_naive),
            ("Średnia krocząca MA7 (baseline)", self.var_use_ma7),
            ("Wygładzanie wykładnicze SES (baseline)", self.var_use_ses),
            ("Croston (SBA — popyt sporadyczny)", self.var_use_croston),
            ("SARIMAX (selekcja rzędów wg AIC)", self.var_use_sarimax),
            ("Random Forest (Optuna TPE)", self.var_use_rf),
            ("XGBoost Regressor (Optuna TPE)", self.var_use_xgboost),
            ("LightGBM Regressor (Optuna TPE)", self.var_use_lightgbm),
        ]
        self._model_checkboxes: List[ctk.CTkCheckBox] = []
        for idx, (label, var) in enumerate(model_items):
            cb = ctk.CTkCheckBox(
                models_frame,
                text=label,
                variable=var,
                font=font_small(),
                checkbox_width=18,
                checkbox_height=18,
            )
            cb.grid(row=idx, column=0, sticky="w", pady=3)
            self._model_checkboxes.append(cb)

        # --- Sekcja 4: Optymalizacja, zasoby i wątkowość LPT ---
        self._add_section_header(row=9, title="4. Optymalizacja i zasoby LPT")

        form_perf = ctk.CTkFrame(self, fg_color="transparent")
        form_perf.grid(row=10, column=0, sticky="ew", padx=14, pady=(2, 10))
        form_perf.grid_columnconfigure(1, weight=1)

        self.entry_trials = self._add_entry_row(
            form_perf, row=0, label="Próby Optuna:", variable=self.var_optuna_trials
        )
        self.entry_workers = self._add_entry_row(
            form_perf, row=1, label="Wątki (LPT):", variable=self.var_max_workers
        )
        self.entry_ram_limit = self._add_entry_row(
            form_perf, row=2, label="Limit RAM [GB]:", variable=self.var_ram_limit
        )

        # --- Sekcja 5: Czyszczenie danych, T_max, profilowanie ---
        self._add_section_header(row=11, title="5. Czyszczenie, T_max i raport")
        form_clean = ctk.CTkFrame(self, fg_color="transparent")
        form_clean.grid(row=12, column=0, sticky="ew", padx=14, pady=(2, 8))
        form_clean.grid_columnconfigure(1, weight=1)
        self.combo_outlier = self._add_combobox_row(
            form_clean, row=0, label="Odstające:", variable=self.var_outlier,
            values=["iqr", "zscore", "none"],
        )
        self.combo_imputation = self._add_combobox_row(
            form_clean, row=1, label="Imputacja braków:", variable=self.var_imputation,
            values=["seasonal_ffill", "ffill", "zero"],
        )
        self.entry_tmax = self._add_entry_row(
            form_clean, row=2, label="T_max [s] (opc.):", variable=self.var_tmax
        )
        self.chk_save = ctk.CTkCheckBox(
            form_clean, text="Zapisz modele (retrening)", variable=self.var_save_models,
            font=font_small(), checkbox_width=18, checkbox_height=18,
        )
        self.chk_save.grid(row=4, column=0, columnspan=2, sticky="w", pady=3)

        # --- Komunikat walidacji ---
        self.lbl_error = ctk.CTkLabel(
            self,
            text="",
            font=font_small(),
            text_color=palette["danger"],
            wraplength=290,
            justify="left",
            anchor="w",
        )
        self.lbl_error.grid(row=15, column=0, sticky="ew", padx=14, pady=(0, 6))

        # --- Przyciski akcji ---
        self.btn_run = ctk.CTkButton(
            self,
            text="Uruchom prognozowanie",
            font=("Segoe UI", 12, "bold"),
            height=38,
            fg_color=palette["accent"],
            hover_color="#10b981",
            text_color="#0f172a",
            command=self._handle_run_clicked,
        )
        self.btn_run.grid(row=16, column=0, sticky="ew", padx=14, pady=(4, 6))

        self.btn_cancel = ctk.CTkButton(
            self,
            text="Przerwij obliczenia",
            font=font_body(),
            height=32,
            fg_color=palette["danger"],
            hover_color=palette["danger_hover"],
            state="disabled",
            command=self._handle_cancel_clicked,
        )
        self.btn_cancel.grid(row=18, column=0, sticky="ew", padx=14, pady=(0, 6))

        self.btn_retrain = ctk.CTkButton(
            self,
            text="Retrenuj (zapisane hiperparametry)",
            font=font_body(),
            height=32,
            fg_color="transparent",
            border_width=1,
            border_color=palette["border"],
            text_color=palette["fg"],
            command=self._handle_retrain_clicked,
        )
        self.btn_retrain.grid(row=17, column=0, sticky="ew", padx=14, pady=(0, 6))

        self.btn_export = ctk.CTkButton(
            self,
            text="Eksportuj raport (CSV + PNG + HTML)",
            font=font_body(),
            height=32,
            fg_color=palette["primary"],
            hover_color=palette["primary_hover"],
            state="disabled",
            command=self._handle_export_clicked,
        )
        self.btn_export.grid(row=19, column=0, sticky="ew", padx=14, pady=(0, 16))

    # ------------------------------------------------------------------
    # POMOCNICY BUDOWY FORMULARZY
    # ------------------------------------------------------------------

    def _add_section_header(self, row: int, title: str) -> None:
        palette = get_palette(self._dark_mode)
        lbl = ctk.CTkLabel(
            self,
            text=title,
            font=font_section(),
            text_color=palette["fg"],
            anchor="w",
        )
        lbl.grid(row=row, column=0, sticky="ew", padx=14, pady=(6, 2))

    def _add_entry_row(
        self,
        parent: ctk.CTkFrame,
        row: int,
        label: str,
        variable: ctk.StringVar,
    ) -> ctk.CTkEntry:
        palette = get_palette(self._dark_mode)
        lbl = ctk.CTkLabel(
            parent,
            text=label,
            font=font_small(),
            text_color=palette["muted"],
            anchor="w",
        )
        lbl.grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        self._themed_labels.append(lbl)

        entry = ctk.CTkEntry(
            parent,
            textvariable=variable,
            font=font_small(),
            height=28,
            fg_color=palette["input_bg"],
            border_color=palette["border"],
            text_color=palette["fg"],
        )
        entry.grid(row=row, column=1, sticky="ew", pady=4)
        self._themed_inputs.append(entry)
        return entry

    def _add_combobox_row(
        self,
        parent: ctk.CTkFrame,
        row: int,
        label: str,
        variable: ctk.StringVar,
        values: List[str],
    ) -> ctk.CTkComboBox:
        palette = get_palette(self._dark_mode)
        lbl = ctk.CTkLabel(
            parent,
            text=label,
            font=font_small(),
            text_color=palette["muted"],
            anchor="w",
        )
        lbl.grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        self._themed_labels.append(lbl)

        combo = ctk.CTkComboBox(
            parent,
            variable=variable,
            values=values if values else [""],
            font=font_small(),
            height=28,
            fg_color=palette["input_bg"],
            border_color=palette["border"],
            text_color=palette["fg"],
            button_color=palette["border"],
            button_hover_color=palette["muted"],
            dropdown_fg_color=palette["input_bg"],
            dropdown_text_color=palette["fg"],
            dropdown_hover_color=palette["border"],
        )
        combo.grid(row=row, column=1, sticky="ew", pady=4)
        self._themed_inputs.append(combo)
        return combo

    def apply_theme(self, dark_mode: bool) -> None:
        """Przekolorowuje pola wpisu, listy wyboru i etykiety panelu po zmianie motywu."""
        self._dark_mode = bool(dark_mode)
        palette = get_palette(self._dark_mode)
        for lbl in self._themed_labels:
            lbl.configure(text_color=palette["muted"])
        for w in self._themed_inputs:
            kwargs = dict(fg_color=palette["input_bg"], border_color=palette["border"], text_color=palette["fg"])
            if isinstance(w, ctk.CTkComboBox):
                kwargs.update(
                    button_color=palette["border"],
                    button_hover_color=palette["muted"],
                    dropdown_fg_color=palette["input_bg"],
                    dropdown_text_color=palette["fg"],
                    dropdown_hover_color=palette["border"],
                )
            w.configure(**kwargs)
        for box in (getattr(self, "files_textbox", None),):
            if box is not None:
                box.configure(fg_color=palette["input_bg"], text_color=palette["fg"], border_color=palette["border"])

    # ------------------------------------------------------------------
    # OBSŁUGA PLIKÓW CSV I AUTO-DETEKCJA KOLUMN
    # ------------------------------------------------------------------

    def _handle_select_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Wybierz pliki CSV z danymi popytu / kalendarza / sklepów",
            filetypes=[("Pliki CSV", "*.csv"), ("Wszystkie pliki", "*.*")],
        )
        if not paths:
            return

        existing = set(self._selected_files)
        for p in paths:
            if p not in existing:
                self._selected_files.append(p)
                existing.add(p)

        self._render_files_list()
        self._inspect_csv_headers()
        self._clear_error()

    def _handle_clear_files(self) -> None:
        self._selected_files.clear()
        self._available_columns.clear()
        self.combo_date.configure(values=[""])
        self.combo_target.configure(values=[""])
        self.combo_group.configure(values=["(Brak — szereg zagregowany)"])
        self.var_date_col.set("")
        self.var_target_col.set("")
        self.var_group_col.set("(Brak — szereg zagregowany)")
        self._render_files_list()
        self._clear_error()

    def _render_files_list(self) -> None:
        self.files_textbox.configure(state="normal")
        self.files_textbox.delete("1.0", "end")

        if not self._selected_files:
            self.files_textbox.insert("1.0", "Nie wybrano jeszcze plików CSV.")
            self.files_textbox.configure(state="disabled")
            return

        role_map: Dict[str, str] = {}
        try:
            classified = classify_csv_files(self._selected_files)
            if isinstance(classified, dict):
                for role, paths in classified.items():
                    if isinstance(paths, (list, tuple)):
                        for p in paths:
                            role_map[str(p)] = str(role)
                    elif isinstance(paths, str):
                        role_map[paths] = str(role)
        except Exception:
            role_map = {}

        lines: List[str] = []
        for path in self._selected_files:
            name = Path(path).name
            role = role_map.get(path, "CSV")
            lines.append(f"[{role}] {name}")

        self.files_textbox.insert("1.0", "\n".join(lines))
        self.files_textbox.configure(state="disabled")

    def _inspect_csv_headers(self) -> None:
        """Odczytuje nagłówki wybranych CSV i podpowiada kolumny daty, celu oraz SKU/sklepu."""
        all_cols: List[str] = []
        seen = set()

        for path in self._selected_files:
            try:
                sample_df = pd.read_csv(path, nrows=5)
                for col in sample_df.columns:
                    col_str = str(col)
                    if col_str not in seen:
                        all_cols.append(col_str)
                        seen.add(col_str)
            except Exception:
                continue

        self._available_columns = all_cols
        if not all_cols:
            return

        self.combo_date.configure(values=all_cols)
        self.combo_target.configure(values=all_cols)
        self.combo_group.configure(values=["(Brak — szereg zagregowany)"] + all_cols)

        # 1. Kolumna daty (obsługuje też M5 'd' oraz 'Date'/'date')
        if not self.var_date_col.get() or self.var_date_col.get() not in seen:
            for col in all_cols:
                c_low = col.lower()
                if c_low in ("date", "data", "ds", "d", "timestamp", "time", "dzien") or any(
                    k in c_low for k in ("date", "data", "timestamp")
                ):
                    self.var_date_col.set(col)
                    break

        # 2. Zmienna celu (bez fałszywego dopasowania 'y' wewnątrz słowa 'category')
        if not self.var_target_col.get() or self.var_target_col.get() not in seen:
            for col in all_cols:
                c_low = col.lower()
                if c_low in (
                    "y",
                    "target",
                    "sales",
                    "unit_sales",
                    "weekly_sales",
                    "demand",
                    "qty",
                    "quantity",
                    "units",
                    "sprzedaz",
                    "popyt",
                ) or any(k in c_low for k in ("sales", "demand", "sprzedaz", "popyt")):
                    self.var_target_col.set(col)
                    break

        # 3. Kolumna grupująca (SKU / sklep / series_id — bez 'id', które w Favorita oznacza numer wiersza)
        for col in all_cols:
            if col.lower() in (
                "series_id",
                "sku",
                "sku_id",
                "item_id",
                "item_nbr",
                "product_id",
                "store_id",
                "store_nbr",
                "store",
                "family",
            ):
                self.var_group_col.set(col)
                break

    # ------------------------------------------------------------------
    # WALIDACJA WEJŚĆ I BUDOWA PIPELINECONFIG
    # ------------------------------------------------------------------

    def validate_and_build_config(self) -> PipelineConfig:
        """Waliduje formularz i zwraca poprawny obiekt PipelineConfig."""
        if not self._selected_files:
            raise ValueError("Wybierz co najmniej jeden plik CSV z danymi.")

        for p in self._selected_files:
            if not Path(p).is_file():
                raise ValueError(f"Plik nie istnieje: {Path(p).name}")

        date_col = self.var_date_col.get().strip()
        target_col = self.var_target_col.get().strip()
        if not target_col:
            raise ValueError("Wskaż kolumnę zmiennej celu (y).")

        horizon = FIXED_HORIZON_DAYS

        try:
            seasonal_period = int(self.var_seasonal_period.get().strip())
            if seasonal_period < 1 or seasonal_period > 365:
                raise ValueError
        except ValueError as exc:
            raise ValueError("Okres sezonowości musi być liczbą całkowitą >= 1.") from exc

        test_ratio = 0.20  # używane tylko przy zbyt krótkiej historii; okno testowe = horyzont

        try:
            optuna_trials = int(self.var_optuna_trials.get().strip())
            if optuna_trials < 0 or optuna_trials > 200:
                raise ValueError
        except ValueError as exc:
            raise ValueError("Liczba prób Optuna musi być liczbą całkowitą z zakresu 0–200.") from exc

        try:
            max_workers = int(self.var_max_workers.get().strip())
            if max_workers < 1 or max_workers > 32:
                raise ValueError
        except ValueError as exc:
            raise ValueError("Liczba wątków (LPT) musi być liczbą całkowitą z zakresu 1–32.") from exc

        try:
            ram_limit_gb = float(self.var_ram_limit.get().strip().replace(",", "."))
            if not (0.5 <= ram_limit_gb <= 256.0):
                raise ValueError
        except ValueError as exc:
            raise ValueError("Limit RAM [GB] musi być liczbą z zakresu 0.5–256.0.") from exc

        tmax_sec: Optional[float] = None
        raw_tmax = self.var_tmax.get().strip().replace(",", ".")
        if raw_tmax:
            try:
                tmax_sec = float(raw_tmax)
                if tmax_sec <= 0:
                    raise ValueError
            except ValueError as exc:
                raise ValueError("T_max musi być dodatnią liczbą sekund (lub puste).") from exc

        any_model = any(
            [
                self.var_use_naive.get(),
                self.var_use_ma7.get(),
                self.var_use_ses.get(),
                self.var_use_croston.get(),
                self.var_use_sarimax.get(),
                self.var_use_rf.get(),
                self.var_use_xgboost.get(),
                self.var_use_lightgbm.get(),
            ]
        )
        if not any_model:
            raise ValueError("Zaznacz co najmniej jeden model prognostyczny.")

        raw_group = self.var_group_col.get().strip()
        group_col: Optional[str] = (
            None if (not raw_group or raw_group.startswith("(Brak")) else raw_group
        )

        enabled_models: List[str] = []
        if self.var_use_naive.get():
            enabled_models.append("naive")
        if self.var_use_ma7.get():
            enabled_models.append("ma7")
        if self.var_use_ses.get():
            enabled_models.append("ses")
        if self.var_use_croston.get():
            enabled_models.append("croston")
        if self.var_use_sarimax.get():
            enabled_models.append("sarimax")
        if self.var_use_rf.get():
            enabled_models.append("rf")
        if self.var_use_xgboost.get():
            enabled_models.append("xgboost")
        if self.var_use_lightgbm.get():
            enabled_models.append("lightgbm")

        csv_list = list(self._selected_files)
        dataset_label = (
            Path(csv_list[0]).stem
            if len(csv_list) == 1
            else f"Zestaw ({len(csv_list)} plików)"
        )

        payload: Dict[str, Any] = {
            "csv_paths": csv_list,
            "dataset_label": dataset_label,
            "selected_threads": max_workers,
            "ram_limit_gb": ram_limit_gb,
            "local_mode": self._local_mode,
            "n_trials": optuna_trials,
            "csv_files": csv_list,
            "file_paths": csv_list,
            "date_column": date_col or None,
            "target_column": target_col,
            "group_column": group_col,
            "sku_column": group_col,
            "forecast_horizon": horizon,
            "seasonal_period": seasonal_period,
            "test_ratio": test_ratio,
            "enabled_models": enabled_models,
            "models": enabled_models,
            "use_naive": self.var_use_naive.get(),
            "use_ma7": self.var_use_ma7.get(),
            "use_ses": self.var_use_ses.get(),
            "use_croston": self.var_use_croston.get(),
            "use_sarimax": self.var_use_sarimax.get(),
            "use_rf": self.var_use_rf.get(),
            "use_xgboost": self.var_use_xgboost.get(),
            "use_lightgbm": self.var_use_lightgbm.get(),
            "optuna_trials": optuna_trials,
            "max_workers": max_workers,
            "outlier_method": self.var_outlier.get().strip() or "iqr",
            "imputation_method": self.var_imputation.get().strip() or "seasonal_ffill",
            "tmax_sec": tmax_sec,
            "save_models": bool(self.var_save_models.get()),
            "retrain": False,
        }

        if dataclasses.is_dataclass(PipelineConfig):
            valid_fields = {f.name for f in dataclasses.fields(PipelineConfig)}
            filtered = {k: v for k, v in payload.items() if k in valid_fields}
            cfg = PipelineConfig(**filtered)
        else:
            sig = inspect.signature(PipelineConfig.__init__)
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if accepts_kwargs:
                cfg = PipelineConfig(**payload)
            else:
                valid_params = set(sig.parameters.keys()) - {"self"}
                filtered = {k: v for k, v in payload.items() if k in valid_params}
                cfg = PipelineConfig(**filtered)

        for k, v in payload.items():
            if not hasattr(cfg, k):
                setattr(cfg, k, v)

        return cfg

    # ------------------------------------------------------------------
    # CALLBACKI INTERAKCJI I ZARZĄDZANIE STANEM
    # ------------------------------------------------------------------

    def _handle_run_clicked(self) -> None:
        self._clear_error()
        try:
            config = self.validate_and_build_config()
        except ValueError as err:
            self.show_error(str(err))
            return

        self._on_run_pipeline(config)

    def _handle_retrain_clicked(self) -> None:
        """Ponowne trenowanie na aktualnych danych z hiperparametrami z ostatniego zapisu."""
        self._clear_error()
        try:
            config = self.validate_and_build_config()
        except ValueError as err:
            self.show_error(str(err))
            return
        config.retrain = True
        self._on_run_pipeline(config)

    def _handle_export_clicked(self) -> None:
        if self._on_export_report is not None:
            self._on_export_report()

    def set_export_enabled(self, enabled: bool) -> None:
        self.btn_export.configure(state="normal" if enabled else "disabled")

    def _handle_cancel_clicked(self) -> None:
        self.btn_cancel.configure(state="disabled", text="Przerywanie...")
        self._on_cancel_pipeline()

    def _handle_theme_toggle(self) -> None:
        self._dark_mode = bool(self.var_dark_mode.get())
        self.theme_switch.configure(text="Dark" if self._dark_mode else "Light")
        if self._on_theme_change is not None:
            self._on_theme_change(self._dark_mode)

    def set_running_state(self, is_running: bool) -> None:
        """Blokuje formularze na czas obliczeń w wątku roboczym."""
        self._is_running = is_running
        state_inputs = "disabled" if is_running else "normal"

        self.btn_select_files.configure(state=state_inputs)
        self.btn_clear_files.configure(state=state_inputs)
        self.combo_date.configure(state=state_inputs)
        self.combo_target.configure(state=state_inputs)
        self.combo_group.configure(state=state_inputs)
        self.entry_season.configure(state=state_inputs)
        self.entry_tmax.configure(state=state_inputs)
        self.combo_outlier.configure(state=state_inputs)
        self.combo_imputation.configure(state=state_inputs)
        self.chk_save.configure(state=state_inputs)
        self.btn_retrain.configure(state=state_inputs)
        self.entry_trials.configure(state=state_inputs)
        self.entry_workers.configure(state=state_inputs)
        self.entry_ram_limit.configure(state=state_inputs)

        for cb in self._model_checkboxes:
            cb.configure(state=state_inputs)

        if is_running:
            self.btn_run.configure(state="disabled", text="Obliczenia w toku...")
            self.btn_cancel.configure(state="normal", text="Przerwij obliczenia")
        else:
            self.btn_run.configure(state="normal", text="Uruchom prognozowanie")
            self.btn_cancel.configure(state="disabled", text="Przerwij obliczenia")

    def show_error(self, message: str) -> None:
        self.lbl_error.configure(text=f"Błąd: {message}")

    def _clear_error(self) -> None:
        self.lbl_error.configure(text="")