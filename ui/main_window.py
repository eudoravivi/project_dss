"""
Główne okno aplikacji DSS (DemandForecastingDSSApp) w pakiecie `ui`.

Odpowiada za:
- układ dwukolumnowy (panel boczny SidebarPanel + obszar analityczny),
- karty KPI podsumowujące wyniki prognozy, popytu i równoległości,
- zakładki wizualizacji (Prognoza, Ranking modeli + test DM, Ablacja cech, LPT/Amdahl),
- uruchamianie `ForecastingPipelineService` w osobnym wątku roboczym z bezpieczną
  komunikacją zwrotną przez `after()` oraz obsługą przerwania i zamykania okna.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox
from typing import Any, Dict, List, Optional

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from dss_app.exporting import dm_text_lines
from dss_app.forecasting_engine import ForecastingPipelineService, PipelineCancelledError
from dss_app.models import PipelineConfig, PipelineResult
from ui.charts import (
    create_ablation_figure,
    create_amdahl_figure,
    create_decomposition_figure,
    create_dm_figure,
    create_efficiency_figure,
    create_empty_figure,
    HIER_METHODS,
    TOTAL_LABEL,
    create_forecast_figure,
    create_hierarchy_figure,
    hierarchy_choices,
    create_importance_figure,
)
from ui.report_export import export_full_report
from ui.sidebar import SidebarPanel
from ui.theme import font_body, font_kpi_value, font_section, font_small, get_palette


class DemandForecastingDSSApp(ctk.CTk):
    """Główne okno koordynujące interfejs użytkownika i potok obliczeniowy DSS."""

    def __init__(self, dark_mode: bool = True, local_mode: bool = False) -> None:
        super().__init__()

        self._dark_mode = dark_mode
        self._local_mode = bool(local_mode)
        self._service = ForecastingPipelineService()
        self._last_result: Optional[PipelineResult] = None

        self._worker_thread: Optional[threading.Thread] = None
        self._cancel_event = threading.Event()
        self._is_closing = False

        # Referencje do osadzonych płócien Matplotlib (do czyszczenia przy przerysowaniu)
        self._canvases: Dict[str, FigureCanvasTkAgg] = {}
        self._toolbars: Dict[str, NavigationToolbar2Tk] = {}

        self._configure_window()
        self._build_layout()
        self._render_initial_placeholders()

    # ------------------------------------------------------------------
    # KONFIGURACJA OKNA I UKŁADU
    # ------------------------------------------------------------------

    def _configure_window(self) -> None:
        ctk.set_appearance_mode("dark" if self._dark_mode else "light")
        ctk.set_default_color_theme("blue")

        _mode_txt = "tryb local: 1115 szeregów na zbiór" if self._local_mode else "tryb pełny: cały zbiór"
        self.title(f"Demand Forecasting DSS — Wielomodelowy System Wspomagania Decyzji ({_mode_txt})")
        self.geometry("1380x850")
        self.minsize(1120, 700)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        palette = get_palette(self._dark_mode)
        self.configure(fg_color=palette["app_bg"])

        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

    def _build_layout(self) -> None:
        palette = get_palette(self._dark_mode)

        # --- Lewy panel konfiguracyjny ---
        self.sidebar = SidebarPanel(
            master=self,
            on_run_pipeline=self._start_pipeline,
            on_cancel_pipeline=self._cancel_pipeline,
            on_theme_change=self._on_theme_changed,
            on_export_report=self._export_report,
            dark_mode=self._dark_mode,
            width=335,
            local_mode=self._local_mode,
        )
        self.sidebar.grid(row=0, column=0, sticky="nsew")

        # --- Prawy obszar roboczy ---
        self.workspace = ctk.CTkFrame(self, fg_color="transparent")
        self.workspace.grid(row=0, column=1, sticky="nsew", padx=16, pady=14)
        self.workspace.grid_columnconfigure(0, weight=1)
        self.workspace.grid_rowconfigure(1, weight=1)

        self._build_kpi_row(palette)
        self._build_tabs(palette)
        self._build_status_bar(palette)

    def _build_kpi_row(self, palette: Dict[str, str]) -> None:
        self.kpi_container = ctk.CTkFrame(self.workspace, fg_color="transparent")
        self.kpi_container.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        for col_idx in range(4):
            self.kpi_container.grid_columnconfigure(col_idx, weight=1, uniform="kpi")

        self._kpi_cards: List[ctk.CTkFrame] = []
        self._kpi_titles: List[ctk.CTkLabel] = []
        self._kpi_values: List[ctk.CTkLabel] = []
        self._kpi_subtitles: List[ctk.CTkLabel] = []

        specs = [
            ("Model Lider (RMSE, okna kroczące)", "—", "Oczekiwanie na uruchomienie"),
            ("Dokładność (RMSE / WAPE)", "—", "Brak metryk walidacyjnych"),
            ("Charakterystyka popytu", "—", "Klasyfikacja ADI / CV²"),
            ("Przyspieszenie LPT / Amdahl", "—", "Ułamek sekwencyjny s: —"),
        ]

        for idx, (title, val, sub) in enumerate(specs):
            card = ctk.CTkFrame(
                self.kpi_container,
                fg_color=palette["card_bg"],
                border_width=1,
                border_color=palette["border"],
                corner_radius=10,
            )
            pad_left = 0 if idx == 0 else 6
            pad_right = 0 if idx == 3 else 6
            card.grid(row=0, column=idx, sticky="nsew", padx=(pad_left, pad_right))

            lbl_t = ctk.CTkLabel(
                card,
                text=title,
                font=font_small(),
                text_color=palette["muted"],
                anchor="w",
            )
            lbl_t.pack(fill="x", padx=14, pady=(10, 2))

            lbl_v = ctk.CTkLabel(
                card,
                text=val,
                font=font_kpi_value(),
                text_color=palette["fg"],
                anchor="w",
            )
            lbl_v.pack(fill="x", padx=14, pady=2)

            lbl_s = ctk.CTkLabel(
                card,
                text=sub,
                font=font_small(),
                text_color=palette["primary"],
                anchor="w",
            )
            lbl_s.pack(fill="x", padx=14, pady=(2, 10))

            self._kpi_cards.append(card)
            self._kpi_titles.append(lbl_t)
            self._kpi_values.append(lbl_v)
            self._kpi_subtitles.append(lbl_s)

    def _build_tabs(self, palette: Dict[str, str]) -> None:
        self.tabview = ctk.CTkTabview(
            self.workspace,
            fg_color=palette["card_bg"],
            border_width=1,
            border_color=palette["border"],
            corner_radius=10,
        )
        self.tabview.grid(row=1, column=0, sticky="nsew")

        self.tab_forecast = self.tabview.add("Prognoza popytu")
        self.tab_models = self.tabview.add("Ranking modeli i test DM")
        self.tab_ablation = self.tabview.add("Ablacja cech")
        self.tab_amdahl = self.tabview.add("Skalowalność LPT i Amdahl")
        self.tab_importance = self.tabview.add("Istotność cech")
        self.tab_decomp = self.tabview.add("Dane i dekompozycja STL")
        self.tab_extended = self.tabview.add("Raport rozszerzony")

        for tab in (
            self.tab_forecast, self.tab_models, self.tab_ablation, self.tab_amdahl,
            self.tab_importance, self.tab_decomp, self.tab_extended,
        ):
            tab.grid_columnconfigure(0, weight=1)
            tab.grid_rowconfigure(0, weight=1)

        # Kontenery wykresów
        # Prognoza: wybór SKU nad wykresem (suma dzienna lub pojedynczy szereg)
        self.tab_forecast.grid_rowconfigure(0, weight=0)
        self.tab_forecast.grid_rowconfigure(1, weight=1)
        self.tab_forecast.grid_columnconfigure(0, weight=1)
        self.tab_forecast.grid_columnconfigure(1, weight=0)
        self.series_var = ctk.StringVar(value="Wszystkie panele (suma dzienna)")
        self.series_combo = ctk.CTkComboBox(
            self.tab_forecast,
            variable=self.series_var,
            values=["Wszystkie panele (suma dzienna)"],
            command=lambda _v: self._redraw_forecast(),
            font=font_small(),
            height=28,
        )
        self.series_combo.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 0))
        self.method_var = ctk.StringVar(value=HIER_METHODS[0])
        self.method_combo = ctk.CTkComboBox(
            self.tab_forecast, variable=self.method_var, values=list(HIER_METHODS),
            command=lambda _v: self._redraw_forecast(), font=font_small(), height=28, width=190,
        )
        self.method_combo.grid(row=0, column=1, sticky="e", padx=(0, 8), pady=(8, 0))
        self.forecast_plot_host = ctk.CTkFrame(self.tab_forecast, fg_color="transparent")
        self.forecast_plot_host.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=8, pady=8)

        self.ablation_plot_host = ctk.CTkFrame(self.tab_ablation, fg_color="transparent")
        self.ablation_plot_host.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        self.tab_amdahl.grid_rowconfigure(0, weight=3)
        self.tab_amdahl.grid_rowconfigure(1, weight=2)
        self.amdahl_plot_host = ctk.CTkFrame(self.tab_amdahl, fg_color="transparent")
        self.amdahl_plot_host.grid(row=0, column=0, sticky="nsew", padx=8, pady=(8, 2))
        self.efficiency_plot_host = ctk.CTkFrame(self.tab_amdahl, fg_color="transparent")
        self.efficiency_plot_host.grid(row=1, column=0, sticky="nsew", padx=8, pady=(2, 8))

        self.tab_importance.grid_rowconfigure(0, weight=0)
        self.tab_importance.grid_rowconfigure(1, weight=1)
        self.importance_var = ctk.StringVar(value="")
        self.importance_combo = ctk.CTkComboBox(
            self.tab_importance,
            variable=self.importance_var,
            values=[""],
            command=lambda _v: self._redraw_importance(),
            font=font_small(),
            height=28,
        )
        self.importance_combo.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 0))
        self.importance_plot_host = ctk.CTkFrame(self.tab_importance, fg_color="transparent")
        self.importance_plot_host.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)

        self.decomp_plot_host = ctk.CTkFrame(self.tab_decomp, fg_color="transparent")
        self.decomp_plot_host.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        # Zakładka raportu tabelarycznego (Ranking modeli + Test Diebold-Mariano)
        self.models_report_box = ctk.CTkTextbox(
            self.tab_models,
            font=("Consolas", 11),
            fg_color=palette["input_bg"],
            text_color=palette["fg"],
            border_width=1,
            border_color=palette["border"],
            wrap="none",
        )
        self.models_report_box.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self.dm_plot_host = ctk.CTkFrame(self.tab_models, fg_color="transparent")
        self.dm_plot_host.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.tab_models.grid_rowconfigure(0, weight=3)
        self.tab_models.grid_rowconfigure(1, weight=2)
        self.tab_models.grid_columnconfigure(0, weight=1)

        self.extended_report_box = ctk.CTkTextbox(
            self.tab_extended,
            font=("Consolas", 11),
            fg_color=palette["input_bg"],
            text_color=palette["fg"],
            border_width=1,
            border_color=palette["border"],
            wrap="none",
        )
        self.extended_report_box.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

    def _build_status_bar(self, palette: Dict[str, str]) -> None:
        status_frame = ctk.CTkFrame(
            self.workspace,
            fg_color=palette["card_bg"],
            border_width=1,
            border_color=palette["border"],
            corner_radius=8,
            height=40,
        )
        status_frame.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        status_frame.grid_columnconfigure(0, weight=1)
        status_frame.grid_columnconfigure(1, weight=0)

        self.lbl_status = ctk.CTkLabel(
            status_frame,
            text="Gotowy. Wybierz pliki CSV w panelu bocznym i uruchom prognozowanie.",
            font=font_small(),
            text_color=palette["muted"],
            anchor="w",
        )
        self.lbl_status.grid(row=0, column=0, sticky="ew", padx=12, pady=8)

        self.progress_bar = ctk.CTkProgressBar(status_frame, width=220, height=10)
        self.progress_bar.set(0.0)
        self.progress_bar.grid(row=0, column=1, sticky="e", padx=12, pady=8)

    # ------------------------------------------------------------------
    # ZARZĄDZANIE WĄTKIEM ROBOCZYM POTOKU
    # ------------------------------------------------------------------

    def _start_pipeline(self, config: PipelineConfig) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return

        self._cancel_event.clear()
        self.sidebar.set_running_state(True)
        self.progress_bar.set(0.02)
        self.lbl_status.configure(text="Uruchamianie potoku obliczeniowego...")

        self._worker_thread = threading.Thread(
            target=self._worker_entry,
            args=(config,),
            daemon=True,
            name="DSS-ForecastingWorker",
        )
        self._worker_thread.start()

    def _cancel_pipeline(self) -> None:
        self._cancel_event.set()
        self.lbl_status.configure(text="Wysyłanie sygnału przerwania do wątku obliczeniowego...")

    def _worker_entry(self, config: PipelineConfig) -> None:
        def on_progress(pct: float, msg: str) -> None:
            if not self._is_closing:
                self.after(0, lambda p=pct, m=msg: self._update_progress_ui(p, m))

        try:
            result = self._service.run(
                config=config,
                progress_callback=on_progress,
                cancel_event=self._cancel_event,
            )
            if not self._is_closing:
                self.after(0, lambda res=result: self._on_pipeline_success(res))
        except PipelineCancelledError:
            if not self._is_closing:
                self.after(0, self._on_pipeline_cancelled)
        except Exception as exc:
            err_msg = str(exc)
            if not self._is_closing:
                self.after(0, lambda msg=err_msg: self._on_pipeline_error(msg))

    def _update_progress_ui(self, pct: float, msg: str) -> None:
        if self._is_closing:
            return
        self.progress_bar.set(pct)
        self.lbl_status.configure(text=msg)

    def _on_pipeline_success(self, result: PipelineResult) -> None:
        if self._is_closing:
            return
        self._last_result = result
        self.sidebar.set_running_state(False)
        self.progress_bar.set(1.0)
        elapsed = float(getattr(result, "elapsed_sec", 0.0))
        self.lbl_status.configure(
            text=f"Obliczenia zakończone pomyślnie w {elapsed:.2f} s. Model lider: {result.best_model_name}."
        )
        self._refresh_all_views(result)

    def _on_pipeline_cancelled(self) -> None:
        if self._is_closing:
            return
        self.sidebar.set_running_state(False)
        self.progress_bar.set(0.0)
        self.lbl_status.configure(text="Obliczenia zostały przerwane przez użytkownika.")

    def _on_pipeline_error(self, error_message: str) -> None:
        if self._is_closing:
            return
        self.sidebar.set_running_state(False)
        self.progress_bar.set(0.0)
        self.lbl_status.configure(text=f"Błąd potoku: {error_message}")
        self.sidebar.show_error(error_message)
        messagebox.showerror("Błąd potoku prognostycznego", error_message)

    # ------------------------------------------------------------------
    # AKTUALIZACJA KPI, WYKRESÓW I TABEL WYNIKÓW
    # ------------------------------------------------------------------

    def _render_initial_placeholders(self) -> None:
        self._embed_figure(
            "dm",
            self.dm_plot_host,
            create_empty_figure("Wykres testu Diebolda–Mariano pojawi się po zakończeniu obliczeń.", self._dark_mode),
        )
        self._embed_figure(
            "forecast",
            self.forecast_plot_host,
            create_empty_figure("Wybierz dane CSV i uruchom potok, aby zobaczyć prognozę.", self._dark_mode),
        )
        self._embed_figure(
            "ablation",
            self.ablation_plot_host,
            create_empty_figure("Analiza ablacji cech pojawi się po zakończeniu obliczeń.", self._dark_mode),
        )
        self._embed_figure(
            "amdahl",
            self.amdahl_plot_host,
            create_empty_figure("Benchmark LPT oraz krzywa prawa Amdahla pojawią się po obliczeniach.", self._dark_mode),
        )
        self._embed_figure("efficiency", self.efficiency_plot_host, create_empty_figure("T(p), S(p), E(p) pojawią się po obliczeniach.", self._dark_mode, figsize=(9.5, 2.9)))
        self._embed_figure("importance", self.importance_plot_host, create_empty_figure("Istotność cech pojawi się po obliczeniach.", self._dark_mode))
        self._embed_figure("decomp", self.decomp_plot_host, create_empty_figure("Dekompozycja STL pojawi się po obliczeniach.", self._dark_mode))
        self._set_report_text("Brak wyników. Uruchom prognozowanie w panelu bocznym.")
        self._set_textbox(self.extended_report_box, "Brak wyników.")

    def _refresh_all_views(self, result: PipelineResult) -> None:
        self._update_kpi_cards(result)
        self._populate_selectors(result)
        self._redraw_forecast()
        self._redraw_importance()
        self._embed_figure("efficiency", self.efficiency_plot_host, create_efficiency_figure(result, dark_mode=self._dark_mode))
        self._embed_figure("decomp", self.decomp_plot_host, create_decomposition_figure(result, dark_mode=self._dark_mode))
        self._set_textbox(self.extended_report_box, self._format_extended_report(result))
        self.sidebar.set_export_enabled(True)
        self._embed_figure("dm", self.dm_plot_host, create_dm_figure(result, dark_mode=self._dark_mode))
        self._embed_figure(
            "ablation",
            self.ablation_plot_host,
            create_ablation_figure(result, dark_mode=self._dark_mode),
        )
        self._embed_figure(
            "amdahl",
            self.amdahl_plot_host,
            create_amdahl_figure(result, dark_mode=self._dark_mode),
        )
        self._set_report_text(self._format_models_and_dm_report(result))

    def _populate_selectors(self, result: PipelineResult) -> None:
        sids = getattr(result, "test_series_ids", None)
        values = hierarchy_choices(result)
        if sids is not None and len(sids):
            import numpy as _np

            uniq = _np.unique(_np.asarray(sids).astype(str))
            values += [str(u) for u in uniq[:500]]
        self.series_combo.configure(values=values)
        self.series_var.set(values[0])
        tables = getattr(result, "feature_importance", {}) or {}
        names = list(tables) or [""]
        self.importance_combo.configure(values=names)
        metrics = getattr(result, "models_metrics", {}) or {}
        best_ml = min(names, key=lambda n: metrics.get(n, {}).get("Val_RMSE", float("inf")))
        self.importance_var.set(best_ml)

    def _redraw_forecast(self) -> None:
        if self._last_result is None:
            return
        choice, method = self.series_var.get(), self.method_var.get()
        fig = None
        if choice != TOTAL_LABEL or method != HIER_METHODS[0]:
            try:
                fig = create_hierarchy_figure(self._last_result, choice, method, dark_mode=self._dark_mode)
            except Exception:
                fig = None
        if fig is None:
            fig = create_forecast_figure(self._last_result, dark_mode=self._dark_mode, selected_series=choice)
        self._embed_figure("forecast", self.forecast_plot_host, fig)

    def _redraw_importance(self) -> None:
        if self._last_result is None:
            return
        self._embed_figure(
            "importance",
            self.importance_plot_host,
            create_importance_figure(
                self._last_result, model_name=self.importance_var.get() or None, dark_mode=self._dark_mode
            ),
        )

    def _export_report(self) -> None:
        if self._last_result is None:
            messagebox.showinfo("Eksport raportu", "Najpierw uruchom prognozowanie.")
            return
        from tkinter import filedialog

        target = filedialog.askdirectory(title="Wybierz katalog docelowy raportu")
        if not target:
            return
        try:
            info = export_full_report(self._last_result, target)
        except Exception as exc:
            messagebox.showerror("Eksport raportu", str(exc))
            return
        self.lbl_status.configure(text=f"Raport zapisano w: {info['dir']} ({len(info['files'])} plików).")
        messagebox.showinfo("Eksport raportu", f"Zapisano {len(info['files'])} plików w:\n{info['dir']}")

    def _update_kpi_cards(self, result: PipelineResult) -> None:
        best_name = str(getattr(result, "best_model_name", "—"))
        metrics: Dict[str, float] = getattr(result, "best_metrics", {}) or {}
        interm: Dict[str, Any] = getattr(result, "intermittency_stats", {}) or {}
        amdahl: Dict[str, Any] = getattr(result, "amdahl_lpt_results", {}) or {}
        elapsed = float(getattr(result, "elapsed_sec", 0.0))

        # KPI 1: Lider
        self._kpi_values[0].configure(text=best_name)
        self._kpi_subtitles[0].configure(text=f"Czas pełnego potoku: {elapsed:.2f} s")

        # KPI 2: Błąd RMSE / WAPE
        rmse = metrics.get("RMSE", float("nan"))
        wape = metrics.get("WAPE", float("nan"))
        mae = metrics.get("MAE", float("nan"))
        self._kpi_values[1].configure(text=f"{rmse:.2f}  ({wape:.1f}%)")
        self._kpi_subtitles[1].configure(
            text=f"MAE: {mae:.2f}  |  MAPE: {metrics.get('MAPE', 0.0):.1f}%  |  R²: {metrics.get('R2', 0.0):.3f}"
        )

        # KPI 3: Klasa popytu
        demand_type = str(interm.get("demand_type", "—"))
        adi = float(interm.get("adi", 0.0))
        cv2 = float(interm.get("cv2", 0.0))
        self._kpi_values[2].configure(text=demand_type.split(" ")[0])
        self._kpi_subtitles[2].configure(text=f"ADI: {adi:.2f}  |  CV²: {cv2:.2f}")

        # KPI 4: Skalowalność Amdahl / LPT
        speedups: List[float] = amdahl.get("empirical_speedup", [])
        workers: List[int] = amdahl.get("worker_counts", [])
        serial_s = float(amdahl.get("serial_fraction_s", 0.0))
        if speedups and workers:
            self._kpi_values[3].configure(text=f"{max(speedups):.2f}x (P={max(workers)})")
            self._kpi_subtitles[3].configure(
                text=f"Ułamek sekw. s={serial_s:.2f} | Limit={1.0 / max(serial_s, 1e-6):.2f}x"
            )

    def _embed_figure(self, key: str, host: ctk.CTkFrame, fig: Figure) -> None:
        # Usunięcie poprzedniego płótna i paska narzędzi, aby uniknąć wycieków pamięci
        if key in self._toolbars:
            try:
                self._toolbars[key].destroy()
            except Exception:
                pass
            del self._toolbars[key]

        if key in self._canvases:
            try:
                self._canvases[key].get_tk_widget().destroy()
            except Exception:
                pass
            del self._canvases[key]

        for child in host.winfo_children():
            child.destroy()

        canvas = FigureCanvasTkAgg(fig, master=host)
        canvas.draw()
        widget = canvas.get_tk_widget()
        widget.pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(canvas, host, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=tk.X, side=tk.BOTTOM)

        self._canvases[key] = canvas
        self._toolbars[key] = toolbar

    def _set_report_text(self, text: str) -> None:
        self._set_textbox(self.models_report_box, text)

    @staticmethod
    def _set_textbox(box: ctk.CTkTextbox, text: str) -> None:
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", text)
        box.configure(state="disabled")

    @staticmethod
    def _format_extended_report(result: PipelineResult) -> str:
        L: List[str] = []
        bar = "=" * 94
        am = getattr(result, "amdahl_lpt_results", {}) or {}
        L += [bar, "1. WALIDACJA KRZYŻOWA PO CZASIE (foldy rozszerzające się, okno = horyzont)", bar]
        cv = getattr(result, "cv_metrics", None)
        if cv is not None and len(cv):
            L.append(f"{'Model':<26} | {'fold':>4} | {'n_train':>9} | {'MAE':>9} | {'RMSE':>9} | {'WAPE [%]':>9}")
            for r in cv.itertuples(index=False):
                L.append(f"{r.model:<26} | {r.fold:>4} | {r.n_train:>9} | {r.MAE:>9.3f} | {r.RMSE:>9.3f} | {r.WAPE:>9.2f}")
        else:
            L.append("Brak wyników CV (brak modeli ML).")

        L += ["", bar, "2. METRYKI HIERARCHICZNE (jednostkowo, kategorie, sklepy, suma)", bar]
        hm = getattr(result, "hierarchy_metrics", None)
        if hm is not None and len(hm):
            show = hm.groupby("level", sort=False).head(8) if "level" in hm.columns else hm.head(40)
            L.append(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
            L.append("(pełna tabela: eksport CSV 'metryki_hierarchia.csv')")
        else:
            L.append("Brak metryk hierarchicznych.")

        rc = getattr(result, "reconciliation_metrics", None)
        if rc is not None and len(rc):
            rolling_rc = "p_holm" in rc.columns
            nw = int(rc["n_windows"].max()) if "n_windows" in rc.columns else 1
            L += ["", "Uzgadnianie prognoz (bottom-up vs OLS / WLS struktura / WLS wariancja), "
                  + (f"WAPE [%] uśredniony po {nw} kroczących oknach:" if rolling_rc else "WAPE [%] na oknie testowym:")]
            L.append("Prognozy bazowe agregatów: wspólna metoda (sezonowy SES na zagregowanej historii); pełny MinT nie jest liczony.")
            piv = rc.pivot_table(index=["level", "model"], columns="method", values="WAPE", sort=False)
            order = [c for c in ("bottom-up", "OLS", "WLS struktura", "WLS wariancja") if c in piv.columns]
            L.append(piv[order].to_string(float_format=lambda v: f"{v:.2f}"))
            if rolling_rc:
                sig = rc[(rc["method"] != "bottom-up")]
                n_sig = int(sig["poprawa_istotna"].sum())
                L.append("")
                L.append(f"Istotna poprawa WAPE względem bottom-up (test t na różnicach z okien, jednostronny, Holm w obrębie poziomu): "
                         f"{n_sig} z {len(sig)} porównań.")
                if n_sig:
                    best = sig[sig["poprawa_istotna"]].sort_values("d_WAPE_vs_bottom_up").head(8)
                    for r in best.itertuples():
                        L.append(f"  {r.level} | {r.model} | {r.method}: ΔWAPE = {r.d_WAPE_vs_bottom_up:+.2f} p.p. (p Holm = {r.p_holm:.4f})")

        L += ["", bar, "3. ZAPASY I EFEKT BYCZEGO BICZA (polityka order-up-to)", bar]
        bw = getattr(result, "bullwhip", {}) or {}
        L.append(f"{'Model':<26} | {'BWE':>8} | {'beta [%]':>10} | {'SS (agreg.)':>12} | {'SS (suma SKU)':>14}")
        for n, v in bw.items():
            L.append(f"{n:<26} | {v.get('bullwhip_ratio', float('nan')):>8.3f} | {v.get('bullwhip_pct', float('nan')):>10.1f} | {v.get('safety_stock_aggregate', float('nan')):>12.2f} | {v.get('safety_stock_sku_sum', float('nan')):>14.2f}")

        L += ["", bar, "4. PROFIL RÓWNOLEGŁOŚCI T(p), S(p), E(p)", bar]
        for p, t, s_, e_, a in zip(
            am.get("worker_counts", []), am.get("empirical_times_sec", []),
            am.get("empirical_speedup", []), am.get("parallel_efficiency", []),
            am.get("amdahl_theoretical_speedup", []),
        ):
            L.append(f"p={p:>2} | T={t:>7.2f} s | S={s_:>5.2f} | E={e_:>5.2f} | S_Amdahl={a:>5.2f}")

        L += ["", bar, "5. WYKONALNOŚĆ (T ≤ T_max), PAMIĘĆ RAM I CZYSZCZENIE DANYCH", bar]
        f = getattr(result, "feasibility", {}) or {}
        L.append(f"T_max={f.get('tmax_sec')} | T={f.get('elapsed_sec', 0.0):.1f} s | spełnione: {f.get('feasible')}")
        mr = getattr(result, "memory_report", {}) or {}
        L.append(f"RAM: limit={mr.get('ram_limit_gb')} GB | szczyt RSS={mr.get('peak_rss_gb', 0.0):.2f} GB | w limicie: {mr.get('within_limit')}")
        cr = getattr(result, "cleaning_report", {}) or {}
        L.append(
            f"Czyszczenie: braki uzupełnione={cr.get('missing_target_imputed')} | odstające winsoryzowane="
            f"{cr.get('outliers_winsorized')} ({cr.get('outlier_share_pct', 0.0):.2f}%) | metoda={cr.get('outlier_method')}"
        )
        st = getattr(result, "stage_timings", {}) or {}
        if st:
            L += ["", "Czas etapów [s]:"] + [f"  {k:<48} {v:>8.2f}" for k, v in st.items()]
        notes = getattr(result, "notes", []) or []
        if notes:
            L += ["", "Uwagi:"] + [f"  - {n}" for n in notes]
        return "\n".join(L)

    @staticmethod
    def _format_models_and_dm_report(result: PipelineResult) -> str:
        lines: List[str] = []
        models_metrics: Dict[str, Dict[str, float]] = getattr(result, "models_metrics", {}) or {}
        models_params: Dict[str, Dict[str, Any]] = getattr(result, "models_params", {}) or {}
        data_summary: Dict[str, Any] = getattr(result, "data_summary", {}) or {}

        lines.append("=" * 94)
        lines.append("1. RANKING MODELI PROGNOSTYCZNYCH (ZBIÓR WALIDACYJNY / TESTOWY)")
        lines.append("=" * 94)
        header = f"{'Model':<30} | {'RMSE':>9} | {'MAE':>9} | {'MAPE [%]':>9} | {'WAPE [%]':>9} | {'sMAPE':>8} | {'R²':>7} | {'Bias':>8}"
        lines.append(header)
        lines.append("-" * 94)

        sorted_models = sorted(
            models_metrics.items(),
            key=lambda kv: kv[1].get("RMSE", float("inf")),
        )
        for name, m in sorted_models:
            tag = " *" if name == result.best_model_name else ""
            lines.append(
                f"{(name + tag):<30} | "
                f"{m.get('RMSE', 0.0):>9.3f} | "
                f"{m.get('MAE', 0.0):>9.3f} | "
                f"{m.get('MAPE', 0.0):>9.2f} | "
                f"{m.get('WAPE', 0.0):>9.2f} | "
                f"{m.get('sMAPE', 0.0):>8.2f} | "
                f"{m.get('R2', 0.0):>7.3f} | "
                f"{m.get('Bias', 0.0):>8.3f}"
            )
        lines.append("-" * 94)
        lines.append("* lider = najniższy RMSE na wspólnej próbie wszystkich kroczących okien (jedno kryterium: RMSE); tabela: metryki okna testowego.\n")

        lines.extend(dm_text_lines(result))

        lines.append("=" * 94)
        lines.append("3. PODSUMOWANIE DANYCH WEJŚCIOWYCH I HIPERPARAMETRÓW MODELI")
        lines.append("=" * 94)
        lines.append(
            f"Liczba plików CSV: {data_summary.get('n_files', '—')} | "
            f"Wiersze po scaleniu: {data_summary.get('n_rows', '—')} | "
            f"Cechy macierzy X: {len(getattr(result, 'feature_names', []))}"
        )
        for name, params in models_params.items():
            hp = {k: v for k, v in params.items() if not str(k).startswith("_")}
            lines.append(f"• {name}: {hp}")
            if "_n_trials" in params:
                gain = params.get("_tuning_gain_pct")
                gain_txt = f"{gain:+.2f}%" if isinstance(gain, (int, float)) and gain == gain else "brak (bez przebiegu bazowego)"
                lines.append(
                    f"    strojenie: {params.get('_n_trials')} prób (w tym {params.get('_n_startup_trials')} losowych startowych TPE), "
                    f"kryterium CV={str(params.get('_tuning_metric', '')).upper()}; "
                    f"CV domyślne={params.get('_cv_score_default', float('nan')):.4f}, "
                    f"CV po strojeniu={params.get('_cv_score_tuned', float('nan')):.4f}, zysk={gain_txt}"
                    + (f"; prób z rozbieżnym wynikiem (NaN/inf, ukaranych): {params.get('_n_nan_trials')}"
                       if params.get("_n_nan_trials") else "")
                )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # ZMIANA MOTYWU I BEZPIECZNE ZAMYKANIE APLIKACJI
    # ------------------------------------------------------------------

    def _on_theme_changed(self, dark_mode: bool) -> None:
        self._dark_mode = dark_mode
        ctk.set_appearance_mode("dark" if dark_mode else "light")
        palette = get_palette(dark_mode)

        self.configure(fg_color=palette["app_bg"])
        self.sidebar.configure(fg_color=palette["sidebar_bg"])
        self.sidebar.apply_theme(dark_mode)
        self.tabview.configure(fg_color=palette["card_bg"], border_color=palette["border"])
        for box in (self.models_report_box, self.extended_report_box):
            box.configure(
                fg_color=palette["input_bg"],
                text_color=palette["fg"],
                border_color=palette["border"],
            )

        for card, lbl_t, lbl_v, lbl_s in zip(
            self._kpi_cards, self._kpi_titles, self._kpi_values, self._kpi_subtitles
        ):
            card.configure(fg_color=palette["card_bg"], border_color=palette["border"])
            lbl_t.configure(text_color=palette["muted"])
            lbl_v.configure(text_color=palette["fg"])
            lbl_s.configure(text_color=palette["primary"])

        if self._last_result is not None:
            self._refresh_all_views(self._last_result)
        else:
            self._render_initial_placeholders()

    def _on_close(self) -> None:
        self._is_closing = True
        self._cancel_event.set()
        for canvas in list(self._canvases.values()):
            try:
                canvas.get_tk_widget().destroy()
            except Exception:
                pass
        self._canvases.clear()
        self._toolbars.clear()
        self.destroy()