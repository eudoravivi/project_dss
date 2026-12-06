"""
Warstwa logiki operacyjnej (Forecasting Engine) dla systemu DSS.

Zawiera:
- ForecastingPipelineService: główny orkiestrator potoku prognozowania.
- Diagnostykę szeregów (Syntetos-Boylan: ADI, CV^2) liczoną oddzielnie per szereg (series_id)
  z uzupełnieniem brakujących dat zerami, aby uniknąć zniekształcenia na panelach.
- Modele jednowymiarowe (Croston/SBA, SARIMAX, Seasonal Naive) estymowane per szereg (series_id)
  w kroczącym protokole h-kroków naprzód (sprawiedliwe porównanie z modelami ML).
- Modele ML z optymalizacją Optuna (RandomForest, XGBoost, LightGBM; metryka strojenia RMSE), walidacją krzyżową po czasie (PanelTimeSeriesSplit), stratą Tweedie (XGB/LGBM),
  aktywnym subsample_freq dla LightGBM oraz przedziałami ufności opartymi o reszty Out-of-Fold.
- Selekcję lidera na wydzielonym zbiorze walidacyjnym (brak wycieku selekcji na zbiór testowy).
- Test statystyczny Diebold-Mariano (DM) z poprawką HLN liczony na szeregu czasowym
  zagregowanych dziennych różnic strat z rzeczywistym horyzontem h.
- Analizę ablacji grup cech (Feature Ablation) z jawnym wskazaniem ocenianego modelu ML.
- Benchmark równoległości z rzeczywistym przydziałem zadań LPT (assignments) i estymacją Amdahla.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import heapq
import inspect
import logging
import math
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import mean_tweedie_deviance

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    HAS_STATSMODELS = True
except ImportError:
    SARIMAX = None  # type: ignore
    HAS_STATSMODELS = False

try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    optuna = None  # type: ignore
    HAS_OPTUNA = False

try:
    import xgboost as xgb

    HAS_XGBOOST = True
except ImportError:
    xgb = None  # type: ignore
    HAS_XGBOOST = False

try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except ImportError:
    lgb = None  # type: ignore
    HAS_LIGHTGBM = False

try:
    import sklearn

    RF_NAN_OK = tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 4)
except Exception:  # pragma: no cover
    RF_NAN_OK = False

from .analysis import feature_importance_table, stl_decompose_aggregate
from .baselines import compute_baseline_predictions, residual_interval
from .data_cleaning import CleaningConfig, clean_panel
from .data_loader import MultiCSVDataLoader
from .datasets import DatasetBundle
from .feature_pipeline import build_features_strict, effective_horizon
from .hierarchy import evaluate_hierarchy, evaluate_reconciliation, evaluate_reconciliation_rolling
from .inventory import bullwhip_analysis, service_level_validation
from .models import (
    FIXED_HORIZON_DAYS,
    PipelineConfig,
    PipelineResult,
    effective_max_series,
    effective_sampling_seed,
)
from .parallel import PipelineCancelledError, ResourceMonitor
from .persistence import ModelStore
from .sarimax_worker import fit_series as sarimax_fit_series
from .validation import PanelTimeSeriesSplit, subsample_rows


ProgressCallback = Callable[[float, str], None]


@dataclass
class ModelEvaluation:
    """Wewnętrzny kontener wyników pojedynczego modelu."""

    name: str
    y_true: np.ndarray
    y_pred: np.ndarray
    lower_ci: np.ndarray
    upper_ci: np.ndarray
    metrics: Dict[str, float]
    val_rmse: float = float("inf")
    params: Dict[str, Any] = field(default_factory=dict)
    train_time_sec: float = 0.0
    fitted_estimator: Any = None
    cv_rows: List[Dict[str, Any]] = field(default_factory=list)
    importance: Optional[pd.DataFrame] = None
    is_baseline: bool = False


class ForecastingPipelineService:
    """
    Serwis realizujący pełny cykl analityczno-prognostyczny wolny od wycieku danych:
    1. Wczytanie i scalenie plików CSV (MultiCSVDataLoader -> DatasetBundle).
    2. Budowa macierzy cech X wyłącznie z dostępnych kolumn (build_features_strict).
    3. Chronologiczny podział po dacie na: train_core -> validation -> test.
    4. Diagnostyka Syntetos-Boylan (ADI, CV^2) liczona per szereg (series_id).
    5. Ewaluacja Croston/SBA, SARIMAX (AIC przy stałym rzędzie różnicowania) oraz ML (Optuna)
       w jednakowym protokole h-kroków naprzód.
    6. Wybór lidera na zbiorze walidacyjnym; końcowa ocena i test DM na nietkniętym zbiorze testowym.
    7. Analiza ablacji grup cech oraz benchmark równoległości oparty o harmonogram LPT.
    """

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    # ------------------------------------------------------------------
    # GŁÓWNY PUNKT WEJŚCIA POTOKU
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _stage(self, name: str):
        """Mierzy czas etapu potoku (profil czasowy etapów raportowany w wyniku i eksporcie CSV)."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            timings = getattr(self, "_timings", None)
            if timings is not None:
                timings[name] = timings.get(name, 0.0) + (time.perf_counter() - t0)

    def run(
        self,
        config: PipelineConfig,
        progress_callback: Optional[ProgressCallback] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> PipelineResult:
        """Uruchamia kompletny potok prognostyczny i zwraca obiekt PipelineResult."""
        self._timings: Dict[str, float] = {}
        self._notes: List[str] = []
        return self._run_impl(config, progress_callback, cancel_event)

    def _run_impl(
        self,
        config: PipelineConfig,
        progress_callback: Optional[ProgressCallback],
        cancel_event: Optional[threading.Event],
    ) -> PipelineResult:
        t_pipeline_start = time.perf_counter()

        def report(pct: float, msg: str) -> None:
            self._check_cancelled(cancel_event)
            self.logger.info("[%.0f%%] %s", pct * 100.0, msg)
            if progress_callback is not None:
                progress_callback(max(0.0, min(1.0, pct)), msg)

        n_threads = self._resolve_selected_threads(config)
        requested_h = int(getattr(config, "forecast_horizon", FIXED_HORIZON_DAYS) or FIXED_HORIZON_DAYS)
        test_ratio = float(getattr(config, "test_ratio", 0.20))
        ram_limit = float(getattr(config, "ram_limit_gb", 4.0))
        monitor = ResourceMonitor(ram_limit, self.logger)
        monitor.snapshot("start")
        notes = self._notes

        report(0.03, "Inicjalizacja potoku i ładowanie plików CSV...")
        with self._stage("1. Wczytanie i scalenie CSV"):
            bundle, data_summary = self._load_and_prepare_data(config)
        monitor.enforce("po_wczytaniu")

        with self._stage("2. Szacunek zapotrzebowania na RAM"):
            self._apply_memory_budget(bundle, config, data_summary)

        # Granice podziału wyznaczane z surowych dat — używane zarówno przez czyszczenie
        # (progi odstających tylko z historii), jak i podział train/val/test po budowie cech.
        df_raw = bundle.df
        max_len = int(df_raw.groupby("series_id", observed=True).size().max())
        horizon = effective_horizon(requested_h, max_len)
        if horizon != requested_h:
            notes.append(
                f"Horyzont skrócony z {requested_h} do {horizon} z powodu krótkiej historii (max {max_len} obs.)."
            )
        val_start, test_start, step_days = self._compute_split_boundaries(df_raw["date"], horizon)
        h_steps = max(1, int(math.ceil(horizon / step_days)))

        # Strojenie i uczenie startowe kończą się PRZED najstarszym kroczącym oknem ewaluacyjnym:
        # hiperparametry nie widzą okresu, na którym liczone są metryki, ranking i testy.
        n_req_roll = int(getattr(config, "rolling_windows", 10) or 0)
        if n_req_roll >= 2:
            _u = np.sort(pd.to_datetime(df_raw["date"]).unique())
            _i0 = int(np.searchsorted(_u, np.datetime64(pd.Timestamp(test_start)), side="left"))
            _nw = int(min(n_req_roll, (_i0 - 3 * h_steps) // max(1, h_steps) + 1))
            if _nw >= 2:
                _roll_start = pd.Timestamp(_u[_i0 - (_nw - 1) * h_steps])
                _rows_before = int((pd.to_datetime(df_raw["date"]) < _roll_start).sum())
                if _rows_before >= 1000 and _roll_start < pd.Timestamp(val_start):
                    notes.append(
                        f"Strojenie/uczenie startowe zakończone przed najstarszym z {_nw} kroczących okien "
                        f"({_roll_start.date()}); zbiór walidacyjny 28 dni nie jest używany do wyboru modelu."
                    )
                    val_start = _roll_start

        report(0.07, "Czyszczenie danych: braki, wartości odstające (progi tylko z historii)...")
        with self._stage("3. Czyszczenie danych"):
            clean_cfg = CleaningConfig(
                outlier_method=str(getattr(config, "outlier_method", "iqr")),
                imputation=str(getattr(config, "imputation_method", "seasonal_ffill")),
                season_steps=max(1, int(round(7 / step_days))),
            )
            bundle.df, cleaning_report = clean_panel(bundle.df, fit_end=val_start, cfg=clean_cfg)
        gc.collect()
        monitor.snapshot("po_czyszczeniu")
        self._check_cancelled(cancel_event)

        report(0.12, "Budowa macierzy cech (opóźnienia ≥ h, okna kroczące, kalendarz, dekompozycja)...")
        with self._stage("4. Inżynieria cech"):
            meta_df, X, y, timestamps, series_ids, feature_groups = self._extract_features_and_target(
                bundle=bundle,
                config=config,
                n_workers=n_threads,
                ram_limit_gb=ram_limit,
                cancel_event=cancel_event,
            )
        horizon = int(getattr(bundle, "horizon", horizon))
        h_steps = max(1, int(math.ceil(horizon / step_days)))
        monitor.enforce("po_cechach")

        # Podział chronologiczny: dane posortowane po dacie => maski są ciągłymi blokami
        ts_pd = pd.Series(pd.to_datetime(timestamps))
        train_mask = (ts_pd < val_start).to_numpy()
        val_mask = ((ts_pd >= val_start) & (ts_pd < test_start)).to_numpy()
        test_mask = (ts_pd >= test_start).to_numpy()
        full_train_mask = (ts_pd < test_start).to_numpy()
        n_core, n_full = int(train_mask.sum()), int(full_train_mask.sum())
        if n_core < 10 or int(test_mask.sum()) < 1 or int(val_mask.sum()) < 1:
            raise ValueError("Zbyt mało obserwacji do podziału na zbiory treningowy / walidacyjny / testowy.")

        # Widoki (bez kopii) na bloki posortowanej macierzy cech — oszczędność RAM
        X_train_core, y_train_core = X.iloc[:n_core], y[:n_core]
        X_val, y_val = X.iloc[n_core:n_full], y[n_core:n_full]
        X_full_train, y_full_train = X.iloc[:n_full], y[:n_full]
        X_test, y_test = X.iloc[n_full:], y[n_full:]

        ts_train_core, ts_full_train, ts_test = timestamps[:n_core], timestamps[:n_full], timestamps[n_full:]
        sid_full_train, sid_test = series_ids[:n_full], series_ids[n_full:]

        intermittency = self._analyze_intermittency_panel(
            y=y_full_train,
            timestamps=ts_full_train,
            series_ids=sid_full_train,
        )
        report(
            0.18,
            f"Diagnostyka popytu (per SKU, n={intermittency['n_series']}): "
            f"dominująca klasa={intermittency['demand_type']} "
            f"(mediana ADI={intermittency['adi']:.2f}, mediana CV²={intermittency['cv2']:.2f})",
        )

        evaluations: Dict[str, ModelEvaluation] = {}
        enabled_models = self._resolve_enabled_models(config)

        # 0. Modele referencyjne: Naive y[t-h], MA7, SES
        base_kinds = [k for k in ("naive", "ma7", "ses") if k in enabled_models]
        if base_kinds:
            report(0.21, "Modele referencyjne: Naive (y[t-h]), średnia krocząca MA7, SES...")
            with self._stage("5a. Modele referencyjne"):
                evaluations.update(
                    self._evaluate_baselines(
                        y=y,
                        timestamps=timestamps,
                        series_ids=series_ids,
                        h_steps=h_steps,
                        step_days=step_days,
                        kinds=base_kinds,
                        train_mask=train_mask,
                        val_mask=val_mask,
                        test_mask=test_mask,
                        full_train_mask=full_train_mask,
                    )
                )

        # 1. Croston / SBA
        if "croston" in enabled_models:
            report(0.24, "Trenowanie modelu Croston / SBA (per szereg, h-step ahead)...")
            with self._stage("5b. Croston / SBA"):
                evaluations["Croston (SBA)"] = self._fit_predict_croston_panel(
                    y_all=y,
                    timestamps=timestamps,
                    series_ids=series_ids,
                    val_mask=val_mask,
                    test_mask=test_mask,
                    horizon=h_steps,
                    alpha=float(getattr(config, "croston_alpha", 0.15)),
                    use_sba=True,
                )

        # 2. SARIMAX
        if "sarimax" in enabled_models:
            report(0.34, "Estymacja SARIMAX per szereg i selekcja rzędów wg AIC...")
            with self._stage("5c. SARIMAX"):
                sarimax_ev = self._fit_predict_sarimax_panel(
                    y_all=y,
                    X_all=X,
                    timestamps=timestamps,
                    series_ids=series_ids,
                    train_core_mask=train_mask,
                    val_mask=val_mask,
                    full_train_mask=full_train_mask,
                    test_mask=test_mask,
                    horizon=h_steps,
                    seasonal_period=int(getattr(config, "seasonal_period", 7)),
                    n_threads=n_threads,
                    cancel_event=cancel_event,
                    fit_window=int(getattr(config, "sarimax_fit_window", 0)),
                )
            evaluations[sarimax_ev.name] = sarimax_ev
        monitor.snapshot("po_modelach_statystycznych")

        # 3. Modele ML (Optuna + Tweedie + walidacja czasowa)
        raw_trials = getattr(config, "n_trials", None)
        if raw_trials is None:
            raw_trials = getattr(config, "optuna_trials", 15)
        n_trials = int(raw_trials)
        if 0 < n_trials < 20:
            notes.append(
                f"Budżet strojenia Optuna ({n_trials} prób) jest mały: TPE wymaga losowej inicjalizacji "
                f"({max(3, min(10, n_trials // 3))} prób startowych), więc przy tak niewielu próbach wynik jest bliski "
                "przeszukiwaniu losowemu. Do prac badawczych zalecane >= 20 (najlepiej 60) prób oraz przebieg bazowy (0 prób)."
            )
        random_state = int(getattr(config, "random_state", 42))
        cv_splits = 5  # stała liczba foldów walidacji krzyżowej po czasie
        tuning_max_rows = int(getattr(config, "tuning_max_rows", 200_000))

        store = ModelStore(getattr(config, "model_store_dir", None))
        dataset_label = str(getattr(config, "dataset_label", "custom_csv"))
        stored_params: Dict[str, Any] = {}
        retrained = False
        if bool(getattr(config, "retrain", False)):
            meta = store.load_latest_meta(dataset_label)
            if meta and meta.get("models_params"):
                stored_params = meta["models_params"]
                retrained = True
                notes.append(
                    f"Retrening: użyto hiperparametrów zapisanych {meta.get('created_at', '?')} (strojenie Optuna pominięte)."
                )
            else:
                notes.append("Retrening: brak zapisanego modelu — wykonano pełne strojenie.")

        ml_specs = [
            ("rf", "Random Forest (Optuna)", 0.48),
            ("xgboost", "XGBoost (Optuna)", 0.60),
            ("lightgbm", "LightGBM (Optuna)", 0.72),
        ]
        for key, display_name, pct in ml_specs:
            if key in enabled_models:
                self._check_cancelled(cancel_event)
                fixed = stored_params.get(display_name) if retrained else None
                report(
                    pct,
                    f"{'Retrening' if fixed else 'Optymalizacja hiperparametrów Optuna'}: "
                    f"{display_name} (wątki={n_threads})...",
                )
                with self._stage(f"5d. {display_name}"):
                    ev = self._fit_predict_ml_optuna(
                        model_key=key,
                        display_name=display_name,
                        X_train_core=X_train_core,
                        y_train_core=y_train_core,
                        ts_train_core=ts_train_core,
                        X_val=X_val,
                        y_val=y_val,
                        X_full_train=X_full_train,
                        y_full_train=y_full_train,
                        ts_full_train=ts_full_train,
                        X_test=X_test,
                        y_test=y_test,
                        horizon_steps=h_steps,
                        cv_splits=cv_splits,
                        tuning_max_rows=tuning_max_rows,
                        n_trials=n_trials,
                        n_threads=n_threads,
                        random_state=random_state,
                        fixed_params=fixed,
                        cancel_event=cancel_event,
                    )
                if ev is not None:
                    evaluations[display_name] = ev
                monitor.enforce(f"po_{key}")

        if not evaluations:
            evaluations["Seasonal Naive"] = self._fit_predict_seasonal_naive_panel(
                y_all=y,
                timestamps=timestamps,
                series_ids=series_ids,
                val_mask=val_mask,
                test_mask=test_mask,
                horizon=h_steps,
                season_length=int(getattr(config, "seasonal_period", 7)),
            )

        best_model_name = min(evaluations.keys(), key=lambda m: evaluations[m].val_rmse)
        best_eval = evaluations[best_model_name]

        # 4. Test Diebold-Mariano
        report(0.80, f"Test Diebold-Mariano (h={h_steps}) na nietkniętym zbiorze testowym...")
        with self._stage("6. Test Diebolda-Mariano"):
            dm_results = self._run_diebold_mariano_comparisons(
                evaluations=evaluations,
                champion_name=best_model_name,
                test_timestamps=ts_test,
                horizon=h_steps,
            )

        # 4b. Kroczące okna testowe (moc statystyczna testów: wiele okien zamiast jednego)
        rolling_results: Dict[str, Any] = {}
        ss_calibration: Optional[Dict[str, pd.DataFrame]] = None
        if int(getattr(config, "rolling_windows", 10) or 0) >= 2:
            report(0.83, "Kroczące okna testowe: ponowne dopasowanie modeli i testy istotności...")
            with self._stage("6b. Kroczące okna testowe"):
                try:
                    rolling_results = self._run_rolling_origin_evaluation(
                        evaluations=evaluations, X=X, y=y, timestamps=timestamps, series_ids=series_ids,
                        n_full=n_full, test_start=test_start, h_steps=h_steps, step_days=step_days,
                        config=config, cancel_event=cancel_event, random_state=random_state,
                        n_threads=n_threads, hier_meta=self._hier_meta(meta_df, n_full, series_ids), tuning_end=val_start,
                    )
                except PipelineCancelledError:
                    raise
                except Exception as exc:
                    self.logger.warning("Kroczące okna testowe pominięte: %s", exc)
                    notes.append(f"Kroczące okna testowe pominięte: {exc}")
                    rolling_results = {}
            if not rolling_results.get("n_windows"):
                why = rolling_results.get("reason") or "błąd lub wyłączenie ewaluacji kroczącej"
                self.logger.warning("Test DM POMINIĘTY (brak kroczących okien): %s", why)
                notes.append(f"Test DM pominięty: brak kroczących okien ({why}).")
                rolling_results = {**rolling_results, "reason": why}
            monitor.enforce("po_kroczacych_oknach")
        # Wybór lidera: RMSE z kroczących okien (zamiast pojedynczego okna walidacyjnego), gdy są dostępne
        leader_basis = "walidacja (pojedyncze okno 28 dni) — brak kroczących okien"
        if rolling_results and rolling_results.get("champion") in evaluations:
            best_model_name = rolling_results["champion"]
            best_eval = evaluations[best_model_name]
            leader_basis = f"RMSE na {rolling_results.get('n_windows')} kroczących oknach"
        else:
            notes.append("Lider wybrany wg RMSE z pojedynczego okna walidacyjnego (brak kroczących okien).")
        ss_calibration = rolling_results.pop("_calibration", None) if rolling_results else None
        bullwhip_pooled = rolling_results.pop("_bullwhip_pooled", None) if rolling_results else None
        recon_roll_summary = rolling_results.pop("reconciliation_summary", None) if rolling_results else None
        recon_roll_windows = rolling_results.pop("reconciliation_per_window", None) if rolling_results else None

        # 5. Ablacja
        ablation_results: Dict[str, Any] = {}
        if bool(getattr(config, "use_ablation", True)):
            report(0.87, "Przeprowadzanie analizy ablacji grup cech...")
            with self._stage("7. Ablacja cech"):
                ablation_results = self._run_feature_ablation(
                    evaluations=evaluations,
                    best_eval=best_eval,
                    X_train=X_full_train,
                    y_train=y_full_train,
                    X_test=X_test,
                    y_test=y_test,
                    feature_groups=feature_groups,
                    n_threads=n_threads,
                    cancel_event=cancel_event,
                    max_rows=tuning_max_rows,
                    random_state=random_state,
                )

        # 6. Analizy rozszerzone: hierarchia, bullwhip, dekompozycja STL, istotność cech
        report(0.90, "Ewaluacja hierarchiczna, bullwhip i dekompozycja STL...")
        _cs_full = self._hier_cat_store_full(meta_df)
        cat_test = _cs_full[0][n_full:] if _cs_full is not None else None
        store_test = _cs_full[1][n_full:] if _cs_full is not None else None
        _has_cat = meta_df is not None and "group_primary" in meta_df.columns
        preds_for_eval = {n: ev.y_pred for n, ev in evaluations.items()}
        with self._stage("8. Hierarchia / bullwhip / STL"):
            try:
                hierarchy_df = evaluate_hierarchy(
                    y_test, preds_for_eval, ts_test, categories=cat_test if _has_cat else None, stores=store_test
                )
            except Exception as exc:  # raport pomocniczy nie może zatrzymać potoku
                self.logger.warning("Ewaluacja hierarchiczna pominięta: %s", exc)
                hierarchy_df = None
            reconciliation_df = None
            hierarchy_nodes = None
            try:
                if cat_test is not None and store_test is not None:
                    _full_cat, _full_store = _cs_full
                    _sid_all = np.asarray(series_ids).astype(str)
                    _hist = pd.DataFrame({
                        "date": pd.to_datetime(timestamps[:n_full]), "sid": _sid_all[:n_full],
                        "store": _full_store[:n_full], "cat": _full_cat[:n_full], "y": np.asarray(y, float)[:n_full],
                    })
                    _test = pd.DataFrame({
                        "date": pd.to_datetime(ts_test), "sid": _sid_all[n_full:],
                        "store": _full_store[n_full:], "cat": _full_cat[n_full:], "y": np.asarray(y_test, float),
                    })
                    reconciliation_df, hierarchy_nodes = evaluate_reconciliation(
                        _hist, _test, preds_for_eval, return_nodes=True)
            except Exception as exc:
                self.logger.warning("Uzgadnianie prognoz hierarchicznych pominięte: %s", exc)
            if recon_roll_summary is not None:
                reconciliation_df = recon_roll_summary
            lead_steps = max(1, int(round(float(getattr(config, "lead_time_days", 7)) / step_days)))
            try:
                bullwhip = bullwhip_analysis(
                    ts_test, sid_test, y_test, preds_for_eval, lead_time_steps=lead_steps,
                    calibration=ss_calibration,
                    service_level=float(getattr(config, "service_level", 0.95)),
                )
            except Exception as exc:
                self.logger.warning("Analiza bullwhip pominięta: %s", exc)
                bullwhip = {}
            # BWE i beta% z ciągłego szeregu wszystkich kroczących okien (K*h dni); wartości z okna testowego
            # zachowane w polach *_test_window. Zapas bezpieczeństwa pozostaje liczony jak dotąd (okno testowe).
            if bullwhip_pooled:
                for _name, _bp in bullwhip_pooled.items():
                    _b = bullwhip.get(_name)
                    if not isinstance(_b, dict) or not isinstance(_bp, dict):
                        continue
                    for _k in ("bullwhip_ratio", "bullwhip_pct", "bullwhip_ratio_flat"):
                        _b[_k + "_test_window"] = _b.get(_k)
                        _b[_k] = _bp.get(_k)
                    _b["bwe_n_days"] = _bp.get("n_days")
                    _b["bwe_basis"] = "wszystkie kroczące okna"
            try:
                decomposition = stl_decompose_aggregate(
                    ts_full_train, y_full_train, period=max(2, int(round(7 / step_days)) if step_days < 7 else 52)
                )
            except Exception as exc:
                self.logger.warning("Dekompozycja STL pominięta: %s", exc)
                decomposition = None

        cv_frames = [pd.DataFrame(ev.cv_rows) for ev in evaluations.values() if ev.cv_rows]
        cv_metrics = pd.concat(cv_frames, ignore_index=True) if cv_frames else None
        feature_importance = {
            n: ev.importance for n, ev in evaluations.items() if ev.importance is not None
        }

        # 7. Benchmark równoległości LPT + Amdahl
        report(0.93, "Pomiar szeregowania LPT i krzywych T(p), S(p), E(p) (Amdahl)...")
        with self._stage("9. Benchmark LPT / Amdahl"):
            amdahl_lpt_results = self._run_lpt_amdahl_benchmark(
                df_merged=meta_df,
                X=X_full_train,
                y=y_full_train,
                config=config,
                cancel_event=cancel_event,
                group_values=sid_full_train,
                timestamps=ts_full_train,
                horizon_steps=h_steps,
                monitor=monitor,
            )

        # 8. Zapis modeli (cykl życia: retrening / aktualizacja)
        model_store_path: Optional[str] = None
        if bool(getattr(config, "save_models", True)):
            with self._stage("10. Zapis modeli"):
                try:
                    estimators = {
                        n: ev.fitted_estimator
                        for n, ev in evaluations.items()
                        if ev.fitted_estimator is not None and not ev.is_baseline and hasattr(ev.fitted_estimator, "predict")
                        and n.endswith("(Optuna)")
                    }
                    model_store_path = str(
                        store.save(
                            dataset_label,
                            estimators,
                            {
                                "models_params": {n: dict(ev.params) for n, ev in evaluations.items()},
                                "feature_names": list(X.columns),
                                "horizon": horizon,
                                "best_model": best_model_name,
                                "metrics": {n: ev.metrics for n, ev in evaluations.items()},
                                "dataset_label": dataset_label,
                            },
                        )
                    )
                except Exception as exc:
                    notes.append(f"Zapis modeli nie powiódł się: {exc}")

        total_elapsed = time.perf_counter() - t_pipeline_start
        monitor.snapshot("koniec")

        tmax = getattr(config, "tmax_sec", None)
        # Projekcja czasu całego potoku dla p wątków/procesów: czas etapów równoległych skalowany
        # zmierzonym przyspieszeniem etapu (z benchmarku na realnych etapach), reszta potoku szeregowo.
        stages_b = amdahl_lpt_results.get("stages") or {}
        bench_p = amdahl_lpt_results.get("worker_counts") or []

        def _speed_at(stage: Optional[Dict[str, Any]], p: int) -> float:
            if not stage or p not in stage["worker_counts"]:
                return 1.0
            return float(stage["empirical_speedup"][stage["worker_counts"].index(p)])

        t_sarimax = sum(ev.train_time_sec for n, ev in evaluations.items() if n.startswith("SARIMAX"))
        t_ml = sum(ev.train_time_sec for n, ev in evaluations.items() if n.endswith("(Optuna)"))
        t_rest = max(0.0, total_elapsed - t_sarimax - t_ml)
        p0 = min(bench_p, key=lambda q: abs(q - n_threads)) if bench_p else 1
        projected: Dict[int, float] = {}
        for p in bench_p:
            projected[int(p)] = (
                t_rest
                + t_sarimax * _speed_at(stages_b.get("sarimax"), p0) / max(_speed_at(stages_b.get("sarimax"), p), 1e-9)
                + t_ml * _speed_at(stages_b.get("model_training"), p0) / max(_speed_at(stages_b.get("model_training"), p), 1e-9)
            )
        feasibility: Dict[str, Any] = {
            "tmax_sec": tmax,
            "elapsed_sec": total_elapsed,
            "n_threads_used": n_threads,
            "feasible": (None if not tmax else bool(total_elapsed <= float(tmax))),
            "model_train_times_sec": {n: ev.train_time_sec for n, ev in evaluations.items()},
            "projected_pipeline_time_sec": projected,
            "min_p_meeting_tmax_projection": (
                next((p for p in bench_p if projected[int(p)] <= float(tmax)), None) if tmax else None
            ),
        }
        if tmax and not feasibility["feasible"]:
            notes.append(
                f"Przekroczono T_max: czas potoku {total_elapsed:.1f} s > {float(tmax):.1f} s "
                "(zmniejsz liczbę prób Optuna, liczbę szeregów lub włącz więcej wątków)."
            )

        memory_report = {
            "ram_limit_gb": ram_limit,
            "peak_rss_gb": monitor.peak_gb,  # proces główny + procesy potomne (pula SARIMAX)
            "peak_rss_gb_by_stage": {
                st_n: st.get("peak_rss_gb_by_p", {}) for st_n, st in (amdahl_lpt_results.get("stages") or {}).items()
            },
            "includes_child_processes": True,
            "snapshots_gb": dict(monitor.snapshots),
            "within_limit": bool(monitor.peak_gb <= ram_limit) if monitor.peak_gb > 0 else None,
        }

        # Zbiorcza tabela predykcji (eksport CSV)
        pred_df = pd.DataFrame({"date": ts_test, "series_id": sid_test, "y_true": y_test})
        if cat_test is not None:
            pred_df["category"] = cat_test
        if store_test is not None:
            pred_df["store"] = store_test
        for n, ev in evaluations.items():
            pred_df[n] = np.asarray(ev.y_pred, dtype=np.float32)

        report(
            1.0,
            f"Zakończono obliczenia w {total_elapsed:.2f} s. Lider ({leader_basis}): {best_model_name}.",
        )

        stage_timings = dict(self._timings)
        stage_timings["Razem"] = total_elapsed
        pipeline_result = self._build_pipeline_result(
            config=config,
            evaluations=evaluations,
            best_model_name=best_model_name,
            ts_train=ts_full_train,
            y_train=y_full_train,
            ts_test=ts_test,
            y_test=y_test,
            intermittency=intermittency,
            dm_results=dm_results,
            ablation_results=ablation_results,
            amdahl_lpt_results=amdahl_lpt_results,
            data_summary=data_summary,
            feature_names=list(X.columns),
            elapsed_sec=total_elapsed,
            extra={
                "feature_importance": feature_importance,
                "cv_metrics": cv_metrics,
                "hierarchy_metrics": hierarchy_df,
                "reconciliation_metrics": reconciliation_df,
                "cleaning_report": cleaning_report,
                "decomposition": decomposition,
                "bullwhip": bullwhip,
                "stage_timings": stage_timings,
                "feasibility": feasibility,
                "memory_report": memory_report,
                "predictions_df": pred_df,
                "model_store_path": model_store_path,
                "retrained": retrained,
                "effective_horizon": horizon,
                "notes": list(notes),
                "test_series_ids": sid_test,
                "test_categories": cat_test,
                "test_stores": store_test,
                "train_series_ids": sid_full_train,
            },
        )
        setattr(pipeline_result, "rolling_results", rolling_results)
        setattr(pipeline_result, "reconciliation_per_window", recon_roll_windows)
        setattr(pipeline_result, "hierarchy_nodes", hierarchy_nodes)
        return pipeline_result

    # ------------------------------------------------------------------
    # POMOCNICZE: PODZIAŁ, BUDŻET RAM, MODELE REFERENCYJNE
    # ------------------------------------------------------------------

    NO_CATEGORY = "brak_kategorii"

    @staticmethod
    def _hier_cat_store_full(meta_df: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(kategoria, sklep) dla wszystkich wierszy. Gdy zbiór nie ma kategorii (np. Favorita bez items.csv),
        a ma sklep, kategoria = stała (poziom kategorii jest wtedy pomijany w hierarchii)."""
        if meta_df is None or "h_store" not in meta_df.columns:
            return None
        store = meta_df["h_store"].astype(str).to_numpy()
        if "group_primary" in meta_df.columns:
            cat = meta_df["group_primary"].astype(str).to_numpy()
        else:
            cat = np.full(len(store), ForecastingPipelineService.NO_CATEGORY, dtype=object)
        return cat, store

    @staticmethod
    def _meta_column(meta_df: Optional[pd.DataFrame], col: str, n_full: int) -> Optional[np.ndarray]:
        if meta_df is None or col not in meta_df.columns:
            return None
        return meta_df[col].astype(str).to_numpy()[n_full:]

    @staticmethod
    def _compute_split_boundaries(
        dates: pd.Series, horizon: int
    ) -> Tuple[pd.Timestamp, pd.Timestamp, int]:
        """
        Zwraca (val_start, test_start, step_days). Okno testowe = horyzont (h kroków),
        okno walidacyjne <= horyzont. Dzięki temu cechy zależne od celu (przesunięte o >= h)
        w oknie testowym nigdy nie korzystają z obserwacji testowych.
        """
        u = np.sort(pd.unique(pd.to_datetime(dates)))
        n = len(u)
        if n < 12:
            raise ValueError(f"Zbyt mało unikalnych dat ({n}) do podziału train/validation/test.")
        if n > 1:
            step_days = int(max(1, np.median(np.diff(u).astype("timedelta64[D]").astype(np.int64))))
        else:
            step_days = 1
        h_steps = max(1, int(math.ceil(horizon / step_days)))
        n_test = max(1, min(h_steps, n // 3))
        remaining = n - n_test
        n_val = min(h_steps, max(1, remaining // 4))
        n_core = remaining - n_val
        if n_core < 5:
            raise ValueError(f"Zbyt krótka historia treningowa ({n_core} dat) przed oknem walidacyjnym.")
        return pd.Timestamp(u[n_core]), pd.Timestamp(u[n_core + n_val]), step_days

    def _apply_memory_budget(
        self, bundle: Any, config: PipelineConfig, data_summary: Dict[str, Any]
    ) -> None:
        """
        Szacuje zapotrzebowanie na RAM (macierz cech + kopie robocze). Liczba szeregów jest wyznaczana
        wyłącznie przez tryb uruchomienia (local: 1115 szeregów, pełny: cały zbiór), więc ta funkcja
        NIE redukuje już liczby szeregów; przy przekroczeniu ~60% limitu zapisuje ostrzeżenie.
        """
        df = bundle.df
        ram_limit = float(getattr(config, "ram_limit_gb", 4.0))
        n_rows = int(len(df))
        n_series = int(df["series_id"].nunique())
        n_exog = sum(c in df.columns for c in ("promo_flag", "price", "is_open", "holiday", "snap_flag", "school_holiday", "dcoilwtico"))
        n_feat = 45 + 3 * n_exog
        est_gb = n_rows * (n_feat * 12 + 64) / (1024**3)
        data_summary["estimated_ram_gb"] = est_gb
        data_summary["n_rows"] = n_rows
        data_summary["n_series"] = n_series
        if est_gb > 0.6 * ram_limit:
            self.logger.warning(
                "Szacunkowe zapotrzebowanie na RAM %.1f GB przekracza 60%% limitu %.1f GB (%d szeregów, %d wierszy).",
                est_gb, ram_limit, n_series, n_rows,
            )
            self._notes.append(
                f"Szacunkowe zapotrzebowanie na RAM: {est_gb:.1f} GB przy limicie {ram_limit:.1f} GB "
                f"({n_series} szeregów); liczba szeregów nie została zmniejszona."
            )

    def _evaluate_baselines(
        self,
        y: np.ndarray,
        timestamps: np.ndarray,
        series_ids: np.ndarray,
        h_steps: int,
        step_days: int,
        kinds: List[str],
        train_mask: np.ndarray,
        val_mask: np.ndarray,
        test_mask: np.ndarray,
        full_train_mask: np.ndarray,
    ) -> Dict[str, ModelEvaluation]:
        res = compute_baseline_predictions(
            y_all=y,
            timestamps=timestamps,
            series_ids=series_ids,
            h_steps=h_steps,
            step_days=step_days,
            kinds=kinds,
            fit_mask=full_train_mask,
        )
        non_negative = float(np.min(y[full_train_mask])) >= 0.0
        out: Dict[str, ModelEvaluation] = {}
        for name, d in res.items():
            t0 = time.perf_counter()
            pred = np.asarray(d["pred"], dtype=float)
            if non_negative:
                pred = np.maximum(0.0, pred)
            lo, hi = residual_interval(y, pred, full_train_mask, test_mask)
            val_rmse = float(np.sqrt(np.mean((y[val_mask] - pred[val_mask]) ** 2)))
            out[name] = ModelEvaluation(
                name=name,
                y_true=y[test_mask],
                y_pred=pred[test_mask],
                lower_ci=lo,
                upper_ci=hi,
                metrics=self._compute_metrics(y[test_mask], pred[test_mask]),
                val_rmse=val_rmse,
                params={k: v for k, v in (d.get("meta") or {}).items() if np.isscalar(v)},
                train_time_sec=time.perf_counter() - t0,
                is_baseline=True,
            )
        return out


    # ------------------------------------------------------------------
    # ETAP 1-2: ŁADOWANIE DANYCH, PODZIAŁ PO DACIE I INŻYNIERIA CECH
    # ------------------------------------------------------------------

    def _load_and_prepare_data(
        self, config: PipelineConfig
    ) -> Tuple[Any, Dict[str, Any]]:
        """Wczytuje pliki CSV przez MultiCSVDataLoader i standaryzuje kontrakt kolumn."""
        file_paths = (
            getattr(config, "csv_paths", None)
            or getattr(config, "csv_files", None)
            or getattr(config, "file_paths", [])
        )
        if not file_paths:
            raise ValueError("Brak plików CSV w konfiguracji potoku (csv_paths).")

        horizon = int(getattr(config, "forecast_horizon", FIXED_HORIZON_DAYS))
        dataset_label = str(getattr(config, "dataset_label", "custom_csv"))
        m_max_gb = float(getattr(config, "ram_limit_gb", 4.0))

        loaded: Any = None
        try:
            loader = MultiCSVDataLoader()
        except TypeError:
            loader = MultiCSVDataLoader(file_paths)

        for method_name in ("load_and_merge", "load", "load_files", "merge", "run"):
            if hasattr(loader, method_name):
                fn = getattr(loader, method_name)
                sig = inspect.signature(fn)
                kwargs: Dict[str, Any] = {}
                for pname in sig.parameters:
                    if pname == "dataset_label":
                        kwargs[pname] = dataset_label
                    elif pname == "m_max_gb":
                        kwargs[pname] = m_max_gb
                    elif pname == "horizon":
                        kwargs[pname] = horizon
                    elif pname == "max_series":
                        kwargs[pname] = effective_max_series(config)
                    elif pname == "random_state":
                        kwargs[pname] = effective_sampling_seed(config)
                loaded = fn(file_paths, **kwargs)
                break

        if isinstance(loaded, tuple) and len(loaded) > 0:
            loaded = loaded[0]

        if loaded is None:
            frames = [pd.read_csv(p) for p in file_paths]
            loaded = pd.concat(frames, ignore_index=True)

        date_col = getattr(config, "date_column", None)
        target_col = getattr(config, "target_column", None)
        group_col = getattr(config, "group_column", None) or getattr(config, "sku_column", None)

        if hasattr(loaded, "df") and isinstance(loaded.df, pd.DataFrame):
            bundle = loaded
            bundle.horizon = horizon
            df = bundle.df.copy()
        elif isinstance(loaded, pd.DataFrame):
            df = loaded.copy()
            bundle = None
        else:
            raise ValueError("MultiCSVDataLoader zwrócił nieobsługiwany typ danych.")

        if date_col and date_col in df.columns:
            if date_col != "date":
                df = df.drop(columns=["date"], errors="ignore").rename(columns={date_col: "date"})
            df["date"] = pd.to_datetime(df["date"])
        elif "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        elif "Date" in df.columns:
            df = df.rename(columns={"Date": "date"})
            df["date"] = pd.to_datetime(df["date"])
        else:
            raise ValueError("Nie znaleziono kolumny daty w zbiorze wejściowym.")

        meta = getattr(bundle, "metadata", None) or {}
        if not target_col:
            target_col = meta.get("detected_target_col")
        if not group_col and "series_id" not in df.columns:
            group_col = meta.get("detected_series_col")
        if target_col and target_col in df.columns:
            if target_col != "target":
                df = df.drop(columns=["target"], errors="ignore").rename(columns={target_col: "target"})
            df["target"] = pd.to_numeric(df["target"], errors="coerce")
        elif "target" in df.columns:
            df["target"] = pd.to_numeric(df["target"], errors="coerce")

        if "series_id" not in df.columns:
            if group_col and group_col in df.columns:
                if group_col.lower() == "store" and "Dept" in df.columns:
                    df["series_id"] = df[group_col].astype(str) + "_" + df["Dept"].astype(str)
                elif group_col.lower() == "store_nbr" and "item_nbr" in df.columns:
                    df["series_id"] = df[group_col].astype(str) + "_" + df["item_nbr"].astype(str)
                elif group_col.lower() == "store_nbr" and "family" in df.columns:
                    df["series_id"] = df[group_col].astype(str) + "_" + df["family"].astype(str)
                else:
                    df = df.rename(columns={group_col: "series_id"})
            else:
                df["series_id"] = "SERIES_1"

        optional_aliases = {
            "promo": "promo_flag",
            "Promo": "promo_flag",
            "is_promo": "promo_flag",
            "onpromotion": "promo_flag",
            "IsHoliday": "holiday",
            "open": "is_open",
            "Open": "is_open",
            "category": "group_primary",
            "family": "group_primary",
            "StoreType": "group_primary",
            "Type": "group_primary",
            "region": "group_secondary",
            "city": "group_secondary",
            "Assortment": "group_secondary",
            "Dept": "group_secondary",
            "cat_id": "group_primary",
            "sell_price": "price",
            "SchoolHoliday": "school_holiday",
        }
        for src_col, dst_col in optional_aliases.items():
            if src_col in df.columns and dst_col not in df.columns:
                df = df.rename(columns={src_col: dst_col})

        # Ceny / ropa są uzupełniane per szereg w etapie czyszczenia (clean_panel), bez przecieku między SKU
        df = df.sort_values(["series_id", "date"]).reset_index(drop=True)
        for col in df.columns:
            if col != "date" and (
                    pd.api.types.is_object_dtype(df[col])
                    or pd.api.types.is_string_dtype(df[col])
                    or isinstance(df[col].dtype, pd.CategoricalDtype)
                    ):
                    df[col] = df[col].fillna("UNKNOWN").astype(str).astype("category")
        if bundle is not None:
            bundle.df = df
            bundle._present_cols = set()  # wykrywane od nowa po ujednoliceniu nazw kolumn
        elif DatasetBundle is not None:
            try:
                bundle = DatasetBundle(name=dataset_label, df=df, horizon=horizon)
            except TypeError:
                bundle = SimpleNamespace(name=dataset_label, df=df, horizon=horizon)
        else:
            bundle = SimpleNamespace(name=dataset_label, df=df, horizon=horizon)

        if bundle.df is None or bundle.df.empty:
            raise ValueError("Połączony zbiór danych jest pusty.")

        summary = {
            "dataset_label": dataset_label,
            "n_rows": int(len(bundle.df)),
            "n_cols": int(bundle.df.shape[1]),
            "n_series": int(bundle.df["series_id"].nunique()),
            "columns": list(bundle.df.columns),
            "n_files": len(file_paths),
            "ram_limit_gb": m_max_gb,
        }
        return bundle, summary

    def _extract_features_and_target(
        self,
        bundle: Any,
        config: PipelineConfig,
        n_workers: int = 1,
        ram_limit_gb: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, Dict[str, List[str]]]:
        """
        Wywołuje `build_features_strict` i rozdziela wynik na X (float32), y, daty, series_id i grupy cech.
        Braki w cechach (początek historii) pozostają NaN — drzewa (XGB/LGBM/RF) obsługują je natywnie.
        Zwracany pierwszy element to lekka tabela metadanych (hierarchia), nie cała macierz cech.
        """
        max_len = int(bundle.df.groupby("series_id", observed=True).size().max())

        feat_df, _present_cols = build_features_strict(
            bundle,
            max_len=max_len,
            n_workers=n_workers,
            ram_limit_gb=ram_limit_gb,
            cancel_event=cancel_event,
        )
        feat_df = feat_df.dropna(subset=["target"])
        sort_cols = ["date", "series_id"] if "series_id" in feat_df.columns else ["date"]
        feat_df = feat_df.sort_values(sort_cols, kind="stable").reset_index(drop=True)

        timestamps = pd.to_datetime(feat_df["date"]).to_numpy()
        series_ids = (
            feat_df["series_id"].astype(str).to_numpy()
            if "series_id" in feat_df.columns
            else np.full(len(feat_df), "SERIES_1", dtype=object)
        )
        y_arr = feat_df["target"].to_numpy(dtype=float)

        excluded_cols = {
            "id", "target", "date", "series_id", "group_primary", "group_secondary",
            "Customers", "transactions",
        }
        target_col = getattr(config, "target_column", None)
        if target_col:
            excluded_cols.add(str(target_col))
        candidate_cols = [
            c for c in feat_df.columns if c not in excluded_cols and not str(c).startswith("h_")
        ]

        meta_cols = [
            c for c in ("date", "series_id", "group_primary", "group_secondary", "h_store", "h_state", "h_dept")
            if c in feat_df.columns
        ]
        meta_df = feat_df[meta_cols].copy()

        X = feat_df[candidate_cols].select_dtypes(include=[np.number, "bool"]).copy()
        del feat_df
        gc.collect()
        for col in list(X.columns):
            dt = X[col].dtype
            if dt == bool:
                X[col] = X[col].astype(np.int8)
            elif dt.kind == "f":
                v = X[col].to_numpy()
                if dt != np.float32:
                    v = v.astype(np.float32)
                bad = np.isinf(v)
                if bad.any():
                    v = v.copy()
                    v[bad] = np.nan
                X[col] = v
        if X.shape[1] == 0:
            X["time_index"] = np.arange(len(y_arr), dtype=np.float32)

        feature_groups = self._infer_feature_groups(list(X.columns))
        return meta_df, X, y_arr, timestamps, series_ids, feature_groups

    @staticmethod
    def _infer_feature_groups(columns: List[str]) -> Dict[str, List[str]]:
        """Grupowanie cech po prefiksach/tokenach do analizy ablacji."""
        groups: Dict[str, List[str]] = {
            "Opóźnienia (Lags)": [],
            "Statystyki kroczące (okna)": [],
            "Dekompozycja (trend/sezonowość)": [],
            "Kalendarz i święta (w tym ruchome)": [],
            "Zmienne egzogeniczne (Promo/Cena/SNAP/Otwarcie)": [],
            "Identyfikatory hierarchii": [],
        }
        for col in columns:
            c = col.lower()
            if c.startswith("decomp_"):
                groups["Dekompozycja (trend/sezonowość)"].append(col)
            elif c.startswith(("lag_", "diff_", "shift_")) or "_lag_" in c:
                groups["Opóźnienia (Lags)"].append(col)
            elif c.startswith(("rolling_", "roll_", "ewm_", "ma_", "ema_")) or "rolling" in c:
                groups["Statystyki kroczące (okna)"].append(col)
            elif c.endswith("_code"):
                groups["Identyfikatory hierarchii"].append(col)
            elif any(k in c for k in ("promo", "price", "dcoilwtico", "is_open", "markdown", "snap")):
                groups["Zmienne egzogeniczne (Promo/Cena/SNAP/Otwarcie)"].append(col)
            elif any(
                k in c
                for k in (
                    "day", "week", "month", "quarter", "year", "sin_", "cos_", "weekend",
                    "holiday", "payday", "easter", "wielkanoc",
                )
            ):
                groups["Kalendarz i święta (w tym ruchome)"].append(col)
            else:
                groups["Zmienne egzogeniczne (Promo/Cena/SNAP/Otwarcie)"].append(col)
        return {k: v for k, v in groups.items() if v}

    # ------------------------------------------------------------------
    # DIAGNOSTYKA POPYTU SPORADYCZNEGO PER SZEREG (SYNTETOS-BOYLAN)
    # ------------------------------------------------------------------

    @classmethod
    def _analyze_intermittency_panel(
        cls,
        y: np.ndarray,
        timestamps: np.ndarray,
        series_ids: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Oblicza klasyfikację Syntetos-Boylan (ADI, CV^2) oddzielnie dla każdego szeregu
        (series_id) na regularnej siatce dziennej (brakujące daty uzupełniane 0.0),
        a następnie agreguje wyniki dla całego panelu.
        """
        df_tmp = pd.DataFrame(
            {
                "date": pd.to_datetime(timestamps),
                "series_id": series_ids,
                "y": np.asarray(y, dtype=float),
            }
        )

        per_series: Dict[str, Dict[str, Any]] = {}
        class_counts: Dict[str, int] = {}

        for sid, grp in df_tmp.groupby("series_id", observed=True):
            grp_sorted = grp.sort_values("date")
            # Uzupełnienie brakujących dni zerami (krytyczne np. dla Favority)
            if len(grp_sorted) >= 2:
                full_idx = pd.date_range(grp_sorted["date"].min(), grp_sorted["date"].max(), freq="D")
                if len(full_idx) <= len(grp_sorted) * 5:
                    s_daily = grp_sorted.set_index("date")["y"].reindex(full_idx, fill_value=0.0)
                    y_vec = s_daily.to_numpy(dtype=float)
                else:
                    y_vec = grp_sorted["y"].to_numpy(dtype=float)
            else:
                y_vec = grp_sorted["y"].to_numpy(dtype=float)

            stats_s = cls._analyze_intermittency_single(y_vec)
            per_series[str(sid)] = stats_s
            dtype = str(stats_s["demand_type"])
            class_counts[dtype] = class_counts.get(dtype, 0) + 1

        if not per_series:
            return {
                "adi": 1.0,
                "cv2": 0.0,
                "zero_ratio": 0.0,
                "demand_type": "Gładki (Smooth)",
                "n_series": 0,
                "class_breakdown": {},
                "per_series": {},
            }

        adis = [v["adi"] for v in per_series.values()]
        cv2s = [v["cv2"] for v in per_series.values()]
        zeros = [v["zero_ratio"] for v in per_series.values()]
        dominant_type = max(class_counts.items(), key=lambda kv: kv[1])[0]

        return {
            "adi": float(np.median(adis)),
            "cv2": float(np.median(cv2s)),
            "zero_ratio": float(np.mean(zeros)),
            "demand_type": dominant_type,
            "n_series": len(per_series),
            "class_breakdown": class_counts,
            "per_series": per_series,
        }

    @staticmethod
    def _analyze_intermittency_single(y: np.ndarray) -> Dict[str, Any]:
        """Klasyfikacja Syntetos-Boylan (2005) dla pojedynczego szeregu czasowego."""
        y_clean = np.asarray(y, dtype=float)
        non_zero = y_clean[y_clean > 0]
        zero_ratio = float(np.mean(y_clean <= 0))

        if len(non_zero) <= 1:
            return {
                "adi": float(len(y_clean)),
                "cv2": 0.0,
                "zero_ratio": zero_ratio,
                "demand_type": "Przerywany (Intermittent)",
            }

        nz_indices = np.flatnonzero(y_clean > 0)
        intervals = np.diff(nz_indices)
        adi = float(np.mean(intervals)) if len(intervals) > 0 else 1.0
        mean_nz = float(np.mean(non_zero))
        std_nz = float(np.std(non_zero, ddof=1)) if len(non_zero) > 1 else 0.0
        cv2 = float((std_nz / mean_nz) ** 2) if mean_nz > 0 else 0.0

        if adi < 1.32 and cv2 < 0.49:
            demand_type = "Gładki (Smooth)"
        elif adi >= 1.32 and cv2 < 0.49:
            demand_type = "Przerywany (Intermittent)"
        elif adi < 1.32 and cv2 >= 0.49:
            demand_type = "Nieregularny (Erratic)"
        else:
            demand_type = "Skokowy (Lumpy)"

        return {
            "adi": adi,
            "cv2": cv2,
            "zero_ratio": zero_ratio,
            "demand_type": demand_type,
        }


    def _fit_predict_croston_panel(
        self,
        y_all: np.ndarray,
        timestamps: np.ndarray,
        series_ids: np.ndarray,
        val_mask: np.ndarray,
        test_mask: np.ndarray,
        horizon: int = 14,
        alpha: float = 0.15,
        use_sba: bool = True,
    ) -> ModelEvaluation:
        """
        Uruchamia metodę Crostona (SBA) oddzielnie dla każdego szeregu (series_id).
        Prognoza w punkcie t korzysta wyłącznie z obserwacji dostępnych do (t - h),
        dzięki czemu horyzont informacyjny jest identyczny jak w modelach ML (shift(h)).
        """
        t0 = time.perf_counter()
        alpha = float(np.clip(alpha, 0.01, 0.95))
        bias_factor = (1.0 - alpha / 2.0) if use_sba else 1.0

        n_total = len(y_all)
        pred_all = np.zeros(n_total, dtype=float)
        lower_all = np.zeros(n_total, dtype=float)
        upper_all = np.zeros(n_total, dtype=float)

        df_idx = pd.DataFrame(
            {
                "row_idx": np.arange(n_total),
                "date": pd.to_datetime(timestamps),
                "series_id": series_ids,
                "y": np.asarray(y_all, dtype=float),
            }
        )

        last_z, last_p = 0.0, 1.0
        for _, grp in df_idx.groupby("series_id", observed=True):
            grp_s = grp.sort_values("date")
            r_idx = grp_s["row_idx"].to_numpy(dtype=int)
            y_seq = np.maximum(0.0, grp_s["y"].to_numpy(dtype=float))
            m = len(y_seq)

            z_hist = np.zeros(m, dtype=float)
            p_hist = np.ones(m, dtype=float)
            fitted_1step = np.zeros(m, dtype=float)

            nz_idx = np.flatnonzero(y_seq > 0)
            if len(nz_idx) > 0:
                first_idx = int(nz_idx[0])
                z_hat = float(y_seq[first_idx])
                p_hat = float(max(1, first_idx + 1))
                q = 1
                for t in range(m):
                    if t <= first_idx:
                        z_hist[t], p_hist[t] = z_hat, p_hat
                    else:
                        fitted_1step[t] = bias_factor * (z_hat / max(p_hat, 1e-6))
                        if y_seq[t] > 0:
                            z_hat = alpha * y_seq[t] + (1.0 - alpha) * z_hat
                            p_hat = alpha * q + (1.0 - alpha) * p_hat
                            q = 1
                        else:
                            q += 1
                        z_hist[t], p_hist[t] = z_hat, p_hat
                last_z, last_p = float(z_hist[-1]), float(p_hist[-1])

            non_test_local = ~test_mask[r_idx]
            y_hist_tr = y_seq[non_test_local]
            fit_hist_tr = fitted_1step[non_test_local]
            resid = y_hist_tr[1:] - fit_hist_tr[1:] if len(y_hist_tr) > 1 else np.array([0.0])
            sigma = float(np.std(resid)) if len(resid) > 1 else float(np.std(y_hist_tr))

            # Teoretyczny mnożnik wariancji błędu h-kroków naprzód dla wygładzania wykładniczego:
            # Var(e_{t+h|t}) = sigma^2 * (1 + (h - 1) * alpha^2)
            horizon_scale = math.sqrt(1.0 + max(0, horizon - 1) * (alpha**2))
            margin = 1.96 * sigma * horizon_scale

            for local_t in range(m):
                origin_t = max(0, local_t - horizon)
                fc_val = (
                    bias_factor * (z_hist[origin_t] / max(p_hist[origin_t], 1e-6))
                    if len(nz_idx) > 0
                    else 0.0
                )
                g_idx = r_idx[local_t]
                pred_all[g_idx] = fc_val
                lower_all[g_idx] = max(0.0, fc_val - margin)
                upper_all[g_idx] = fc_val + margin

        y_val_true = y_all[val_mask]
        y_val_pred = pred_all[val_mask]
        val_rmse = (
            float(np.sqrt(mean_squared_error(y_val_true, y_val_pred)))
            if len(y_val_true) > 0
            else float("inf")
        )

        y_test_true = y_all[test_mask]
        y_test_pred = pred_all[test_mask]
        metrics = self._compute_metrics(y_test_true, y_test_pred)
        elapsed = time.perf_counter() - t0

        return ModelEvaluation(
            name="Croston (SBA)",
            y_true=y_test_true,
            y_pred=y_test_pred,
            lower_ci=lower_all[test_mask],
            upper_ci=upper_all[test_mask],
            metrics=metrics,
            val_rmse=val_rmse,
            params={
                "alpha": alpha,
                "variant": "SBA (per-series, h-step)",
                "last_z_hat": round(last_z, 3),
                "last_p_hat": round(last_p, 3),
            },
            train_time_sec=elapsed,
        )


    def _fit_predict_sarimax_panel(
        self,
        y_all: np.ndarray,
        X_all: pd.DataFrame,
        timestamps: np.ndarray,
        series_ids: np.ndarray,
        train_core_mask: np.ndarray,
        val_mask: np.ndarray,
        full_train_mask: np.ndarray,
        test_mask: np.ndarray,
        horizon: int = 14,
        seasonal_period: int = 7,
        n_threads: int = 4,
        cancel_event: Optional[threading.Event] = None,
        fit_window: int = 0,
    ) -> ModelEvaluation:
        """
        Estymuje SARIMAX oddzielnie dla każdego szeregu (series_id):
        - Porównuje AIC wyłącznie pomiędzy modelami o tym samym rzędzie różnicowania (d, D).
        - Wykorzystuje wyłącznie numeryczne, czyste zmienne egzogeniczne (bez cech
          autoregresyjnych lag/roll oraz bez surowego integer day_of_week).
        - Opcjonalna estymacja parametrów na ostatnich `fit_window` obserwacjach treningowych (przyspieszenie
          kosztem dokładności; domyślnie 0 = cała historia treningowa).
        - Prognozy h-kroków naprzód z kroczącym początkiem: filtr Kalmana jest uruchamiany RAZ na
          historii, a kolejne początki prognoz uzyskiwane są przyrostowo (`results.extend`, koszt
          O(1) na obserwację) zamiast ponownego filtrowania całej historii dla każdego punktu.
        - Szeregi są przetwarzane równolegle (pula wątków, kolejność LPT: najdłuższe najpierw).
        - Przy braku `statsmodels` lub zbyt krótkich szeregach bezpiecznie stosuje fallback.
        """
        t0 = time.perf_counter()

        if cancel_event is not None and cancel_event.is_set():
            raise PipelineCancelledError("Obliczenia przerwane przez użytkownika.")

        if not HAS_STATSMODELS:
            return self._fit_predict_seasonal_naive_panel(
                y_all=y_all,
                timestamps=timestamps,
                series_ids=series_ids,
                val_mask=val_mask,
                test_mask=test_mask,
                horizon=horizon,
                season_length=seasonal_period,
                label="Seasonal Naive (Fallback)",
            )

        n_total = len(y_all)
        y_vec = np.asarray(y_all, dtype=float)
        non_negative = bool(np.nanmin(y_vec) >= 0.0) if n_total > 0 else True

        pred_all = np.zeros(n_total, dtype=float)
        lower_all = np.zeros(n_total, dtype=float)
        upper_all = np.zeros(n_total, dtype=float)


        forbidden_substrings = ("lag", "roll", "ewm", "diff", "trend", "target")
        forbidden_exact = {"day_of_week", "dayofweek", "month", "day", "week_of_year", "year"}
        exog_cols = [
            c
            for c in X_all.columns
            if pd.api.types.is_numeric_dtype(X_all[c])
            and not any(k in c.lower() for k in forbidden_substrings)
            and c.lower() not in forbidden_exact
        ][:5]

        X_exog_clean: Optional[np.ndarray] = None
        if exog_cols:
            X_exog_clean = (
                X_all[exog_cols]
                .apply(pd.to_numeric, errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )

        df_idx = pd.DataFrame(
            {
                "row_idx": np.arange(n_total),
                "date": pd.to_datetime(timestamps),
                "series_id": np.asarray(series_ids).astype(str),
                "y": y_vec,
            }
        )

        series_groups = list(df_idx.groupby("series_id", observed=True))
        s_period = max(2, int(seasonal_period))
        fit_window = 10**9 if int(fit_window) <= 0 else max(4 * s_period, int(fit_window))  # 0 = cała historia

        def make_payload(sid: Any, grp: pd.DataFrame) -> Dict[str, Any]:
            grp_sorted = grp.sort_values("date")
            r_idx = grp_sorted["row_idx"].to_numpy(dtype=int)
            return {
                "sid": str(sid),
                "r_idx": r_idx,
                "y_seq": grp_sorted["y"].to_numpy(dtype=np.float64),
                "exog": X_exog_clean[r_idx] if X_exog_clean is not None else None,
                "tr_core_local": train_core_mask[r_idx],
                "val_local": val_mask[r_idx],
                "test_local": test_mask[r_idx],
                "n_full_train": int(np.sum(full_train_mask[r_idx])),
                "horizon": int(horizon),
                "s_period": s_period,
                "fit_window": fit_window,
                "non_negative": non_negative,
            }


        ordered = sorted(series_groups, key=lambda kv: len(kv[1]), reverse=True)
        n_workers = max(1, min(int(n_threads), len(ordered)))
        outputs: List[Dict[str, Any]] = []
        used_processes = False
        if n_workers > 1 and len(ordered) >= 4:
            try:
                from concurrent.futures import ProcessPoolExecutor, as_completed

                with ProcessPoolExecutor(max_workers=n_workers) as pool:
                    futures = [pool.submit(sarimax_fit_series, make_payload(sid, grp)) for sid, grp in ordered]
                    for fut in as_completed(futures):
                        if cancel_event is not None and cancel_event.is_set():
                            for f in futures:
                                f.cancel()
                            raise PipelineCancelledError("Obliczenia przerwane przez użytkownika.")
                        outputs.append(fut.result())
                used_processes = True
            except PipelineCancelledError:
                raise
            except Exception as exc:
                self.logger.warning("SARIMAX: pula procesów niedostępna (%s) — tryb szeregowy.", exc)
                outputs = []
        if not outputs:
            for sid, grp in ordered:
                self._check_cancelled(cancel_event)
                outputs.append(sarimax_fit_series(make_payload(sid, grp)))

        selected_orders: Dict[str, Any] = {}
        aic_values: List[float] = []
        for out in outputs:
            r_idx = out["r_idx"]
            pred_all[r_idx] = out["pred"]
            lower_all[r_idx] = out["lower"]
            upper_all[r_idx] = out["upper"]
            if out["info"] is not None:
                selected_orders[out["sid"]] = out["info"]
                aic_values.append(out["info"]["aic"])
        any_sarimax_converged = bool(selected_orders)

        val_metrics = (
            self._compute_metrics(y_vec[val_mask], pred_all[val_mask])
            if np.any(val_mask)
            else self._compute_metrics(y_vec[test_mask], pred_all[test_mask])
        )
        test_metrics = self._compute_metrics(y_vec[test_mask], pred_all[test_mask])

        model_label = "SARIMAX" if any_sarimax_converged else "SARIMAX (Fallback: Seasonal Naive)"
        params_summary: Dict[str, Any] = {
            "seasonal_period": s_period,
            "horizon": int(horizon),
            "fit_window": int(fit_window),
            "parallel_backend": "processes" if used_processes else "serial",
            "exog_features": exog_cols,
            "converged_series": len(selected_orders),
            "total_series": len(series_groups),
            "mean_aic": round(float(np.mean(aic_values)), 2) if aic_values else None,
            "sample_orders": dict(list(selected_orders.items())[:5]),
        }

        val_rmse = float(val_metrics["RMSE"]) if np.any(val_mask) else float("inf")

        return ModelEvaluation(
            name=model_label,
            y_true=y_vec[test_mask],
            y_pred=pred_all[test_mask],
            lower_ci=lower_all[test_mask],
            upper_ci=upper_all[test_mask],
            metrics=test_metrics,
            val_rmse=val_rmse,
            params=params_summary,
            train_time_sec=float(time.perf_counter() - t0),
        )

    def _fit_predict_ml_optuna(
        self,
        model_key: str,
        display_name: str,
        X_train_core: pd.DataFrame,
        y_train_core: np.ndarray,
        ts_train_core: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        X_full_train: pd.DataFrame,
        y_full_train: np.ndarray,
        ts_full_train: np.ndarray,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        horizon_steps: int = 28,
        cv_splits: int = 5,
        tuning_max_rows: int = 200_000,
        n_trials: int = 15,
        n_threads: int = 4,
        random_state: int = 42,
        fixed_params: Optional[Dict[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
        tuning_metric: str = "rmse",
    ) -> Optional[ModelEvaluation]:
        # Metryka strojenia Optuna (`tuning_metric`): domyślnie RMSE, spójnie z wyborem lidera i ze stratą
        # estymującą wartość oczekiwaną (Tweedie/Poisson); dostępna także "wape".

        if model_key == "xgboost" and not HAS_XGBOOST:
            self.logger.warning("Pominięto XGBoost — pakiet xgboost nie jest zainstalowany.")
            return None
        if model_key == "lightgbm" and not HAS_LIGHTGBM:
            self.logger.warning("Pominięto LightGBM — pakiet lightgbm nie jest zainstalowany.")
            return None

        t0 = time.perf_counter()
        rng = np.random.default_rng(random_state)
        non_negative = float(np.min(y_full_train)) >= 0.0
        use_tweedie = non_negative and model_key in ("xgboost", "lightgbm")
        is_rf = model_key == "rf"
        cap = min(tuning_max_rows, 60_000) if is_rf else tuning_max_rows
        splitter = PanelTimeSeriesSplit(n_splits=int(cv_splits), test_steps=int(horizon_steps))
        rf_criterion = {"v": "poisson" if non_negative else "squared_error"}

        def prep(X: pd.DataFrame) -> pd.DataFrame:
            return X.fillna(0.0) if (is_rf and not RF_NAN_OK) else X

        def build_estimator(params: Dict[str, Any]) -> Any:
            if model_key == "rf":
                return RandomForestRegressor(
                    n_estimators=params.get("n_estimators", 150),
                    max_depth=params.get("max_depth", 8),
                    min_samples_split=params.get("min_samples_split", 4),
                    min_samples_leaf=params.get("min_samples_leaf", 2),
                    max_features=params.get("max_features", 0.8),
                    criterion=rf_criterion["v"],
                    random_state=random_state,
                    n_jobs=n_threads,
                )
            if model_key == "xgboost":
                kw: Dict[str, Any] = dict(
                    n_estimators=params.get("n_estimators", 200),
                    max_depth=params.get("max_depth", 5),
                    learning_rate=params.get("learning_rate", 0.05),
                    subsample=params.get("subsample", 0.85),
                    colsample_bytree=params.get("colsample_bytree", 0.85),
                    reg_alpha=params.get("reg_alpha", 0.1),
                    reg_lambda=params.get("reg_lambda", 1.0),
                    tree_method="hist",
                    objective="reg:tweedie" if use_tweedie else "reg:squarederror",
                    random_state=random_state,
                    n_jobs=n_threads,
                    verbosity=0,
                )
                if use_tweedie:
                    kw["tweedie_variance_power"] = float(params.get("tweedie_variance_power", 1.5))
                return xgb.XGBRegressor(**kw)
            if model_key == "lightgbm":
                sub_val = float(params.get("subsample", 0.85))
                kw = dict(
                    n_estimators=params.get("n_estimators", 200),
                    num_leaves=params.get("num_leaves", 31),
                    max_depth=params.get("max_depth", -1),
                    learning_rate=params.get("learning_rate", 0.05),
                    subsample=sub_val,
                    subsample_freq=1 if sub_val < 1.0 else 0,
                    colsample_bytree=params.get("colsample_bytree", 0.85),
                    min_child_samples=params.get("min_child_samples", 10),
                    objective="tweedie" if use_tweedie else "regression",
                    random_state=random_state,
                    n_jobs=n_threads,
                    verbose=-1,
                )
                if use_tweedie:
                    kw["tweedie_variance_power"] = float(params.get("tweedie_variance_power", 1.5))
                return lgb.LGBMRegressor(**kw)
            raise ValueError(f"Nieznany klucz modelu ML: {model_key}")

        def fit_safe(params: Dict[str, Any], X: pd.DataFrame, y: np.ndarray) -> Any:
            est = build_estimator(params)
            try:
                est.fit(prep(X), y)
            except ValueError:
                if is_rf and rf_criterion["v"] != "squared_error":
                    rf_criterion["v"] = "squared_error"
                    est = build_estimator(params)
                    est.fit(prep(X), y)
                else:
                    raise
            return est

        def predict(est: Any, X: pd.DataFrame) -> np.ndarray:
            p = np.asarray(est.predict(prep(X)), dtype=float)
            return np.maximum(0.0, p) if non_negative else p

        def wape(yt: np.ndarray, yp: np.ndarray) -> float:
            return float(np.sum(np.abs(yt - yp)) / max(float(np.sum(np.abs(yt))), 1e-9))

        def rmse_fn(yt: np.ndarray, yp: np.ndarray) -> float:
            return float(np.sqrt(np.mean((np.asarray(yt, float) - np.asarray(yp, float)) ** 2)))

        _tuning_key = str(tuning_metric).strip().lower()
        if _tuning_key not in ("rmse", "wape"):
            raise ValueError(f"Nieobsługiwana metryka strojenia: {tuning_metric!r} (dozwolone: 'rmse', 'wape').")
        tuning_score = rmse_fn if _tuning_key == "rmse" else wape

        best_params: Dict[str, Any] = {}
        tuning_info: Dict[str, Any] = {}
        if fixed_params:
            best_params = {k: v for k, v in dict(fixed_params).items() if not str(k).startswith("_")}
        elif HAS_OPTUNA and n_trials > 0 and len(X_train_core) >= 15:
            folds = []
            for tr, va in splitter.split(ts_train_core):
                tr, va = subsample_rows(tr, cap, rng), subsample_rows(va, cap, rng)
                if len(tr) >= 10 and len(va) >= 1:
                    folds.append((tr, va))
            # TPE (Bergstra i in. 2011) zaczyna od losowej inicjalizacji; przy małym budżecie domyślne 10 prób
            # startowych oznaczałoby przeszukiwanie losowe, więc liczba prób startowych jest skalowana do budżetu.
            n_startup = int(max(3, min(10, n_trials // 3)))
            sampler = optuna.samplers.TPESampler(seed=random_state, n_startup_trials=n_startup)
            study = optuna.create_study(direction="minimize", sampler=sampler)

            nan_trials: List[int] = []

            def objective(trial: "optuna.Trial") -> float:
                self._check_cancelled(cancel_event)
                if model_key == "rf":
                    params = {
                        "n_estimators": trial.suggest_int("n_estimators", 60, 260, step=20),
                        "max_depth": trial.suggest_int("max_depth", 3, 14),
                        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
                        "max_features": trial.suggest_float("max_features", 0.5, 1.0),
                    }
                elif model_key == "xgboost":
                    params = {
                        "n_estimators": trial.suggest_int("n_estimators", 80, 320, step=20),
                        "max_depth": trial.suggest_int("max_depth", 2, 8),
                        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                    }
                else:
                    params = {
                        "n_estimators": trial.suggest_int("n_estimators", 80, 320, step=20),
                        "num_leaves": trial.suggest_int("num_leaves", 12, 63),
                        "max_depth": trial.suggest_int("max_depth", 3, 12),
                        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                        "min_child_samples": trial.suggest_int("min_child_samples", 3, 25),
                    }
                if use_tweedie:
                    params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.9)

                scores: List[float] = []
                for tr_idx, va_idx in folds:
                    est = fit_safe(params, X_train_core.iloc[tr_idx], y_train_core[tr_idx])
                    scores.append(tuning_score(y_train_core[va_idx], predict(est, X_train_core.iloc[va_idx])))
                val = float(np.mean(scores)) if scores else float("inf")
                if not np.isfinite(val):
                    # rozbieżny zestaw parametrów (np. tweedie z dużym learning_rate -> predykcje inf/NaN):
                    # kara zamiast awarii próby, aby TPE uczył się omijać ten obszar
                    nan_trials.append(int(trial.number))
                    return 1e9
                return val

            if folds:
                study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
                best_params = dict(study.best_params)
                # przebieg bazowy (parametry domyślne) na tych samych foldach: miara zysku ze strojenia
                base_scores = []
                for tr_idx, va_idx in folds:
                    est_b = fit_safe({}, X_train_core.iloc[tr_idx], y_train_core[tr_idx])
                    base_scores.append(tuning_score(y_train_core[va_idx], predict(est_b, X_train_core.iloc[va_idx])))
                base_cv = float(np.mean(base_scores)) if base_scores else float("nan")
                tuning_info = {
                    "_n_trials": int(n_trials), "_n_startup_trials": n_startup, "_n_nan_trials": len(nan_trials), "_tuning_metric": _tuning_key,
                    "_cv_score_tuned": float(study.best_value), "_cv_score_default": base_cv,
                    "_tuning_gain_pct": float((base_cv - study.best_value) / base_cv * 100.0) if base_cv and np.isfinite(base_cv) and base_cv > 0 else float("nan"),
                }

        val_estimator = fit_safe(best_params, X_train_core, y_train_core)
        val_pred = predict(val_estimator, X_val)
        val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
        del val_estimator

        oof_residuals: List[np.ndarray] = [y_val - val_pred]
        cv_rows: List[Dict[str, Any]] = []
        for k, (tr_idx, va_idx) in enumerate(splitter.split(ts_full_train), start=1):
            self._check_cancelled(cancel_event)
            tr_s, va_s = subsample_rows(tr_idx, cap, rng), subsample_rows(va_idx, 2 * cap, rng)
            if len(tr_s) < 10 or len(va_s) < 1:
                continue
            est_oof = fit_safe(best_params, X_full_train.iloc[tr_s], y_full_train[tr_s])
            p_oof = predict(est_oof, X_full_train.iloc[va_s])
            yt = y_full_train[va_s]
            oof_residuals.append(yt - p_oof)
            cv_rows.append(
                {
                    "model": display_name,
                    "fold": k,
                    "n_train": int(len(tr_idx)),
                    "n_val": int(len(va_idx)),
                    "MAE": float(np.mean(np.abs(yt - p_oof))),
                    "RMSE": float(np.sqrt(np.mean((yt - p_oof) ** 2))),
                    "WAPE": wape(yt, p_oof) * 100.0,
                }
            )
            del est_oof
        all_oof_resid = np.concatenate(oof_residuals) if oof_residuals else np.array([0.0])

        # 3. Trening finalny na full_train i predykcja na zbiorze testowym
        if is_rf and len(X_full_train) > 500_000:
            fit_idx = subsample_rows(np.arange(len(X_full_train)), 500_000, rng)
            final_estimator = fit_safe(best_params, X_full_train.iloc[fit_idx], y_full_train[fit_idx])
        else:
            final_estimator = fit_safe(best_params, X_full_train, y_full_train)
        y_pred = predict(final_estimator, X_test)

        q_low = float(np.quantile(all_oof_resid, 0.025))
        q_high = float(np.quantile(all_oof_resid, 0.975))
        mean_scale = max(1e-6, float(np.mean(np.abs(y_full_train))))
        hetero_factor = 0.5 + 0.5 * (np.abs(y_pred) / mean_scale)
        lower_ci = y_pred + q_low * hetero_factor
        upper_ci = y_pred + q_high * hetero_factor
        if non_negative:
            lower_ci = np.maximum(0.0, lower_ci)

        params_out = dict(best_params)
        params_out.update(tuning_info)
        params_out["_loss"] = (
            "tweedie" if use_tweedie else (f"rf:{rf_criterion['v']}" if is_rf else "squared_error")
        )
        return ModelEvaluation(
            name=display_name,
            y_true=y_test,
            y_pred=y_pred,
            lower_ci=lower_ci,
            upper_ci=upper_ci,
            metrics=self._compute_metrics(y_test, y_pred),
            val_rmse=val_rmse,
            params=params_out,
            train_time_sec=time.perf_counter() - t0,
            fitted_estimator=final_estimator,
            cv_rows=cv_rows,
            importance=feature_importance_table(final_estimator, list(X_full_train.columns)),
        )

    def _fit_predict_seasonal_naive_panel(
        self,
        y_all: np.ndarray,
        timestamps: np.ndarray,
        series_ids: np.ndarray,
        val_mask: np.ndarray,
        test_mask: np.ndarray,
        horizon: int = 14,
        season_length: int = 7,
        label: str = "Seasonal Naive",
    ) -> ModelEvaluation:
        """Model odniesienia Seasonal Naive liczony oddzielnie per szereg (h-step ahead)."""
        t0 = time.perf_counter()
        n_total = len(y_all)
        pred_all = np.zeros(n_total, dtype=float)
        lower_all = np.zeros(n_total, dtype=float)
        upper_all = np.zeros(n_total, dtype=float)

        df_idx = pd.DataFrame(
            {
                "row_idx": np.arange(n_total),
                "date": pd.to_datetime(timestamps),
                "series_id": series_ids,
                "y": np.asarray(y_all, dtype=float),
            }
        )

        for _, grp in df_idx.groupby("series_id", observed=True):
            grp_s = grp.sort_values("date")
            r_idx = grp_s["row_idx"].to_numpy(dtype=int)
            y_seq = grp_s["y"].to_numpy(dtype=float)
            m = len(y_seq)
            s = max(1, min(season_length, max(1, m // 2)))

            y_tr_local = y_seq[~test_mask[r_idx]]
            sigma = float(np.std(np.diff(y_tr_local))) if len(y_tr_local) > 2 else float(np.std(y_tr_local))
            margin = 1.96 * sigma * math.sqrt(max(1.0, float(horizon) / float(s)))
            non_neg = float(np.min(y_tr_local)) >= 0.0 if len(y_tr_local) > 0 else True

            for local_t in range(m):
                origin_t = max(0, local_t - horizon)
                k_steps_back = ((local_t - origin_t - 1) // s + 1) * s
                ref_idx = max(0, local_t - k_steps_back)
                fc_val = float(y_seq[ref_idx])
                g_idx = r_idx[local_t]
                pred_all[g_idx] = fc_val
                lower_all[g_idx] = max(0.0, fc_val - margin) if non_neg else (fc_val - margin)
                upper_all[g_idx] = fc_val + margin

        y_val_true = y_all[val_mask]
        y_val_pred = pred_all[val_mask]
        val_rmse = (
            float(np.sqrt(mean_squared_error(y_val_true, y_val_pred)))
            if len(y_val_true) > 0
            else float("inf")
        )

        y_test_true = y_all[test_mask]
        y_test_pred = pred_all[test_mask]
        return ModelEvaluation(
            name=label,
            y_true=y_test_true,
            y_pred=y_test_pred,
            lower_ci=lower_all[test_mask],
            upper_ci=upper_all[test_mask],
            metrics=self._compute_metrics(y_test_true, y_test_pred),
            val_rmse=val_rmse,
            params={"season_length": season_length, "mode": "per-series fallback"},
            train_time_sec=time.perf_counter() - t0,
        )


    # ------------------------------------------------------------------
    # RODZINY PORÓWNAŃ, KOREKTA HOLMA, WERDYKTY
    # ------------------------------------------------------------------
    FAMILY_ML_CLASSICAL = "ML vs klasyczny"
    FAMILY_ML_ML = "ML vs ML"
    FAMILY_CHAMPION = "lider vs reszta"
    ALPHA_TESTS = 0.05

    @staticmethod
    def _is_ml_model_name(name: str) -> bool:
        """Modele uczenia maszynowego strojone Optuną: Random Forest, XGBoost, LightGBM."""
        return str(name).endswith("(Optuna)")

    @classmethod
    def _comparison_pairs(cls, names: List[str], champion: Optional[str] = None) -> List[Tuple[str, str, str]]:
        """
        Pary porównań (model_1, model_2, rodzina).
        Rodzina 1 (potwierdzająca): każdy model ML vs każdy model nieuczeniowy (naiwny, MA7, SES, Croston, SARIMAX).
        Rodzina 2 (uzupełniająca): modele ML między sobą.
        Awaryjnie (brak podziału ML / klasyczne): lider vs pozostałe.
        """
        ml = [n for n in names if cls._is_ml_model_name(n)]
        classical = [n for n in names if not cls._is_ml_model_name(n)]
        pairs: List[Tuple[str, str, str]] = []
        for m in ml:
            for c in classical:
                pairs.append((m, c, cls.FAMILY_ML_CLASSICAL))
        for a in range(len(ml)):
            for b in range(a + 1, len(ml)):
                pairs.append((ml[a], ml[b], cls.FAMILY_ML_ML))
        if not pairs and champion is not None:
            pairs = [(champion, n, cls.FAMILY_CHAMPION) for n in names if n != champion]
        return pairs

    @staticmethod
    def _holm_adjust(pvals) -> np.ndarray:
        """Skorygowane wartości p metodą Holma–Bonferroniego (kontrola FWER); NaN pomijane."""
        p = np.asarray(pvals, dtype=float)
        out = np.full(p.shape, np.nan, dtype=float)
        ok = np.where(np.isfinite(p))[0]
        m = len(ok)
        if m == 0:
            return out
        order = ok[np.argsort(p[ok], kind="mergesort")]
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, min(1.0, (m - rank) * float(p[idx])))
            out[idx] = running
        return out

    @classmethod
    def _apply_holm_by_family(cls, rows: List[Dict[str, Any]], mapping: Dict[str, str]) -> None:
        """Korekta Holma osobno w każdej rodzinie porównań i osobno dla każdej miary (kolumna p)."""
        for fam in sorted({r["family"] for r in rows}):
            idx = [k for k, r in enumerate(rows) if r["family"] == fam]
            for src, dst in mapping.items():
                adj = cls._holm_adjust([rows[k].get(src, float("nan")) for k in idx])
                for pos, k in enumerate(idx):
                    rows[k][dst] = float(adj[pos])

    @classmethod
    def _winner(cls, stat: float, p_adj: float) -> str:
        """Kto jest istotnie lepszy: model_1 (statystyka < 0), model_2 (> 0) lub brak (p_Holm >= alfa)."""
        if not np.isfinite(p_adj) or p_adj >= cls.ALPHA_TESTS or not np.isfinite(stat) or stat == 0.0:
            return "brak"
        return "model_1" if stat < 0 else "model_2"

    def _run_diebold_mariano_comparisons(
        self,
        evaluations: Dict[str, ModelEvaluation],
        champion_name: str,
        test_timestamps: np.ndarray,
        horizon: int,
    ) -> List[Dict[str, Any]]:
        """
        Test Diebolda–Mariano z poprawką HLN na nietkniętym zbiorze testowym (pojedyncze okno).

        Porównania: każdy model ML vs każdy model nieuczeniowy (rodzina potwierdzająca, 3 x 5 = 15 par
        przy pełnym zestawie modeli) oraz modele ML między sobą (rodzina uzupełniająca). Różnice strat
        d_t = L(model_1) - L(model_2) agregowane są po dniach testowych; ujemna statystyka DM oznacza
        mniejszą stratę model_1. Wartości p korygowane metodą Holma osobno w rodzinie i osobno dla straty
        kwadratowej (SE ~ RMSE) i bezwzględnej (AE ~ MAE/WAPE). Uwaga: na jednym oknie 28 dni test ma
        niską moc; podstawą wniosków jest ewaluacja na kroczących oknach.
        """
        dates_ser = pd.Series(pd.to_datetime(test_timestamps))
        errs = {
            n: np.asarray(ev.y_true, dtype=float) - np.asarray(ev.y_pred, dtype=float)
            for n, ev in evaluations.items()
        }
        rows: List[Dict[str, Any]] = []
        for m1, m2, fam in self._comparison_pairs(list(evaluations.keys()), champion_name):
            e1, e2 = errs[m1], errs[m2]
            df_loss = pd.DataFrame({"date": dates_ser, "d_se": (e1 ** 2) - (e2 ** 2), "d_ae": np.abs(e1) - np.abs(e2)})
            daily = df_loss.groupby("date", sort=True).mean()
            dm_se = self._diebold_mariano_from_loss_diff(daily["d_se"].to_numpy(dtype=float), h=horizon)
            dm_ae = self._diebold_mariano_from_loss_diff(daily["d_ae"].to_numpy(dtype=float), h=horizon)
            rows.append({
                "family": fam, "model_1": m1, "model_2": m2, "n_days": int(len(daily)),
                "dm_stat_se": dm_se["dm_stat"], "p_value_se": dm_se["p_value"],
                "dm_stat_ae": dm_ae["dm_stat"], "p_value_ae": dm_ae["p_value"],
                "p_one_se": dm_se["p_value_one_sided"], "p_one_ae": dm_ae["p_value_one_sided"],
                "significant_5pct_se": dm_se["p_value"] < 0.05,   # bez korekty (zachowane dla zgodności)
                "significant_5pct_ae": dm_ae["p_value"] < 0.05,
            })
        self._apply_holm_by_family(rows, {"p_value_se": "p_value_se_holm", "p_value_ae": "p_value_ae_holm",
                                          "p_one_se": "p_one_se_holm", "p_one_ae": "p_one_ae_holm"})
        for r in rows:
            r["winner_se_holm"] = self._winner(r["dm_stat_se"], r["p_value_se_holm"])
            r["winner_ae_holm"] = self._winner(r["dm_stat_ae"], r["p_value_ae_holm"])
            r["significant_holm_se"] = r["winner_se_holm"] != "brak"
            r["significant_holm_ae"] = r["winner_ae_holm"] != "brak"

            def _lab(w: str) -> str:
                return "brak istotnej różnicy" if w == "brak" else f"istotnie lepszy {r['model_1'] if w == 'model_1' else r['model_2']}"

            r["interpretation"] = (
                f"Po korekcie Holma (alfa=0,05, rodzina: {r['family']}): SE - {_lab(r['winner_se_holm'])}; "
                f"AE - {_lab(r['winner_ae_holm'])}."
            )
            r["wniosek"] = r["interpretation"]
        return rows

    @staticmethod
    def _hier_meta(meta_df: Any, n_full: int, series_ids: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
        """Etykiety sklep/kategoria dla wszystkich wierszy (do hierarchii); None gdy brak metadanych."""
        try:
            cs = ForecastingPipelineService._hier_cat_store_full(meta_df)
            if cs is None:
                return None
            return {"cat": cs[0], "store": cs[1]}
        except Exception:
            return None

    def _run_rolling_origin_evaluation(
        self,
        evaluations: Dict[str, ModelEvaluation],
        X: pd.DataFrame,
        y: np.ndarray,
        timestamps: np.ndarray,
        series_ids: np.ndarray,
        n_full: int,
        test_start: pd.Timestamp,
        h_steps: int,
        step_days: int,
        config: PipelineConfig,
        cancel_event: Optional[threading.Event] = None,
        random_state: int = 42,
        n_threads: int = 4,
        hier_meta: Optional[Dict[str, np.ndarray]] = None,
        tuning_end: Optional[pd.Timestamp] = None,
    ) -> Dict[str, Any]:
        """
        Kroczące okna testowe (rolling-origin): K kolejnych, rozłącznych okien o długości horyzontu,
        kończących się na końcu danych. Okno 0 = standardowe okno testowe; okna 1..K-1 leżą tuż przed nim.

        - Modele ML: hiperparametry stałe (z Optuny), parametry modelu dopasowywane od nowa wyłącznie
          na wierszach sprzed początku danego okna (`clone` + `fit`); okno 0 = wynik główny.
        - Modele referencyjne (Naive, MA7, SES) i Croston: parametry (α) estymowane na danych sprzed
          najstarszego okna; prognozy w każdym punkcie korzystają tylko z obserwacji do t-h.
        - SARIMAX: rzędy (AIC) i parametry estymowane OD NOWA przed każdym oknem, wyłącznie na danych sprzed
          okna (tak samo jak modele ML); prognoza w t korzysta wyłącznie z obserwacji do t-h. Koszt: K pełnych
          dopasowań SARIMAX (wyłączane: `config.rolling_sarimax = False`).
        Na wspólnej próbie (szereg x dzień x okno) liczone są: DM (szereg dzienny po K oknach, HLN z h),
        test Wilcoxona na różnicach błędów per szereg oraz bootstrapowy przedział ufności
        (losowanie całych szeregów) dla różnicy WAPE i RMSE lidera względem rywala.

        UWAGA metodyczna: hiperparametry Optuny były dobierane na danych sprzed okna walidacyjnego, które
        obejmują okresy wcześniejszych okien; obciążenie dotyczy wyłącznie hiperparametrów (nie parametrów
        modeli) i, jako optymistyczne dla modeli ML względem baz referencyjnych, jest zaznaczone w raporcie.
        """
        n_req = int(getattr(config, "rolling_windows", 10) or 0)
        ts_arr = pd.to_datetime(pd.Series(timestamps)).to_numpy()
        uniq = np.unique(ts_arr)
        i0 = int(np.searchsorted(uniq, np.datetime64(pd.Timestamp(test_start)), side="left"))
        min_hist = 3 * h_steps
        n_win = int(min(n_req, (i0 - min_hist) // max(1, h_steps) + 1))
        if n_win < 2:
            return {"n_windows": 0, "reason": "zbyt krótka historia na kroczące okna testowe"}

        row_start = []
        for j in range(n_win):
            s_j = uniq[i0 - j * h_steps]
            row_start.append(int(np.searchsorted(ts_arr, s_j, side="left")))
        row_end = [len(y)] + row_start[:-1]
        pool0 = row_start[-1]
        n_pool = len(y) - pool0
        if row_start[-1] < 1000:
            return {"n_windows": 0, "reason": "zbyt mało wierszy treningowych przed najstarszym oknem"}

        pool_idx = np.arange(pool0, len(y))
        y_pool = np.asarray(y[pool_idx], dtype=float)
        sid_pool = np.asarray(series_ids)[pool_idx].astype(str)
        date_pool = ts_arr[pool_idx]
        win_id = np.empty(n_pool, dtype=np.int32)       # 0 = okno testowe (najnowsze), K-1 = najstarsze
        for j in range(n_win):
            win_id[row_start[j] - pool0: row_end[j] - pool0] = j
        non_negative = float(np.min(y[:pool0])) >= 0.0

        preds: Dict[str, np.ndarray] = {}

        # --- Modele referencyjne ---
        base_kinds = [k for k in ("naive", "ma7", "ses") if any(
            n.startswith({"naive": "Naive", "ma7": "Średnia", "ses": "Wygładzanie"}[k]) for n in evaluations)]
        if base_kinds:
            fit_mask = np.arange(len(y)) < pool0
            res = compute_baseline_predictions(
                y_all=y, timestamps=timestamps, series_ids=series_ids, h_steps=h_steps,
                step_days=step_days, kinds=base_kinds, fit_mask=fit_mask,
            )
            for name, d in res.items():
                p = np.asarray(d["pred"], dtype=float)[pool_idx]
                preds[name] = np.maximum(0.0, p) if non_negative else p

        # --- Croston / SBA ---
        if "Croston (SBA)" in evaluations:
            self._check_cancelled(cancel_event)
            m = np.zeros(len(y), dtype=bool)
            m[pool0:] = True
            cr = self._fit_predict_croston_panel(
                y_all=y, timestamps=timestamps, series_ids=series_ids, val_mask=m, test_mask=m,
                horizon=h_steps, alpha=float(getattr(config, "croston_alpha", 0.15)), use_sba=True,
            )
            preds["Croston (SBA)"] = np.asarray(cr.y_pred, dtype=float)

        # --- SARIMAX: ponowne dopasowanie (rzędy wg AIC i parametry) przed każdym oknem, tylko na danych sprzed okna ---
        # Symetrycznie do modeli ML (Tashman 2000: ocena kroczącym początkiem; każdy model re-estymowany przed oknem).
        sar_names = [n for n in evaluations if n.startswith("SARIMAX")]
        if sar_names and bool(getattr(config, "rolling_sarimax", True)):
            sar_out = np.zeros(n_pool, dtype=float)
            for j in range(n_win - 1, -1, -1):          # od najstarszego okna do najnowszego
                self._check_cancelled(cancel_event)
                m_train = np.zeros(len(y), dtype=bool)
                m_train[:row_start[j]] = True
                m_win = np.zeros(len(y), dtype=bool)
                m_win[row_start[j]:row_end[j]] = True
                sar_ev = self._fit_predict_sarimax_panel(
                    y_all=y, X_all=X, timestamps=timestamps, series_ids=series_ids,
                    train_core_mask=m_train, val_mask=np.zeros(len(y), dtype=bool),
                    full_train_mask=m_train, test_mask=m_win, horizon=h_steps,
                    seasonal_period=int(getattr(config, "seasonal_period", 7)), n_threads=n_threads,
                    cancel_event=cancel_event, fit_window=int(getattr(config, "sarimax_fit_window", 0)),
                )
                pj = np.asarray(sar_ev.y_pred, dtype=float)
                sar_out[row_start[j] - pool0: row_end[j] - pool0] = pj[-(row_end[j] - row_start[j]):]
                self.logger.info("SARIMAX: okno kroczące %d/%d dopasowane ponownie.", n_win - j, n_win)
            preds[sar_names[0]] = sar_out

        # --- Modele ML: ponowne dopasowanie parametrów przed każdym oknem, hiperparametry stałe ---
        rng = np.random.default_rng(random_state)
        ml_names = [
            n for n, ev in evaluations.items()
            if not ev.is_baseline and ev.fitted_estimator is not None and hasattr(ev.fitted_estimator, "fit")
            and n.endswith("(Optuna)")
        ]
        for name in ml_names:
            ev = evaluations[name]
            is_rf = name.startswith("Random Forest")
            out = np.zeros(n_pool, dtype=float)
            for j in range(n_win):
                self._check_cancelled(cancel_event)
                a, b = row_start[j] - pool0, row_end[j] - pool0
                if j == 0:
                    out[a:b] = np.asarray(ev.y_pred, dtype=float)       # wynik główny (okno testowe)
                    continue
                n_tr = row_start[j]
                if is_rf and n_tr > 500_000:
                    idx = np.sort(rng.choice(n_tr, size=500_000, replace=False))
                    Xtr, ytr = X.iloc[idx], y[idx]
                else:
                    Xtr, ytr = X.iloc[:n_tr], y[:n_tr]
                Xte = X.iloc[row_start[j]:row_end[j]]
                if is_rf and not RF_NAN_OK:
                    Xtr, Xte = Xtr.fillna(0.0), Xte.fillna(0.0)
                est = clone(ev.fitted_estimator)
                est.fit(Xtr, ytr)
                p = np.asarray(est.predict(Xte), dtype=float)
                out[a:b] = np.maximum(0.0, p) if non_negative else p
                del est, Xtr, Xte
                gc.collect()
            preds[name] = out

        if len(preds) < 2:
            return {"n_windows": 0, "reason": "mniej niż dwa modele w ewaluacji kroczącej"}

        # --- Metryki: per okno i łącznie ---
        def _m(yt: np.ndarray, yp: np.ndarray) -> Dict[str, float]:
            e = yt - yp
            return {
                "MAE": float(np.mean(np.abs(e))),
                "RMSE": float(np.sqrt(np.mean(e ** 2))),
                "WAPE": float(np.sum(np.abs(e)) / max(float(np.sum(np.abs(yt))), 1e-9) * 100.0),
                "Bias_pct": float((np.sum(yp) - np.sum(yt)) / max(float(np.sum(np.abs(yt))), 1e-9) * 100.0),
                "n_obs": int(len(yt)),
            }

        window_starts = [str(pd.Timestamp(uniq[i0 - j * h_steps]).date()) for j in range(n_win)]
        per_window: List[Dict[str, Any]] = []
        pooled: List[Dict[str, Any]] = []
        for name, p in preds.items():
            for j in range(n_win):
                msk = win_id == j
                per_window.append({"model": name, "window": j, "window_start": window_starts[j], **_m(y_pool[msk], p[msk])})
            pooled.append({"model": name, **_m(y_pool, p)})

        # --- Diagnostyka obciążenia sumy prognoz (poziom agregatu: suma po szeregach, dzień po dniu) ---
        bias_diag: List[Dict[str, Any]] = []
        _dfa = pd.DataFrame({"date": date_pool, "y": y_pool})
        for name, p in preds.items():
            _dfa["p"] = p
            agg = _dfa.groupby("date", sort=True)[["y", "p"]].sum()
            sy = max(float(agg["y"].abs().sum()), 1e-9)
            agg_wape = float((agg["y"] - agg["p"]).abs().sum() / sy * 100.0)
            bias_pct = float((agg["p"].sum() - agg["y"].sum()) / sy * 100.0)
            per_win = []
            for j in range(n_win):
                mk = win_id == j
                per_win.append(float((p[mk].sum() - y_pool[mk].sum()) / max(abs(y_pool[mk].sum()), 1e-9) * 100.0))
            same_sign = int(sum(1 for b in per_win if np.sign(b) == np.sign(bias_pct)))
            flag = bool(abs(bias_pct) > 5.0 and same_sign >= max(1, int(0.8 * n_win)))
            bias_diag.append({
                "model": name, "agg_wape_pct": agg_wape, "sum_bias_pct": bias_pct,
                "windows_same_sign": same_sign, "n_windows": int(n_win), "systematic_bias": flag,
                "direction": ("zaniżenie sumy" if bias_pct < 0 else "zawyżenie sumy") if flag else "brak systematycznego obciążenia",
            })

        # --- Testy istotności: każdy model ML vs każdy model nieuczeniowy (+ ML vs ML), korekta Holma ---
        # Lider = najniższy RMSE na wspólnej próbie WSZYSTKICH kroczących okien (jedno kryterium: RMSE)
        champion = min(pooled, key=lambda r: r["RMSE"])["model"]
        codes, uniq_s = pd.factorize(sid_pool, sort=False)
        n_s = len(uniq_s)
        cnt = np.bincount(codes, minlength=n_s).astype(float)
        sum_y = np.bincount(codes, weights=np.abs(y_pool), minlength=n_s)
        n_boot = int(getattr(config, "bootstrap_reps", 1000) or 1000)
        brng = np.random.default_rng(random_state + 7)
        boot_idx = [brng.integers(0, n_s, n_s) for _ in range(n_boot)]

        def _wilc(d: np.ndarray) -> float:
            if not np.any(d != 0.0):
                return 1.0
            try:
                return float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
            except Exception:
                return float("nan")

        def _boot_p(diff: np.ndarray) -> float:
            """Dwustronna wartość p z rozkładu bootstrapowego różnicy (percentylowa)."""
            nb = len(diff)
            lo = (1.0 + float(np.sum(diff <= 0.0))) / (nb + 1.0)
            hi = (1.0 + float(np.sum(diff >= 0.0))) / (nb + 1.0)
            return float(min(1.0, 2.0 * min(lo, hi)))

        def _test_pair(m1: str, m2: str, fam: str) -> Dict[str, Any]:
            e1 = y_pool - preds[m1]
            e2 = y_pool - preds[m2]
            # (a) DM na dziennym szeregu różnic strat po K oknach (n = K*h dni), HLN z h
            dfl = pd.DataFrame({"date": date_pool, "d_se": e1 ** 2 - e2 ** 2, "d_ae": np.abs(e1) - np.abs(e2)})
            daily = dfl.groupby("date", sort=True).mean()
            dm_se = self._diebold_mariano_from_loss_diff(daily["d_se"].to_numpy(float), h=h_steps)
            dm_ae = self._diebold_mariano_from_loss_diff(daily["d_ae"].to_numpy(float), h=h_steps)
            # odporność na zależność wewnątrz okna: DM (HLN) i test t na średnich okien; wniosek wymaga obu (p = max)
            bb_se = self._window_level_t_p(daily["d_se"].to_numpy(float), n_win)
            bb_ae = self._window_level_t_p(daily["d_ae"].to_numpy(float), n_win)
            for _dm, _bb in ((dm_se, bb_se), (dm_ae, bb_ae)):
                _dm["p_hln"], _dm["p_hln_one"] = _dm["p_value"], _dm["p_value_one_sided"]
                _dm["p_value"] = max(_dm["p_value"], _bb["p_two"])
                _dm["p_value_one_sided"] = max(_dm["p_value_one_sided"], _bb["p_one"])
            # (b) poziom szeregów: różnice średnich błędów per szereg + Wilcoxon
            a1 = np.bincount(codes, weights=np.abs(e1), minlength=n_s)
            a2 = np.bincount(codes, weights=np.abs(e2), minlength=n_s)
            s1 = np.bincount(codes, weights=e1 ** 2, minlength=n_s)
            s2 = np.bincount(codes, weights=e2 ** 2, minlength=n_s)
            d_ae_s, d_se_s = (a1 - a2) / cnt, (s1 - s2) / cnt
            # (c) bootstrap klastrowy po szeregach: różnica WAPE [p.p.] i RMSE
            w_diff = np.empty(n_boot)
            r_diff = np.empty(n_boot)
            for bi, ix in enumerate(boot_idx):
                sy = sum_y[ix].sum()
                nn = cnt[ix].sum()
                w_diff[bi] = (a1[ix].sum() - a2[ix].sum()) / max(sy, 1e-9) * 100.0
                r_diff[bi] = math.sqrt(s1[ix].sum() / nn) - math.sqrt(s2[ix].sum() / nn)
            w_pt = (a1.sum() - a2.sum()) / max(sum_y.sum(), 1e-9) * 100.0
            r_pt = math.sqrt(s1.sum() / cnt.sum()) - math.sqrt(s2.sum() / cnt.sum())
            w_lo, w_hi = np.percentile(w_diff, [2.5, 97.5])
            r_lo, r_hi = np.percentile(r_diff, [2.5, 97.5])
            return {
                "family": fam, "model_1": m1, "model_2": m2,
                "n_days": int(len(daily)), "n_series": int(n_s), "n_windows": int(n_win),
                "dm_stat_se": dm_se["dm_stat"], "p_value_se": dm_se["p_value"],
                "dm_stat_ae": dm_ae["dm_stat"], "p_value_ae": dm_ae["p_value"],
                "p_one_se": dm_se["p_value_one_sided"], "p_one_ae": dm_ae["p_value_one_sided"],
                "p_hln_se": dm_se["p_hln"], "p_hln_ae": dm_ae["p_hln"],
                "p_window_se": bb_se["p_two"], "p_window_ae": bb_ae["p_two"],
                "wilcoxon_p_ae": _wilc(d_ae_s), "wilcoxon_p_se": _wilc(d_se_s),
                "share_series_model1_better_ae": float(np.mean(d_ae_s < 0)),
                "wape_diff_pp": float(w_pt), "wape_diff_ci_low": float(w_lo), "wape_diff_ci_high": float(w_hi),
                "rmse_diff": float(r_pt), "rmse_diff_ci_low": float(r_lo), "rmse_diff_ci_high": float(r_hi),
                "p_boot_wape": _boot_p(w_diff), "p_boot_rmse": _boot_p(r_diff),
                "significant_wape_bootstrap": bool(w_lo > 0 or w_hi < 0),
                "significant_rmse_bootstrap": bool(r_lo > 0 or r_hi < 0),
            }

        tests: List[Dict[str, Any]] = [
            _test_pair(m1, m2, fam) for (m1, m2, fam) in self._comparison_pairs(list(preds.keys()), champion)
        ]
        self._apply_holm_by_family(tests, {
            "p_value_se": "p_value_se_holm", "p_value_ae": "p_value_ae_holm", "wilcoxon_p_ae": "wilcoxon_p_ae_holm",
            "p_one_se": "p_one_se_holm", "p_one_ae": "p_one_ae_holm",
            "p_boot_wape": "p_boot_wape_holm", "p_boot_rmse": "p_boot_rmse_holm",
        })
        for t in tests:
            sgn_w = t["wape_diff_pp"]
            sgn_r = t["rmse_diff"]
            verdicts = {
                "DM_SE": self._winner(t["dm_stat_se"], t["p_value_se_holm"]),
                "DM_AE": self._winner(t["dm_stat_ae"], t["p_value_ae_holm"]),
                "Wilcoxon_AE": self._winner(sgn_w, t["wilcoxon_p_ae_holm"]),
                "bootstrap_WAPE": self._winner(sgn_w, t["p_boot_wape_holm"]),
                "bootstrap_RMSE": self._winner(sgn_r, t["p_boot_rmse_holm"]),
            }
            t["winner_se_holm"], t["winner_ae_holm"] = verdicts["DM_SE"], verdicts["DM_AE"]
            t["winner_wilcoxon_holm"] = verdicts["Wilcoxon_AE"]
            t["winner_wape_bootstrap_holm"], t["winner_rmse_bootstrap_holm"] = verdicts["bootstrap_WAPE"], verdicts["bootstrap_RMSE"]
            # test jednostronny H1: model_1 (ML) ma mniejszą stratę; Holm w rodzinie
            t["dm_superior_se"] = bool(t["p_one_se_holm"] < self.ALPHA_TESTS)
            t["dm_superior_ae"] = bool(t["p_one_ae_holm"] < self.ALPHA_TESTS)
            t["significant_holm_se"] = verdicts["DM_SE"] != "brak"
            t["significant_holm_ae"] = verdicts["DM_AE"] != "brak"
            k1 = sum(1 for v in verdicts.values() if v == "model_1")
            k2 = sum(1 for v in verdicts.values() if v == "model_2")
            t["criteria_for_model_1"], t["criteria_for_model_2"] = int(k1), int(k2)
            if k2 > 0:
                t["wniosek"] = f"przewaga {t['model_2']} ({k2}/5 kryteriów po Holmie)"
            elif k1 == 5:
                t["wniosek"] = f"przewaga {t['model_1']} potwierdzona (5/5 kryteriów po Holmie)"
            elif k1 > 0:
                t["wniosek"] = f"przewaga {t['model_1']} częściowa ({k1}/5 kryteriów po Holmie)"
            else:
                t["wniosek"] = "brak istotnej różnicy po korekcie Holma"

        # --- Walidacja zapasu bezpieczeństwa: kalibracja na oknach starszych, ocena na oknie testowym ---
        lead_steps = max(1, int(round(float(getattr(config, "lead_time_days", 7)) / max(1, step_days))))
        service_level = float(getattr(config, "service_level", 0.95))
        try:
            ss_validation = service_level_validation(
                date_pool, sid_pool, y_pool, preds, split_date=test_start,
                lead_time_steps=lead_steps, service_level=service_level,
            )
        except Exception as exc:
            self.logger.warning("Walidacja zapasu bezpieczeństwa pominięta: %s", exc)
            ss_validation = []
        older = win_id > 0
        calibration = {
            name: pd.DataFrame({"d": date_pool[older], "sid": sid_pool[older], "e": (y_pool - p)[older]})
            for name, p in preds.items()
        }

        # --- BWE na wszystkich kroczących oknach (ciągły szereg K*h dni zamiast pojedynczego okna 28 dni) ---
        # Wariancje zamówień i popytu liczone na długiej próbie (jak w literaturze o efekcie byczego bicza);
        # poziom zapasu bezpieczeństwa nie wpływa na BWE (stała znosi się w S_t - S_{t-1}).
        try:
            bullwhip_pooled = bullwhip_analysis(
                date_pool, sid_pool, y_pool, preds, lead_time_steps=lead_steps,
                calibration=calibration, service_level=service_level,
            )
        except Exception as exc:
            self.logger.warning("BWE na wszystkich oknach pominięte: %s", exc)
            bullwhip_pooled = {}

        # --- Uzgadnianie hierarchii na kroczących oknach (zamiast pojedynczego okna) ---
        recon_summary, recon_windows = None, None
        if hier_meta is not None:
            try:
                full_df = pd.DataFrame({
                    "date": pd.to_datetime(timestamps), "sid": np.asarray(series_ids).astype(str),
                    "store": hier_meta["store"], "cat": hier_meta["cat"], "y": np.asarray(y, float),
                })
                bounds = [(row_start[j], row_end[j]) for j in range(n_win)]
                recon_summary, recon_windows = evaluate_reconciliation_rolling(
                    full_df, bounds, preds, pool0, alpha=self.ALPHA_TESTS)
            except Exception as exc:
                self.logger.warning("Uzgadnianie na kroczących oknach pominięte: %s", exc)

        tuning_separated = bool(tuning_end is not None and pd.Timestamp(tuning_end) <= pd.Timestamp(window_starts[-1]))
        return {
            "tuning_separated": tuning_separated,
            "reconciliation_summary": recon_summary,
            "reconciliation_per_window": recon_windows,
            "safety_stock_validation": ss_validation,
            "_calibration": calibration,
            "_bullwhip_pooled": bullwhip_pooled,
            "n_windows": int(n_win),
            "horizon_steps": int(h_steps),
            "window_starts": window_starts,
            "champion": champion,
            "champion_criterion": "RMSE na wspólnej próbie wszystkich kroczących okien",
            "pooled_rmse_ranking": sorted(((r["model"], r["RMSE"]) for r in pooled), key=lambda t: t[1]),
            "n_series": int(n_s),
            "n_obs": int(n_pool),
            "bootstrap_reps": int(n_boot),
            "excluded_models": [n for n in evaluations if n not in preds],
            "sarimax_included": bool(sar_names and bool(getattr(config, "rolling_sarimax", True))),
            "per_window": per_window,
            "pooled": pooled,
            "bias_diagnostics": bias_diag,
            "tests": tests,
            "caveat": (
                (
                    "Hiperparametry Optuny dobrano wyłącznie na danych sprzed najstarszego okna ewaluacyjnego "
                    "(strojenie rozdzielone od oceny). "
                    if tuning_separated else
                    "Hiperparametry Optuny dobrano na danych sprzed okna walidacyjnego, które częściowo pokrywają się "
                    "z okresem wcześniejszych okien (obciążenie optymistyczne dla modeli ML). "
                ) +
                "Parametry modeli ML oraz rzędy i parametry SARIMAX ponownie dopasowano przed każdym oknem "
                "(wyłącznie na danych sprzed okna). "
                + (
                    "Progi winsoryzacji odstających estymowano na danych sprzed najstarszego okna. "
                    if tuning_separated else
                    "Próg winsoryzacji odstających estymowano na danych do początku okna testowego. "
                ) +
                "Wartości p skorygowano metodą Holma osobno w rodzinie (ML vs klasyczny: "
                f"{sum(1 for t in tests if t['family'] == 'ML vs klasyczny')} par; ML vs ML: "
                f"{sum(1 for t in tests if t['family'] == 'ML vs ML')} pary) "
                "i osobno dla każdej miary; wniosek o przewadze wymaga zgodności kryteriów (DM-SE, DM-AE, Wilcoxon, "
                "bootstrap WAPE i RMSE)."
            ),
        }

    @classmethod
    def diebold_mariano_test(
        cls,
        y_true: np.ndarray,
        y_pred_1: np.ndarray,
        y_pred_2: np.ndarray,
        h: int = 1,
        loss: str = "SE",
    ) -> Dict[str, Any]:
        """Interfejs zgodny wstecz dla bezpośredniego testu Diebold-Mariano (1995) + HLN."""
        e1 = np.asarray(y_true, dtype=float) - np.asarray(y_pred_1, dtype=float)
        e2 = np.asarray(y_true, dtype=float) - np.asarray(y_pred_2, dtype=float)
        d = (np.abs(e1) - np.abs(e2)) if loss.upper() == "AE" else ((e1**2) - (e2**2))
        return cls._diebold_mariano_from_loss_diff(d=d, h=h)

    @staticmethod
    def _window_level_t_p(d: np.ndarray, n_windows: int) -> Dict[str, float]:
        """
        Test t na średnich różnic strat z K rozłącznych okien prognozy (jednostka = okno, df = K-1).
        Okna mają różne punkty startowe prognoz i są praktycznie niezależne, natomiast błędy wewnątrz okna
        (wspólny początek, kroki 1..h) są silnie skorelowane. Statystyka DM na ciągłym szeregu dziennym
        zakłada zależność typu MA(h-1) i na takiej strukturze jest liberalna (symulacje: rozmiar ok. 10-11%
        zamiast 5%); test na średnich okien zachowuje nominalny poziom. Zwraca p jednostronne (H1: strata
        modelu 1 mniejsza) i dwustronne.
        """
        d = np.asarray(d, dtype=float)
        K = int(n_windows)
        if K < 3 or len(d) < K or not np.isfinite(d).all():
            return {"p_one": 1.0, "p_two": 1.0}
        m = np.array([c.mean() for c in np.array_split(d, K)])
        sd = float(m.std(ddof=1))
        if sd <= 1e-15:
            return {"p_one": 0.0 if m.mean() < 0 else 1.0, "p_two": 0.0 if m.mean() != 0 else 1.0}
        t = float(m.mean() / (sd / math.sqrt(K)))
        return {"p_one": float(stats.t.cdf(t, K - 1)), "p_two": float(2.0 * stats.t.sf(abs(t), K - 1))}

    @staticmethod
    def _diebold_mariano_from_loss_diff(
        d: np.ndarray,
        h: int = 1,
    ) -> Dict[str, Any]:
        """Test Diebold-Mariano z poprawką Harveya-Leybourne'a-Newbolda (HLN, 1997)."""
        n = len(d)
        if n < 4:
            return {
                "dm_stat": 0.0,
                "p_value": 1.0,
                "p_value_one_sided": 1.0,
                "interpretation": "Zbyt krótka próba testowa dla testu DM.",
            }

        d_mean = float(np.mean(d))
        d_centered = d - d_mean

        gamma_0 = float(np.dot(d_centered, d_centered) / n)
        long_run_var = gamma_0
        max_lag = min(max(0, h - 1), n - 2)
        for lag in range(1, max_lag + 1):
            weight = 1.0 - lag / (max_lag + 1.0)
            gamma_k = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
            long_run_var += 2.0 * weight * gamma_k

        if long_run_var <= 1e-15:
            return {
                "dm_stat": 0.0,
                "p_value": 1.0,
                "p_value_one_sided": 1.0,
                "interpretation": "Brak istotnej różnicy (zerowa wariancja długookresowa).",
            }

        dm_raw = d_mean / math.sqrt(long_run_var / n)
        h_eff = max(1, min(h, n - 1))
        hln_factor = math.sqrt(
            max(1e-9, (n + 1.0 - 2.0 * h_eff + (h_eff * (h_eff - 1.0)) / n) / n)
        )
        dm_stat = float(dm_raw * hln_factor)
        p_value = float(2.0 * stats.t.sf(abs(dm_stat), df=n - 1))
        # H1 (jednostronna): strata modelu 1 jest MNIEJSZA niż modelu 2 (dm_stat < 0)
        p_one = float(stats.t.cdf(dm_stat, df=n - 1))

        if p_value < 0.05:
            winner = "Model 1" if dm_stat < 0 else "Model 2"
            interp = f"Istotna statystycznie przewaga: {winner} (p={p_value:.4f} < 0.05)"
        else:
            interp = f"Brak istotnej różnicy na poziomie α=0.05 (p={p_value:.4f})"

        return {
            "dm_stat": dm_stat,
            "p_value": p_value,
            "p_value_one_sided": p_one,
            "interpretation": interp,
        }


    def _run_feature_ablation(
        self,
        evaluations: Dict[str, ModelEvaluation],
        best_eval: ModelEvaluation,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        feature_groups: Dict[str, List[str]],
        n_threads: int = 4,
        cancel_event: Optional[threading.Event] = None,
        max_rows: int = 200_000,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        target_eval = best_eval
        ablation_model_label = best_eval.name

        if target_eval.fitted_estimator is None or not hasattr(target_eval.fitted_estimator, "fit"):
            ml_candidates = [
                ev
                for ev in evaluations.values()
                if ev.fitted_estimator is not None and hasattr(ev.fitted_estimator, "fit")
            ]
            if ml_candidates:
                target_eval = min(ml_candidates, key=lambda e: e.val_rmse)
                ablation_model_label = f"{target_eval.name} (najlepszy model cechowy)"
            else:
                surrogate = RandomForestRegressor(
                    n_estimators=100, max_depth=8, random_state=42, n_jobs=n_threads
                )
                surrogate.fit(X_train, y_train)
                pred_full = surrogate.predict(X_test)
                base_rmse = float(np.sqrt(mean_squared_error(y_test, pred_full)))
                base_mae = float(mean_absolute_error(y_test, pred_full))
                target_eval = ModelEvaluation(
                    name="Random Forest (surogat cechowy)",
                    y_true=y_test,
                    y_pred=pred_full,
                    lower_ci=pred_full,
                    upper_ci=pred_full,
                    metrics={"RMSE": base_rmse, "MAE": base_mae},
                    fitted_estimator=surrogate,
                )
                ablation_model_label = target_eval.name

        reported_rmse = float(target_eval.metrics["RMSE"])
        reported_mae = float(target_eval.metrics["MAE"])
        estimator = target_eval.fitted_estimator

        # Spójna wartość odniesienia: wszystkie warianty (pełny i bez grupy) są dopasowywane TĄ SAMĄ
        # procedurą (klon estymatora, te same dane treningowe/podpróba, ta sama ewaluacja), dzięki czemu
        # różnica ΔRMSE wynika wyłącznie z usunięcia grupy cech. RMSE modelu raportowanego w rankingu
        # podajemy osobno jako wartość informacyjną.
        subsampled = len(X_train) > max_rows
        if subsampled:
            idx = subsample_rows(np.arange(len(X_train)), max_rows, np.random.default_rng(random_state))
            X_train, y_train = X_train.iloc[idx], y_train[idx]
        est_ref = clone(estimator)
        est_ref.fit(X_train, y_train)
        p_ref = np.asarray(est_ref.predict(X_test), dtype=float)
        if np.min(y_train) >= 0:
            p_ref = np.maximum(0.0, p_ref)
        base_rmse = float(np.sqrt(mean_squared_error(y_test, p_ref)))
        base_mae = float(mean_absolute_error(y_test, p_ref))
        rel_gap = (base_rmse - reported_rmse) / reported_rmse * 100.0 if reported_rmse > 1e-12 else 0.0
        reference_note = (
            f"RMSE pełnego zestawu cech w ablacji (refit referencyjny, {len(X_train)} wierszy"
            f"{', podpróba' if subsampled else ''}) = {base_rmse:.4f}; RMSE modelu w rankingu testowym = "
            f"{reported_rmse:.4f} (różnica {rel_gap:+.2f}%). "
            + ("Wartości są zgodne." if abs(rel_gap) < 0.05 else
               "Różnica wynika z innego zbioru uczącego/podpróbkowania; ΔRMSE liczono względem wartości referencyjnej.")
        )

        entries: List[Dict[str, Any]] = [
            {
                "group": f"Pełny zestaw cech [{ablation_model_label}]",
                "removed_features": [],
                "n_features_remaining": int(X_train.shape[1]),
                "rmse": base_rmse,
                "mae": base_mae,
                "delta_rmse": 0.0,
                "delta_rmse_pct": 0.0,
                "delta_mae": 0.0,
            }
        ]

        all_cols = list(X_train.columns)
        for group_name, cols in feature_groups.items():
            self._check_cancelled(cancel_event)
            cols_present = [c for c in cols if c in all_cols]
            remaining_cols = [c for c in all_cols if c not in cols_present]
            if not cols_present or not remaining_cols:
                continue

            try:
                est_abl = clone(estimator)
                est_abl.fit(X_train[remaining_cols], y_train)
                pred_abl = np.asarray(est_abl.predict(X_test[remaining_cols]), dtype=float)
                if np.min(y_train) >= 0:
                    pred_abl = np.maximum(0.0, pred_abl)

                rmse_abl = float(np.sqrt(mean_squared_error(y_test, pred_abl)))
                mae_abl = float(mean_absolute_error(y_test, pred_abl))
                delta_rmse = rmse_abl - base_rmse
                delta_rmse_pct = (delta_rmse / base_rmse * 100.0) if base_rmse > 1e-12 else 0.0

                entries.append(
                    {
                        "group": f"Bez: {group_name}",
                        "removed_features": cols_present,
                        "n_features_remaining": len(remaining_cols),
                        "rmse": rmse_abl,
                        "mae": mae_abl,
                        "delta_rmse": delta_rmse,
                        "delta_rmse_pct": delta_rmse_pct,
                        "delta_mae": mae_abl - base_mae,
                    }
                )
            except Exception as exc:
                self.logger.debug("Pominięto grupę ablacji '%s': %s", group_name, exc)

        entries_sorted = [entries[0]] + sorted(
            entries[1:], key=lambda r: r["delta_rmse"], reverse=True
        )
        return {
            "evaluated_model": ablation_model_label,
            "baseline_rmse": base_rmse,
            "baseline_mae": base_mae,
            "reported_test_rmse": reported_rmse,
            "reference_note": reference_note,
            "ablation_table": entries_sorted,
        }


    def _run_lpt_amdahl_benchmark(
        self,
        df_merged: pd.DataFrame,
        X: pd.DataFrame,
        y: np.ndarray,
        config: PipelineConfig,
        cancel_event: Optional[threading.Event] = None,
        group_values: Optional[np.ndarray] = None,
        timestamps: Optional[np.ndarray] = None,
        horizon_steps: int = 28,
        monitor: Optional[ResourceMonitor] = None,
    ) -> Dict[str, Any]:
        """
        Pomiar skalowalności na RZECZYWISTYCH, najbardziej czasochłonnych etapach potoku
        (a nie na mikrobenchmarku narzutu szeregowania):

        1. `sarimax` — rzeczywisty worker SARIMAX (`sarimax_fit_series`: wybór specyfikacji wg AIC
           + prognozy z kroczącym początkiem) uruchamiany w puli PROCESÓW dla p = 1, 2, 4, 6, 12
           na liczbie szeregów `scalability_series` (domyślnie 16, najdłuższe szeregi, kolejność LPT).
        2. `model_training` — rzeczywiste dopasowanie modelu gradientowego (LightGBM/XGBoost, funkcja
           straty Tweedie dla y >= 0) na macierzy cech X o rozmiarze takim jak w strojeniu
           (do `tuning_max_rows` wierszy), z n_jobs = p (równoległość wątkowa wewnątrz modelu).

        Dla każdego etapu i każdego p mierzony jest czas ścianowy T(p) oraz szczytowe RSS
        (proces główny + procesy potomne). Zwracany jest etap dominujący (największe T(1))
        w polach zgodnych ze starym formatem oraz pełne wyniki w `stages`.
        """
        worker_counts = [1, 2, 4, 6, 12]
        cpu_count = os.cpu_count() or 1
        mon = monitor or ResourceMonitor(float(getattr(config, "ram_limit_gb", 8.0) or 8.0), self.logger)
        n_bench_series = int(getattr(config, "scalability_series", 24) or 24)
        stages: Dict[str, Dict[str, Any]] = {}

        n_repeats = max(1, int(getattr(config, "scalability_repeats", 2) or 2))

        def _best_of(fn) -> float:
            """Czas ścianowy: minimum z n_repeats powtórzeń (zalecenie dla mikropomiarów, np. timeit)."""
            vals = []
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                fn()
                vals.append(time.perf_counter() - t0)
            return float(min(vals))

        def _finish_stage(name: str, label: str, times: Dict[int, float], peaks: Dict[int, float],
                          n_tasks: int, backend: str, startup: Optional[Dict[int, float]] = None) -> Dict[str, Any]:
            t1 = max(times[1], 1e-9)
            speed = [t1 / max(times[p], 1e-9) for p in worker_counts]
            eff = [s / p for s, p in zip(speed, worker_counts)]
            # Estymacja ułamka sekwencyjnego s z pomiarów (mediana po p > 1; bez przetrenowanych p > liczba rdzeni)
            usable = [p for p in worker_counts if 1 < p <= cpu_count] or [p for p in worker_counts if p > 1]
            s_est = []
            for p in usable:
                s_emp = speed[worker_counts.index(p)]
                s_est.append(float(np.clip(((1.0 / max(s_emp, 1e-6)) - (1.0 / p)) / (1.0 - 1.0 / p), 0.0, 1.0)))
            s_ser = float(np.median(s_est)) if s_est else 1.0
            # Ograniczenie ziarnistości: przy n zadaniach o zbliżonym koszcie S(p) <= n / ceil(n / p)
            gran = [float(n_tasks / math.ceil(n_tasks / p)) if n_tasks > 0 else float(p) for p in worker_counts]
            warns: List[str] = []
            if backend == "processes" and n_tasks < 2 * max(worker_counts):
                warns.append(
                    f"Liczba zadań ({n_tasks}) jest mniejsza niż 2·p_max ({2 * max(worker_counts)}): przyspieszenie "
                    f"ogranicza ziarnistość (S(p) <= n/ceil(n/p)), a nie ułamek sekwencyjny Amdahla.")
            if any(sp < 1.0 for p, sp in zip(worker_counts, speed) if p > 1):
                warns.append("S(p) < 1 dla części p: narzut równoległości przewyższa zysk (zbyt mało pracy na zadanie).")
            if any(p > cpu_count for p in worker_counts):
                warns.append(f"p > liczba rdzeni logicznych ({cpu_count}): pomiary dla tych p dotyczą nadsubskrypcji.")
            return {
                "name": name,
                "label": label,
                "backend": backend,
                "worker_counts": list(worker_counts),
                "empirical_times_sec": [times[p] for p in worker_counts],
                "empirical_speedup": speed,
                "parallel_efficiency": eff,
                "amdahl_theoretical_speedup": [1.0 / (s_ser + (1.0 - s_ser) / p) for p in worker_counts],
                "serial_fraction_s": s_ser,
                "max_theoretical_speedup": 1.0 / max(s_ser, 1e-6),
                "peak_rss_gb_by_p": {int(p): float(peaks[p]) for p in worker_counts},
                "n_tasks": int(n_tasks),
                "granularity_bound_by_p": gran,
                "pool_startup_sec_by_p": ({int(k): float(v) for k, v in startup.items()} if startup else {}),
                "repeats": int(n_repeats),
                "warnings": warns,
            }

        # ---------- Etap 1: SARIMAX (rzeczywisty worker, pula procesów) ----------
        lpt_weights: List[Tuple[str, float]] = []
        if HAS_STATSMODELS and group_values is not None and timestamps is not None and len(group_values) == len(y):
            try:
                s_period = max(2, int(getattr(config, "seasonal_period", 7)))
                fw = int(getattr(config, "sarimax_fit_window", 0))
                fit_window = 10**9 if fw <= 0 else max(4 * s_period, fw)
                non_negative = bool(np.nanmin(y) >= 0.0) if len(y) else True
                df_idx = pd.DataFrame({
                    "row_idx": np.arange(len(y)),
                    "date": pd.to_datetime(timestamps),
                    "series_id": np.asarray(group_values).astype(str),
                    "y": np.asarray(y, dtype=float),
                })
                groups = sorted(df_idx.groupby("series_id", observed=True), key=lambda kv: len(kv[1]), reverse=True)
                groups = [g for g in groups if len(g[1]) >= 8][:max(2, n_bench_series)]
                payloads: List[Dict[str, Any]] = []
                for sid, grp in groups:
                    g = grp.sort_values("date")
                    n = len(g)
                    h = int(min(horizon_steps, max(1, n // 4)))
                    val_loc = np.zeros(n, dtype=bool)
                    val_loc[n - h:] = True            # punkty oceny jak w walidacji (ostatnie h obserwacji)
                    tr_loc = ~val_loc
                    payloads.append({
                        "sid": str(sid), "r_idx": g["row_idx"].to_numpy(dtype=int),
                        "y_seq": g["y"].to_numpy(dtype=np.float64), "exog": None,
                        "tr_core_local": tr_loc, "val_local": val_loc, "test_local": np.zeros(n, dtype=bool),
                        "n_full_train": int(tr_loc.sum()), "horizon": int(horizon_steps), "s_period": s_period,
                        "fit_window": fit_window, "non_negative": non_negative,
                    })
                if len(payloads) >= 4:
                    lpt_weights = [(p_["sid"], float(len(p_["y_seq"]))) for p_ in payloads]
                    from concurrent.futures import ProcessPoolExecutor
                    sarimax_fit_series(payloads[-1])      # rozgrzewka (import statsmodels w procesie głównym)
                    times: Dict[int, float] = {}
                    peaks: Dict[int, float] = {}
                    startup: Dict[int, float] = {}
                    smallest = min(payloads, key=lambda pl: len(pl["y_seq"]))
                    for p in worker_counts:
                        self._check_cancelled(cancel_event)
                        gc.collect()
                        with mon.sample_peak() as sampler:
                            if p == 1:
                                times[p] = _best_of(lambda: [sarimax_fit_series(pl) for pl in payloads])
                            else:
                                # pula rozgrzana PRZED pomiarem (start procesów i import statsmodels na Windows
                                # to jednorazowy koszt); koszt startu raportowany osobno (pool_startup_sec_by_p)
                                t_s = time.perf_counter()
                                with ProcessPoolExecutor(max_workers=p) as pool:
                                    for fut in [pool.submit(sarimax_fit_series, smallest) for _ in range(p)]:
                                        fut.result()
                                    startup[p] = time.perf_counter() - t_s
                                    times[p] = _best_of(
                                        lambda: [f.result() for f in [pool.submit(sarimax_fit_series, pl) for pl in payloads]])
                        peaks[p] = sampler.peak_gb
                    stages["sarimax"] = _finish_stage(
                        "sarimax", "SARIMAX (rzeczywisty worker, pula procesów)", times, peaks,
                        len(payloads), "processes", startup)
            except PipelineCancelledError:
                raise
            except Exception as exc:
                self.logger.warning("Benchmark etapu SARIMAX pominięty: %s", exc)
                stages.pop("sarimax", None)

        # ---------- Etap 2: trening modelu gradientowego (rzeczywiste X, y; n_jobs = p) ----------
        try:
            cap = int(getattr(config, "tuning_max_rows", 200_000) or 200_000)
            n_rows = len(y)
            if n_rows >= 200 and (HAS_LIGHTGBM or HAS_XGBOOST):
                rng = np.random.default_rng(int(getattr(config, "random_state", 42) or 42))
                idx = np.sort(rng.choice(n_rows, size=min(cap, n_rows), replace=False))
                Xb = np.nan_to_num(X.iloc[idx].to_numpy(dtype=np.float32), nan=0.0)
                yb = np.asarray(y, dtype=np.float64)[idx]
                use_tw = bool(np.nanmin(yb) >= 0.0)

                def _fit(p: int) -> None:
                    if HAS_LIGHTGBM:
                        mdl = lgb.LGBMRegressor(
                            n_estimators=200, num_leaves=63, learning_rate=0.1, n_jobs=p, random_state=42,
                            objective="tweedie" if use_tw else "regression", verbose=-1)
                    else:
                        mdl = xgb.XGBRegressor(
                            n_estimators=200, max_depth=6, learning_rate=0.1, n_jobs=p, random_state=42,
                            tree_method="hist", objective="reg:tweedie" if use_tw else "reg:squarederror")
                    mdl.fit(Xb, yb)

                _fit(1)  # rozgrzewka
                times2: Dict[int, float] = {}
                peaks2: Dict[int, float] = {}
                for p in worker_counts:
                    self._check_cancelled(cancel_event)
                    gc.collect()
                    with mon.sample_peak() as sampler:
                        times2[p] = _best_of(lambda: _fit(p))
                    peaks2[p] = sampler.peak_gb
                stages["model_training"] = _finish_stage(
                    "model_training",
                    "Trening modelu gradientowego (LightGBM/XGBoost, wątki)", times2, peaks2, 1, "threads")
        except PipelineCancelledError:
            raise
        except Exception as exc:
            self.logger.warning("Benchmark etapu treningu modelu pominięty: %s", exc)
            stages.pop("model_training", None)

        if not stages:
            # Awaryjnie: brak statsmodels/boostingu i za mało szeregów — wynik pusty, ale zgodny formatem
            stages["none"] = _finish_stage(
                "none", "brak danych do pomiaru", {p: 1.0 for p in worker_counts},
                {p: 0.0 for p in worker_counts}, 0, "none")

        dominant = max(stages.values(), key=lambda st: st["empirical_times_sec"][0])
        if not lpt_weights:
            lpt_weights = [(f"zadanie_{i}", 1.0) for i in range(max(1, dominant["n_tasks"]))]
        lpt_schedules = {p: self._compute_lpt_schedule(lpt_weights, num_workers=p) for p in worker_counts}

        out = {k: dominant[k] for k in (
            "worker_counts", "empirical_times_sec", "empirical_speedup", "amdahl_theoretical_speedup",
            "parallel_efficiency", "serial_fraction_s", "max_theoretical_speedup")}
        out.update({
            "parallel_fraction_p": max(0.0, 1.0 - dominant["serial_fraction_s"]),
            "n_scheduled_tasks": dominant["n_tasks"],
            "cpu_count": cpu_count,
            "oversubscribed_p": [p for p in worker_counts if p > cpu_count],
            "lpt_schedules": lpt_schedules,
            "dominant_stage": dominant["name"],
            "stages": stages,
            "measurement": "real_stages",
        })
        return out

    @staticmethod
    def _compute_lpt_schedule(
        task_weights: List[Tuple[str, float]],
        num_workers: int,
    ) -> Dict[str, Any]:
        """Algorytm zachłanny LPT (Longest Processing Time first)."""
        sorted_tasks = sorted(task_weights, key=lambda x: x[1], reverse=True)
        worker_heap: List[Tuple[float, int]] = [(0.0, w_id) for w_id in range(num_workers)]
        heapq.heapify(worker_heap)

        assignments: Dict[int, List[str]] = {w_id: [] for w_id in range(num_workers)}
        worker_loads: Dict[int, float] = {w_id: 0.0 for w_id in range(num_workers)}

        for task_id, weight in sorted_tasks:
            curr_load, w_id = heapq.heappop(worker_heap)
            new_load = curr_load + weight
            assignments[w_id].append(task_id)
            worker_loads[w_id] = new_load
            heapq.heappush(worker_heap, (new_load, w_id))

        loads = list(worker_loads.values())
        makespan = max(loads) if loads else 0.0
        mean_load = float(np.mean(loads)) if loads else 0.0
        imbalance_ratio = (makespan / mean_load) if mean_load > 1e-12 else 1.0

        return {
            "num_workers": num_workers,
            "estimated_makespan": makespan,
            "imbalance_ratio": imbalance_ratio,
            "worker_loads": worker_loads,
            "assignments": assignments,
        }

    @staticmethod
    def _detect_group_column(df: pd.DataFrame, config: PipelineConfig) -> Optional[str]:
        """Wyszukuje kolumnę identyfikatora SKU/sklepu/szeregu, jeśli występuje w zbiorze."""
        if "series_id" in df.columns and df["series_id"].nunique() >= 2:
            return "series_id"

        explicit = getattr(config, "group_column", None) or getattr(config, "sku_column", None)
        if explicit and explicit in df.columns:
            return str(explicit)

        for candidate in (
            "sku",
            "sku_id",
            "item_id",
            "item_nbr",
            "product_id",
            "store_id",
            "store_nbr",
            "store",
            "series_id",
        ):
            for col in df.columns:
                if col.lower() == candidate and 2 <= df[col].nunique() <= 500:
                    return str(col)
        return None


    @staticmethod
    def _resolve_selected_threads(config: PipelineConfig) -> int:
        raw_threads = getattr(config, "selected_threads", None)
        if raw_threads is None:
            raw_threads = getattr(config, "max_workers", os.cpu_count() or 4)
        return max(1, int(raw_threads))

    @staticmethod
    def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Oblicza zestaw biznesowych i statystycznych metryk jakości prognozy."""
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)

        mae = float(mean_absolute_error(yt, yp))
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))

        denom_sum = float(np.sum(np.abs(yt)))
        wape = float(np.sum(np.abs(yt - yp)) / denom_sum * 100.0) if denom_sum > 1e-12 else 0.0

        smape_denom = np.abs(yt) + np.abs(yp)
        valid_smape = smape_denom > 1e-12
        smape = (
            float(np.mean(2.0 * np.abs(yt[valid_smape] - yp[valid_smape]) / smape_denom[valid_smape]) * 100.0)
            if np.any(valid_smape)
            else 0.0
        )

        r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.std(yt) > 1e-12 else 0.0
        bias = float(np.mean(yp - yt))

        # MAPE liczone wyłącznie dla obserwacji o dodatnim popycie (dla zer jest nieokreślone)
        pos = np.abs(yt) > 1e-9
        mape = float(np.mean(np.abs(yt[pos] - yp[pos]) / np.abs(yt[pos])) * 100.0) if np.any(pos) else 0.0

        # Odchylenie Tweedie (p=1.5) — funkcja straty dopasowana do popytu nieujemnego z zerami
        tweedie = float("nan")
        if np.all(yt >= 0):
            try:
                tweedie = float(mean_tweedie_deviance(yt, np.maximum(yp, 1e-6), power=1.5))
            except ValueError:
                pass

        return {
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
            "WAPE": wape,
            "Tweedie_dev": tweedie,
            "sMAPE": smape,
            "R2": r2,
            "Bias": bias,
        }

    @staticmethod
    def _resolve_enabled_models(config: PipelineConfig) -> List[str]:
        """Odczytuje aktywne modele z PipelineConfig."""
        explicit_list = getattr(config, "models", None) or getattr(config, "enabled_models", None)
        if explicit_list:
            normalized = [str(m).lower().strip() for m in explicit_list]
            mapped: List[str] = []
            for m in normalized:
                if m.startswith("naive") or "seasonal naive" in m:
                    mapped.append("naive")
                elif m in ("ma7", "ma", "moving_average") or "krocz" in m:
                    mapped.append("ma7")
                elif m == "ses" or "wyg" in m or "smoothing" in m:
                    mapped.append("ses")
                elif "croston" in m:
                    mapped.append("croston")
                elif "sarimax" in m or "arima" in m:
                    mapped.append("sarimax")
                elif "rf" in m or "forest" in m:
                    mapped.append("rf")
                elif "xgb" in m:
                    mapped.append("xgboost")
                elif "lgb" in m or "light" in m:
                    mapped.append("lightgbm")
            if mapped:
                return list(dict.fromkeys(mapped))

        selected: List[str] = ["naive", "ma7", "ses"]
        if getattr(config, "use_croston", True):
            selected.append("croston")
        if getattr(config, "use_sarimax", True):
            selected.append("sarimax")
        if getattr(config, "use_rf", True):
            selected.append("rf")
        if getattr(config, "use_xgboost", True):
            selected.append("xgboost")
        if getattr(config, "use_lightgbm", True):
            selected.append("lightgbm")
        return selected

    @staticmethod
    def _check_cancelled(cancel_event: Optional[threading.Event]) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise PipelineCancelledError("Obliczenia zostały przerwane przez użytkownika.")

    def _build_pipeline_result(
        self,
        config: PipelineConfig,
        evaluations: Dict[str, ModelEvaluation],
        best_model_name: str,
        ts_train: np.ndarray,
        y_train: np.ndarray,
        ts_test: np.ndarray,
        y_test: np.ndarray,
        intermittency: Dict[str, Any],
        dm_results: List[Dict[str, Any]],
        ablation_results: Dict[str, Any],
        amdahl_lpt_results: Dict[str, Any],
        data_summary: Dict[str, Any],
        feature_names: List[str],
        elapsed_sec: float,
        extra: Optional[Dict[str, Any]] = None,
    ) -> PipelineResult:
        best_eval = evaluations[best_model_name]

        models_metrics: Dict[str, Dict[str, float]] = {}
        for name, ev in evaluations.items():
            m_dict = dict(ev.metrics)
            if np.isfinite(ev.val_rmse):
                m_dict["Val_RMSE"] = ev.val_rmse
            models_metrics[name] = m_dict

        models_predictions: Dict[str, np.ndarray] = {
            name: ev.y_pred for name, ev in evaluations.items()
        }
        models_params: Dict[str, Dict[str, Any]] = {
            name: dict(ev.params) for name, ev in evaluations.items()
        }

        payload: Dict[str, Any] = {
            "config": config,
            "dataset_label": str(getattr(config, "dataset_label", "custom_csv")),
            "best_model_name": best_model_name,
            "best_model": best_model_name,
            "best_metrics": dict(best_eval.metrics),
            "metrics": dict(best_eval.metrics),
            "models_metrics": models_metrics,
            "models_predictions": models_predictions,
            "models_params": models_params,
            "train_timestamps": ts_train,
            "y_train": y_train,
            "test_timestamps": ts_test,
            "y_test": y_test,
            "y_pred": best_eval.y_pred,
            "lower_ci": best_eval.lower_ci,
            "upper_ci": best_eval.upper_ci,
            "intermittency_stats": intermittency,
            "dm_test_results": dm_results,
            "dm_results": dm_results,
            "ablation_results": ablation_results,
            "amdahl_lpt_results": amdahl_lpt_results,
            "data_summary": data_summary,
            "feature_names": feature_names,
            "elapsed_sec": elapsed_sec,
            "execution_time_sec": elapsed_sec,
        }
        payload.update(extra or {})

        if dataclasses.is_dataclass(PipelineResult):
            filtered_payload: Dict[str, Any] = {}
            for f in dataclasses.fields(PipelineResult):
                if f.name in payload:
                    filtered_payload[f.name] = payload[f.name]
                elif (
                    f.default is dataclasses.MISSING
                    and f.default_factory is dataclasses.MISSING
                ):
                    filtered_payload[f.name] = None
            result_obj = PipelineResult(**filtered_payload)
        else:
            sig = inspect.signature(PipelineResult.__init__)
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if accepts_kwargs:
                result_obj = PipelineResult(**payload)
            else:
                filtered_payload = {}
                for pname, param in sig.parameters.items():
                    if pname == "self":
                        continue
                    if pname in payload:
                        filtered_payload[pname] = payload[pname]
                    elif param.default is inspect.Parameter.empty:
                        filtered_payload[pname] = None
                result_obj = PipelineResult(**filtered_payload)

        for k, v in payload.items():
            if not hasattr(result_obj, k):
                setattr(result_obj, k, v)

        return result_obj