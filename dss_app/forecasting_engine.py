"""
Warstwa logiki operacyjnej (Forecasting Engine) dla systemu DSS.

Zawiera:
- ForecastingPipelineService: główny orkiestrator potoku prognozowania.
- Diagnostykę szeregów (Syntetos-Boylan: ADI, CV^2) liczoną oddzielnie per szereg (series_id)
  z uzupełnieniem brakujących dat zerami, aby uniknąć zniekształcenia na panelach.
- Modele jednowymiarowe (Croston/SBA, SARIMAX, Seasonal Naive) estymowane per szereg (series_id)
  w kroczącym protokole h-kroków naprzód (sprawiedliwe porównanie z modelami ML).
- Modele ML z optymalizacją Optuna (RandomForest, XGBoost, LightGBM), walidacją krzyżową po czasie (PanelTimeSeriesSplit), stratą Tweedie (XGB/LGBM),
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
from .hierarchy import evaluate_hierarchy
from .inventory import bullwhip_analysis
from .models import FIXED_HORIZON_DAYS, PipelineConfig, PipelineResult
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

    @staticmethod
    def _profile_to_df(profiler: Any, top: int = 40) -> pd.DataFrame:
        import pstats

        st = pstats.Stats(profiler)
        rows = []
        for (fname, line, func), (cc, nc, tt, ct, _callers) in st.stats.items():  # type: ignore[attr-defined]
            rows.append(
                {
                    "funkcja": f"{os.path.basename(fname)}:{line}({func})",
                    "wywolania": int(nc),
                    "czas_wlasny_s": float(tt),
                    "czas_skumulowany_s": float(ct),
                }
            )
        df = pd.DataFrame(rows).sort_values("czas_skumulowany_s", ascending=False).head(top)
        return df.reset_index(drop=True)

    def run(
        self,
        config: PipelineConfig,
        progress_callback: Optional[ProgressCallback] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> PipelineResult:
        """Uruchamia kompletny potok prognostyczny i zwraca obiekt PipelineResult."""
        self._timings: Dict[str, float] = {}
        self._notes: List[str] = []
        profiler = None
        if bool(getattr(config, "enable_profile", False)):
            import cProfile

            profiler = cProfile.Profile()
            profiler.enable()
        try:
            result = self._run_impl(config, progress_callback, cancel_event)
        finally:
            if profiler is not None:
                profiler.disable()
        if profiler is not None:
            result.profile_df = self._profile_to_df(profiler)
        return result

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

        with self._stage("2. Budżet pamięci RAM (próbkowanie szeregów)"):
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

        report(0.07, "Czyszczenie danych: braki, wartości odstające (progi tylko z historii)...")
        with self._stage("3. Czyszczenie danych"):
            clean_cfg = CleaningConfig(
                outlier_method=str(getattr(config, "outlier_method", "iqr")),
                imputation=str(getattr(config, "imputation_method", "seasonal_ffill")),
                season_steps=max(1, int(round(7 / step_days))),
            )
            bundle.df, cleaning_report = clean_panel(bundle.df, fit_end=test_start, cfg=clean_cfg)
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
        cat_test = self._meta_column(meta_df, "group_primary", n_full)
        store_test = self._meta_column(meta_df, "h_store", n_full)
        preds_for_eval = {n: ev.y_pred for n, ev in evaluations.items()}
        with self._stage("8. Hierarchia / bullwhip / STL"):
            try:
                hierarchy_df = evaluate_hierarchy(
                    y_test, preds_for_eval, ts_test, categories=cat_test, stores=store_test
                )
            except Exception as exc:  # raport pomocniczy nie może zatrzymać potoku
                self.logger.warning("Ewaluacja hierarchiczna pominięta: %s", exc)
                hierarchy_df = None
            lead_steps = max(1, int(round(float(getattr(config, "lead_time_days", 7)) / step_days)))
            try:
                bullwhip = bullwhip_analysis(
                    ts_test, sid_test, y_test, preds_for_eval, lead_time_steps=lead_steps
                )
            except Exception as exc:
                self.logger.warning("Analiza bullwhip pominięta: %s", exc)
                bullwhip = {}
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
        bench_t = amdahl_lpt_results.get("empirical_times_sec") or []
        bench_p = amdahl_lpt_results.get("worker_counts") or []
        feasibility: Dict[str, Any] = {
            "tmax_sec": tmax,
            "elapsed_sec": total_elapsed,
            "feasible": (None if not tmax else bool(total_elapsed <= float(tmax))),
            "model_train_times_sec": {n: ev.train_time_sec for n, ev in evaluations.items()},
            "min_p_meeting_tmax_benchmark": (
                next((p for p, t in zip(bench_p, bench_t) if t <= float(tmax)), None) if tmax else None
            ),
        }
        if tmax and not feasibility["feasible"]:
            notes.append(
                f"Przekroczono T_max: czas potoku {total_elapsed:.1f} s > {float(tmax):.1f} s "
                "(zmniejsz liczbę prób Optuna, liczbę szeregów lub włącz więcej wątków)."
            )

        memory_report = {
            "ram_limit_gb": ram_limit,
            "peak_rss_gb": monitor.peak_gb,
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
            f"Zakończono obliczenia w {total_elapsed:.2f} s. Lider (wg walidacji): {best_model_name}.",
        )

        stage_timings = dict(self._timings)
        stage_timings["Razem"] = total_elapsed
        return self._build_pipeline_result(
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

    # ------------------------------------------------------------------
    # POMOCNICZE: PODZIAŁ, BUDŻET RAM, MODELE REFERENCYJNE
    # ------------------------------------------------------------------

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
        Gdy szacowane zapotrzebowanie na RAM (macierz cech + kopie robocze) przekracza ~60%
        limitu M_max, liczba szeregów jest redukowana (losowanie warstwowane po kategorii).
        """
        df = bundle.df
        ram_limit = float(getattr(config, "ram_limit_gb", 4.0))
        n_rows = int(len(df))
        n_series = int(df["series_id"].nunique())
        n_exog = sum(c in df.columns for c in ("promo_flag", "price", "is_open", "holiday", "snap_flag", "school_holiday", "dcoilwtico"))
        n_feat = 45 + 3 * n_exog
        est_gb = n_rows * (n_feat * 12 + 64) / (1024**3)
        data_summary["estimated_ram_gb"] = est_gb
        budget = 0.6 * ram_limit
        if est_gb <= budget or n_series <= 12:
            return
        keep_frac = max(budget / est_gb, 12.0 / n_series)
        rng = np.random.default_rng(int(getattr(config, "random_state", 42)))
        sid = df["series_id"].astype(str)
        uniq = pd.Index(sid.unique())
        if "group_primary" in df.columns:
            cat_of = df.drop_duplicates("series_id").set_index(df.drop_duplicates("series_id")["series_id"].astype(str))["group_primary"].astype(str)
            cat_of = cat_of.reindex(uniq)
            keep = []
            for _, grp in cat_of.groupby(cat_of.values):
                k = max(1, int(round(len(grp) * keep_frac)))
                keep.extend(rng.choice(grp.index.to_numpy(), size=min(k, len(grp)), replace=False))
        else:
            k = max(12, int(round(n_series * keep_frac)))
            keep = list(rng.choice(uniq.to_numpy(), size=min(k, n_series), replace=False))
        keep_set = set(map(str, keep))
        bundle.df = df.loc[sid.isin(keep_set).to_numpy()].reset_index(drop=True)
        if hasattr(bundle.df["series_id"], "cat"):
            bundle.df["series_id"] = bundle.df["series_id"].cat.remove_unused_categories()
        gc.collect()
        data_summary["n_rows"] = int(len(bundle.df))
        data_summary["n_series"] = len(keep_set)
        self._notes.append(
            f"Limit RAM {ram_limit:.1f} GB: oszacowano {est_gb:.1f} GB — ograniczono liczbę szeregów "
            f"z {n_series} do {len(keep_set)} (losowanie warstwowane po kategorii)."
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
                elif group_col.lower() == "store_nbr" and "family" in df.columns:
                    df["series_id"] = df[group_col].astype(str) + "_" + df["family"].astype(str)
                elif group_col.lower() == "store_nbr" and "item_nbr" in df.columns:
                    df["series_id"] = df[group_col].astype(str) + "_" + df["item_nbr"].astype(str)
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
    ) -> Optional[ModelEvaluation]:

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

        best_params: Dict[str, Any] = {}
        if fixed_params:
            best_params = {k: v for k, v in dict(fixed_params).items() if not str(k).startswith("_")}
        elif HAS_OPTUNA and n_trials > 0 and len(X_train_core) >= 15:
            folds = []
            for tr, va in splitter.split(ts_train_core):
                tr, va = subsample_rows(tr, cap, rng), subsample_rows(va, cap, rng)
                if len(tr) >= 10 and len(va) >= 1:
                    folds.append((tr, va))
            sampler = optuna.samplers.TPESampler(seed=random_state)
            study = optuna.create_study(direction="minimize", sampler=sampler)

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
                    scores.append(wape(y_train_core[va_idx], predict(est, X_train_core.iloc[va_idx])))
                return float(np.mean(scores)) if scores else float("inf")

            if folds:
                study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
                best_params = dict(study.best_params)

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


    def _run_diebold_mariano_comparisons(
        self,
        evaluations: Dict[str, ModelEvaluation],
        champion_name: str,
        test_timestamps: np.ndarray,
        horizon: int,
    ) -> List[Dict[str, Any]]:
        """
        Porównuje lidera (wybranego na walidacji) ze wszystkimi rywalami na nietkniętym
        zbiorze testowym, agregując różnice strat po unikalnych dniach testowych
        i stosując rzeczywisty horyzont `h = horizon`.
        """
        results: List[Dict[str, Any]] = []
        champ = evaluations[champion_name]
        dates_ser = pd.Series(pd.to_datetime(test_timestamps))

        for rival_name, rival in evaluations.items():
            if rival_name == champion_name:
                continue

            e1 = np.asarray(champ.y_true, dtype=float) - np.asarray(champ.y_pred, dtype=float)
            e2 = np.asarray(rival.y_true, dtype=float) - np.asarray(rival.y_pred, dtype=float)

            # Agregacja przekrojowa po dacie -> jednowymiarowy szereg czasowy różnic strat d_t
            df_loss = pd.DataFrame(
                {
                    "date": dates_ser,
                    "d_se": (e1**2) - (e2**2),
                    "d_ae": np.abs(e1) - np.abs(e2),
                }
            )
            daily_loss = df_loss.groupby("date", sort=True).mean()

            dm_se = self._diebold_mariano_from_loss_diff(
                d=daily_loss["d_se"].to_numpy(dtype=float),
                h=horizon,
            )
            dm_ae = self._diebold_mariano_from_loss_diff(
                d=daily_loss["d_ae"].to_numpy(dtype=float),
                h=horizon,
            )
            results.append(
                {
                    "model_1": champion_name,
                    "model_2": rival_name,
                    "dm_stat_se": dm_se["dm_stat"],
                    "p_value_se": dm_se["p_value"],
                    "significant_5pct_se": dm_se["p_value"] < 0.05,
                    "dm_stat_ae": dm_ae["dm_stat"],
                    "p_value_ae": dm_ae["p_value"],
                    "significant_5pct_ae": dm_ae["p_value"] < 0.05,
                    "interpretation": dm_se["interpretation"],
                }
            )
        return results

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
                "interpretation": "Brak istotnej różnicy (zerowa wariancja długookresowa).",
            }

        dm_raw = d_mean / math.sqrt(long_run_var / n)
        h_eff = max(1, min(h, n - 1))
        hln_factor = math.sqrt(
            max(1e-9, (n + 1.0 - 2.0 * h_eff + (h_eff * (h_eff - 1.0)) / n) / n)
        )
        dm_stat = float(dm_raw * hln_factor)
        p_value = float(2.0 * stats.t.sf(abs(dm_stat), df=n - 1))

        if p_value < 0.05:
            winner = "Model 1" if dm_stat < 0 else "Model 2"
            interp = f"Istotna statystycznie przewaga: {winner} (p={p_value:.4f} < 0.05)"
        else:
            interp = f"Brak istotnej różnicy na poziomie α=0.05 (p={p_value:.4f})"

        return {
            "dm_stat": dm_stat,
            "p_value": p_value,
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

        base_rmse = target_eval.metrics["RMSE"]
        base_mae = target_eval.metrics["MAE"]
        estimator = target_eval.fitted_estimator

        if len(X_train) > max_rows:
            idx = subsample_rows(np.arange(len(X_train)), max_rows, np.random.default_rng(random_state))
            X_train, y_train = X_train.iloc[idx], y_train[idx]
            est_ref = clone(estimator)
            est_ref.fit(X_train, y_train)
            p_ref = np.asarray(est_ref.predict(X_test), dtype=float)
            if np.min(y_train) >= 0:
                p_ref = np.maximum(0.0, p_ref)
            base_rmse = float(np.sqrt(mean_squared_error(y_test, p_ref)))
            base_mae = float(mean_absolute_error(y_test, p_ref))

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
    ) -> Dict[str, Any]:
        t_seq_overhead_start = time.perf_counter()

        task_row_cap = 10_000
        tasks_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        def _task(idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            if len(idx) > task_row_cap:
                idx = idx[-task_row_cap:]
            xs = np.nan_to_num(X.iloc[idx].to_numpy(dtype=np.float32), nan=0.0)
            return xs, np.asarray(y[idx], dtype=np.float64)

        if group_values is not None and len(group_values) == len(y):
            codes, uniques = pd.factorize(np.asarray(group_values).astype(str), sort=False)
            counts = np.bincount(codes)
            top = np.argsort(-counts)[:24]
            for c in top:
                if counts[c] >= 8:
                    tasks_map[str(uniques[c])] = _task(np.flatnonzero(codes == c))

        if len(tasks_map) < 2:
            tasks_map = {}
            n_blocks = 6
            block_size = max(10, len(y) // n_blocks)
            for i in range(n_blocks):
                end_i = len(y) - i * max(1, block_size // 3)
                start_i = max(0, end_i - block_size)
                if end_i - start_i >= 8:
                    tasks_map[f"Okno_{i + 1}"] = _task(np.arange(start_i, end_i))

        weighted_list: List[Tuple[str, float]] = [
            (tid, float(len(y_t) * max(1, X_t.shape[1])))
            for tid, (X_t, y_t) in tasks_map.items()
        ]
        weighted_list.sort(key=lambda item: item[1], reverse=True)
        weighted_list = weighted_list[:24]
        seq_prep_time = time.perf_counter() - t_seq_overhead_start

        cpu_count = os.cpu_count() or 1
        worker_counts = [1, 2, 4, 6, 12]

        def execute_worker_queue(task_ids: List[str]) -> float:
            t_local = time.perf_counter()
            for tid in task_ids:
                X_sub, y_sub = tasks_map[tid]
                model = RandomForestRegressor(
                    n_estimators=25,
                    max_depth=6,
                    random_state=42,
                    n_jobs=1,
                )
                model.fit(X_sub, y_sub)
                _ = model.predict(X_sub[-min(5, len(X_sub)) :])
            return time.perf_counter() - t_local

        # Rozgrzewka (eliminuje narzut inicjalizacji przed pomiarem T(1))
        if weighted_list:
            _ = execute_worker_queue([weighted_list[0][0]])

        empirical_times: Dict[int, float] = {}
        lpt_schedules: Dict[int, Dict[str, Any]] = {}

        for p in worker_counts:
            self._check_cancelled(cancel_event)
            schedule_info = self._compute_lpt_schedule(weighted_list, num_workers=p)
            lpt_schedules[p] = schedule_info
            assignments: Dict[int, List[str]] = schedule_info["assignments"]

            t_p_start = time.perf_counter()
            if p == 1:
                execute_worker_queue(assignments[0])
            else:
                with ThreadPoolExecutor(max_workers=p) as executor:
                    futures = [
                        executor.submit(execute_worker_queue, assignments[w_id])
                        for w_id in range(p)
                        if assignments[w_id]
                    ]
                    for fut in as_completed(futures):
                        _ = fut.result()

            empirical_times[p] = seq_prep_time + (time.perf_counter() - t_p_start)

        t1 = empirical_times[1]
        empirical_speedups = [t1 / max(empirical_times[p], 1e-9) for p in worker_counts]
        efficiencies = [s_p / p for s_p, p in zip(empirical_speedups, worker_counts)]

        # Rzetelna estymacja ułamka sekwencyjnego s bez zmyślania stałej 0.25
        s_estimates: List[float] = []
        for p, s_emp in zip(worker_counts, empirical_speedups):
            if p > 1:
                denom = 1.0 - (1.0 / p)
                numer = (1.0 / max(s_emp, 1e-6)) - (1.0 / p)
                s_est = float(np.clip(numer / denom, 0.01, 1.0))
                s_estimates.append(s_est)

        serial_fraction_s = float(np.median(s_estimates)) if s_estimates else 1.0
        amdahl_theoretical = [
            1.0 / (serial_fraction_s + (1.0 - serial_fraction_s) / p) for p in worker_counts
        ]
        max_theoretical_speedup = 1.0 / max(serial_fraction_s, 1e-6)

        return {
            "worker_counts": worker_counts,
            "empirical_times_sec": [empirical_times[p] for p in worker_counts],
            "empirical_speedup": empirical_speedups,
            "amdahl_theoretical_speedup": amdahl_theoretical,
            "parallel_efficiency": efficiencies,
            "serial_fraction_s": serial_fraction_s,
            "parallel_fraction_p": max(0.0, 1.0 - serial_fraction_s),
            "max_theoretical_speedup": max_theoretical_speedup,
            "n_scheduled_tasks": len(weighted_list),
            "cpu_count": cpu_count,
            "oversubscribed_p": [p for p in worker_counts if p > cpu_count],
            "lpt_schedules": lpt_schedules,
        }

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