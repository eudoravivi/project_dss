"""
Kontrakty danych (DTO) potoku predykcyjnego: konfiguracja wejściowa i wynik końcowy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

ROLE_LABELS_PL: Dict[str, str] = {
    "m5_sales": "M5 Sprzedaż",
    "m5_calendar": "M5 Kalendarz",
    "m5_prices": "M5 Ceny",
    "rossmann_sales": "Rossmann Sprzedaż",
    "rossmann_store": "Rossmann Sklepy",
    "favorita_sales": "Favorita Sprzedaż",
    "favorita_stores": "Favorita Sklepy",
    "favorita_items": "Favorita Produkty",
    "favorita_holidays": "Favorita Święta",
    "favorita_oil": "Favorita Ropa (Makro)",
    "custom_sales": "Dane sprzedaży",
    "custom_lookup": "Tabela pomocnicza",
    "unknown": "Nieznany CSV",
}

DATASET_OPTIONS: List[str] = [
    "Walmart M5 (26,8 mln)",
    "Rossmann Store Sales",
    "Corporación Favorita",
    "Własny zbiór CSV (1 lub wiele plików)",
]

FIXED_HORIZON_DAYS: int = 28  # stały horyzont predykcji wg założeń projektu (4 tygodnie)

# Tryb "local": każdy zbiór (M5, Rossmann, Favorita) ograniczony do 1115 szeregów (całe historie),
# losowanie warstwowane z ustalonym ziarnem. Tryb pełny (domyślny): cały zbiór, bez losowania.
LOCAL_SERIES_COUNT: int = 1115
LOCAL_SEED: int = 17


@dataclass
class PipelineConfig:
    """Parametry uruchomienia potoku predykcyjnego przekazane z interfejsu."""

    csv_paths: List[str]
    dataset_label: str = "custom_csv"
    selected_threads: int = 4
    ram_limit_gb: float = 4.0
    local_mode: bool = False  # True: po LOCAL_SERIES_COUNT szeregów na zbiór (ziarno LOCAL_SEED); False: cały zbiór
    max_series: int = 0  # tylko przy local_mode=False: 0 = cały zbiór; >0 = dokładnie tyle szeregów (testy)
    sampling_seed: int = LOCAL_SEED  # ziarno losowania próby warstwowej (tryb local)
    n_trials: int = 15
    use_ablation: bool = True

    # Mapowanie kolumn
    date_column: Optional[str] = None
    target_column: Optional[str] = None
    group_column: Optional[str] = None

    # Szereg czasowy i ewaluacja
    forecast_horizon: int = FIXED_HORIZON_DAYS
    seasonal_period: int = 7
    test_ratio: float = 0.20  # używane tylko, gdy historia jest zbyt krótka na okno testowe = horyzont
    cv_splits: int = 5  # stała liczba foldów walidacji krzyżowej po czasie
    lead_time_days: int = 7

    # Modele
    enabled_models: List[str] = field(
        default_factory=lambda: ["naive", "ma7", "ses", "croston", "sarimax", "rf", "xgboost", "lightgbm"]
    )

    # Czyszczenie danych
    outlier_method: str = "iqr"  # none | iqr | zscore
    imputation_method: str = "seasonal_ffill"  # seasonal_ffill | ffill | zero (przyczynowe)

    # Zasoby i wydajność
    tmax_sec: Optional[float] = None  # T_max z problemu decyzyjnego (None = brak limitu)
    sarimax_fit_window: int = 0  # 0 = cała historia; N>0 = ostatnie N obserwacji (szybciej, mniej dokładnie)
    tuning_max_rows: int = 200_000  # limit wierszy treningowych w pojedynczej próbie Optuna
    random_state: int = 42
    scalability_series: int = 24  # liczba szeregów w benchmarku SARIMAX (>= 2*p_max=24, by uniknąć limitu ziarnistości)
    scalability_repeats: int = 2  # powtórzenia pomiaru T(p) w benchmarku skalowalności (raportowane minimum)
    rolling_windows: int = 10  # K okien po h dni: 10 x 28 = 280 dni; liczba okien zmniejszana automatycznie przy krótkiej historii

    # Cykl życia modeli
    retrain: bool = False  # True = ponowne trenowanie z zapisanymi hiperparametrami (bez Optuna)
    save_models: bool = True
    model_store_dir: Optional[str] = None


def effective_max_series(config: "PipelineConfig") -> int:
    """Liczba szeregów przekazywana do loadera: 1115 w trybie local, 0 (= cały zbiór) w trybie pełnym."""
    if bool(getattr(config, "local_mode", False)):
        return LOCAL_SERIES_COUNT
    return int(getattr(config, "max_series", 0) or 0)


def effective_sampling_seed(config: "PipelineConfig") -> int:
    """Ziarno losowania szeregów: zawsze LOCAL_SEED w trybie local, inaczej sampling_seed."""
    if bool(getattr(config, "local_mode", False)):
        return LOCAL_SEED
    return int(getattr(config, "sampling_seed", LOCAL_SEED))


@dataclass
class PreparedMLData:
    """Pośredni pakiet danych po etapie I/O, inżynierii cech i modeli statystycznych."""

    source_title: str
    demand_type: str
    horizon: int
    present_cols: Set[str]
    out_forecast: pd.DataFrame
    bench_df: pd.DataFrame
    train_df: pd.DataFrame
    feature_cols: List[str]
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    preds: Dict[str, np.ndarray]
    closed_mask: Optional[np.ndarray]
    n_jobs: int
    n_rows: int
    n_features: int
    n_files: int
    mean_croston_alpha: Optional[float]


@dataclass
class PipelineResult:
    """Kompletny wynik potoku predykcyjnego gotowy do wyrenderowania w GUI i eksportu."""

    config: Any = None
    dataset_label: str = ""
    best_model_name: str = ""
    best_model: str = ""
    best_metrics: Dict[str, float] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    models_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    models_predictions: Dict[str, np.ndarray] = field(default_factory=dict)
    models_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    train_timestamps: Optional[np.ndarray] = None
    y_train: Optional[np.ndarray] = None
    test_timestamps: Optional[np.ndarray] = None
    y_test: Optional[np.ndarray] = None
    y_pred: Optional[np.ndarray] = None
    lower_ci: Optional[np.ndarray] = None
    upper_ci: Optional[np.ndarray] = None
    test_series_ids: Optional[np.ndarray] = None
    test_categories: Optional[np.ndarray] = None
    test_stores: Optional[np.ndarray] = None
    train_series_ids: Optional[np.ndarray] = None

    intermittency_stats: Dict[str, Any] = field(default_factory=dict)
    dm_test_results: List[Dict[str, Any]] = field(default_factory=list)
    dm_results: List[Dict[str, Any]] = field(default_factory=list)
    ablation_results: Dict[str, Any] = field(default_factory=dict)
    amdahl_lpt_results: Dict[str, Any] = field(default_factory=dict)
    data_summary: Dict[str, Any] = field(default_factory=dict)
    feature_names: List[str] = field(default_factory=list)
    elapsed_sec: float = 0.0
    execution_time_sec: float = 0.0

    # Rozszerzenia zgodne z wymaganiami pracy
    feature_importance: Dict[str, pd.DataFrame] = field(default_factory=dict)
    cv_metrics: Optional[pd.DataFrame] = None
    hierarchy_metrics: Optional[pd.DataFrame] = None
    reconciliation_metrics: Optional[pd.DataFrame] = None
    hierarchy_nodes: Optional[Dict[str, Any]] = None
    cleaning_report: Dict[str, Any] = field(default_factory=dict)
    decomposition: Optional[Dict[str, Any]] = None
    bullwhip: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    stage_timings: Dict[str, float] = field(default_factory=dict)
    feasibility: Dict[str, Any] = field(default_factory=dict)
    memory_report: Dict[str, Any] = field(default_factory=dict)
    predictions_df: Optional[pd.DataFrame] = None
    model_store_path: Optional[str] = None
    retrained: bool = False
    effective_horizon: int = FIXED_HORIZON_DAYS
    notes: List[str] = field(default_factory=list)