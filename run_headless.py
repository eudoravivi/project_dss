"""
Uruchomienie potoku DSS BEZ okna graficznego (maszyna wirtualna / serwer).

    python run_headless.py local --csv sales_train_evaluation.csv calendar.csv sell_prices.csv --label m5 --out wyniki_m5_local
    python run_headless.py        --csv sales_train_evaluation.csv calendar.csv sell_prices.csv --label m5 --out wyniki_m5_pelny

Tryby:
    local          po 1115 szeregów na zbiór (M5, Rossmann, Favorita), losowanie warstwowane, ziarno 20
    (brak) / full  CAŁY zbiór, bez losowania szeregów

Domyślne parametry zgodne z założeniami pracy: 60 prób Optuna, 10 okien kroczących x 28 dni.
Liczba wątków i limit RAM są domyślnie dobierane do maszyny (wątki = liczba rdzeni fizycznych,
RAM = 90% pamięci); można je nadpisać opcjami --threads i --ram.
"""
from __future__ import annotations

import os

# Musi nastąpić PRZED importem numpy / xgboost / lightgbm (jak w gui_app_2.py)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")  # wykresy do plików, bez okna

import argparse
import logging
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import psutil  # noqa: E402

from dss_app import ForecastingPipelineService, PipelineConfig  # noqa: E402
from dss_app.exporting import export_results_csv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default="full", choices=["local", "full"],
                    help="local = 1115 szeregów na zbiór (ziarno 20); brak / full = cały zbiór")
    ap.add_argument("--csv", nargs="+", required=True, help="ścieżki do plików CSV zbioru")
    ap.add_argument("--label", default="custom_csv", help="etykieta zbioru (m5 / rossmann / favorita)")
    ap.add_argument("--out", required=True, help="katalog na wyniki CSV")
    ap.add_argument("--trials", type=int, default=60, help="próby Optuna (domyślnie 60)")
    ap.add_argument("--threads", type=int, default=0, help="liczba wątków (0 = liczba rdzeni fizycznych)")
    ap.add_argument("--ram", type=float, default=0.0, help="limit RAM [GB] (0 = 90%% pamięci maszyny)")
    ap.add_argument("--windows", type=int, default=10, help="liczba okien kroczących (domyślnie 10)")
    ap.add_argument("--store", default=None, help="katalog magazynu modeli (domyślnie ~/.demand_dss/models)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                        datefmt="%H:%M:%S")
    log = logging.getLogger("run_headless")

    threads = args.threads or (psutil.cpu_count(logical=False) or os.cpu_count() or 4)
    ram_gb = args.ram or round(psutil.virtual_memory().total / 1024**3 * 0.90, 1)
    local_mode = args.mode == "local"

    log.info("Tryb: %s | zbiór: %s | wątki: %d | limit RAM: %.1f GB | próby Optuna: %d | okna: %d",
             "local (1115 szeregów, ziarno 20)" if local_mode else "PEŁNY (cały zbiór)",
             args.label, threads, ram_gb, args.trials, args.windows)

    cfg = PipelineConfig(
        csv_paths=args.csv,
        dataset_label=args.label,
        selected_threads=int(threads),
        ram_limit_gb=float(ram_gb),
        n_trials=int(args.trials),
        rolling_windows=int(args.windows),
        local_mode=local_mode,
        save_models=True,
        model_store_dir=args.store,
    )

    last = {"bucket": -1}

    def progress(p: float, msg: str) -> None:
        bucket = int(p * 100) // 2
        if bucket != last["bucket"]:
            last["bucket"] = bucket
            log.info("[%3d%%] %s", int(p * 100), msg)

    t0 = time.time()
    res = ForecastingPipelineService().run(cfg, progress_callback=progress)
    try:
        from ui.report_export import export_full_report  # CSV + wykresy PNG + raport.html (jak w GUI)

        info = export_full_report(res, args.out)
    except Exception as exc:  # brak matplotlib/seaborn itp. -> zapisz przynajmniej CSV
        log.warning("Raport z wykresami nie powstał (%s); zapisuję same pliki CSV.", exc)
        info = export_results_csv(res, args.out)
    ds = res.data_summary or {}
    log.info("Gotowe w %.1f min | szeregów: %s | wierszy: %s | lider: %s | wyniki: %s",
             (time.time() - t0) / 60.0, ds.get("n_series"), ds.get("n_rows"), res.best_model_name, info.get("dir"))
    for n in res.notes:
        log.info(" - %s", n)


if __name__ == "__main__":
    main()