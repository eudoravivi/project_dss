"""
Automatyczna aktualizacja modeli (CLI) — do uruchamiania z harmonogramu (cron / Task Scheduler).

    python tools/retrain.py --csv sales.csv calendar.csv sell_prices.csv --label m5 --out raporty/

Wczytuje świeże dane, pomija strojenie Optuna (używa hiperparametrów z ostatniego zapisu),
uczy modele ponownie, zapisuje nową wersję w magazynie modeli i eksportuje wyniki do CSV.
Gdy brak zapisanego modelu, wykonuje pełne strojenie.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dss_app import ForecastingPipelineService, PipelineConfig  # noqa: E402
from dss_app.exporting import export_results_csv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True, help="ścieżki do plików CSV")
    ap.add_argument("--label", default="custom_csv", help="etykieta zbioru (klucz w magazynie modeli)")
    ap.add_argument("--out", default=None, help="katalog na raport CSV")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ram", type=float, default=4.0, help="limit RAM [GB]")
    ap.add_argument("--trials", type=int, default=15, help="próby Optuna (przy pełnym strojeniu)")
    ap.add_argument("--full-tune", action="store_true", help="wymuś pełne strojenie zamiast retreningu")
    ap.add_argument("--local", action="store_true",
                    help="tryb local: 1115 szeregów (ziarno 20); bez tej flagi: cały zbiór")
    ap.add_argument("--store", default=None, help="katalog magazynu modeli (domyślnie ~/.demand_dss/models)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = PipelineConfig(
        csv_paths=args.csv,
        dataset_label=args.label,
        selected_threads=args.threads,
        ram_limit_gb=args.ram,
        n_trials=args.trials,
        retrain=not args.full_tune,
        local_mode=args.local,
        save_models=True,
        model_store_dir=args.store,
    )
    res = ForecastingPipelineService().run(cfg, progress_callback=lambda p, m: print(f"[{p:4.0%}] {m}"))
    info = export_results_csv(res, args.out)
    print(f"Lider: {res.best_model_name} | retrening: {res.retrained} | raport: {info['dir']}")
    for n in res.notes:
        print(" -", n)


if __name__ == "__main__":
    main()