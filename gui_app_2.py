"""
Punkt wejścia (Entrypoint) aplikacji Demand Forecasting DSS.

Uruchamianie:
    python gui_app_2.py          -> tryb PEŁNY: cały zbiór, bez losowania szeregów
    python gui_app_2.py local    -> tryb LOCAL: po 1115 szeregów na zbiór (M5, Rossmann, Favorita),
                                    losowanie warstwowane, ziarno 20

Konfiguruje zmienne środowiskowe OpenMP / BLAS przed załadowaniem bibliotek
numerycznych (NumPy, SciPy, XGBoost, LightGBM), aby zapobiec konfliktom
środowisk uruchomieniowych i nadsubskrypcji wątków przy szeregowanie LPT.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

# Konfiguracja OpenMP / MKL musi nastąpić PRZED importem numpy / xgboost / lightgbm
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# Zapewnienie obecności katalogu głównego projektu na sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ui.main_window import DemandForecastingDSSApp  # noqa: E402


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Demand Forecasting DSS")
    ap.add_argument(
        "mode",
        nargs="?",
        default="full",
        choices=["local", "full"],
        help="local = 1115 szeregów na zbiór (ziarno 20); brak argumentu / full = cały zbiór bez losowania",
    )
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    configure_logging()
    local_mode = args.mode == "local"
    logging.getLogger(__name__).info(
        "Tryb uruchomienia: %s", "local (1115 szeregów na zbiór, ziarno 20)" if local_mode else "pełny (cały zbiór)"
    )
    app = DemandForecastingDSSApp(dark_mode=True, local_mode=local_mode)
    app.mainloop()


if __name__ == "__main__":
    main()