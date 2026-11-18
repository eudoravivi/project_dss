"""
Walidacja krzyżowa czasu dla danych panelowych.

`PanelTimeSeriesSplit` dzieli zbiór po UNIKALNYCH DATACH (a nie po wierszach, jak
`sklearn.model_selection.TimeSeriesSplit`), dzięki czemu żaden dzień nie jest rozcięty
pomiędzy trening i walidację, a okno walidacyjne ma dokładnie `test_steps` kroków
(domyślnie 28 dni = horyzont prognozy).
"""

from __future__ import annotations

from typing import Iterator, List, Tuple

import numpy as np
import pandas as pd


class PanelTimeSeriesSplit:
    """Rozszerzająca się walidacja czasowa (3–5 foldów) z oknem walidacyjnym o długości horyzontu."""

    def __init__(self, n_splits: int = 5, test_steps: int = 28, min_train_steps: int = 5) -> None:
        self.n_splits = int(np.clip(n_splits, 2, 5))
        self.test_steps = max(1, int(test_steps))
        self.min_train_steps = max(2, int(min_train_steps))

    def split(self, timestamps: np.ndarray) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        ts = pd.to_datetime(np.asarray(timestamps)).to_numpy()
        uniq, inverse = np.unique(ts, return_inverse=True)
        n = len(uniq)

        test_steps = min(self.test_steps, max(1, n // (self.n_splits + 2)))
        folds: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in range(self.n_splits):
            v_end = n - (self.n_splits - 1 - i) * test_steps
            v_start = v_end - test_steps
            if v_start < self.min_train_steps:
                continue
            tr_idx = np.flatnonzero(inverse < v_start)
            va_idx = np.flatnonzero((inverse >= v_start) & (inverse < v_end))
            if len(tr_idx) and len(va_idx):
                folds.append((tr_idx, va_idx))

        if not folds:  # bardzo krótka historia: pojedynczy podział 75/25
            v_start = max(self.min_train_steps, int(n * 0.75))
            tr_idx = np.flatnonzero(inverse < v_start)
            va_idx = np.flatnonzero(inverse >= v_start)
            if len(tr_idx) and len(va_idx):
                folds.append((tr_idx, va_idx))

        for tr, va in folds:
            yield tr, va

    def get_n_splits(self, timestamps: np.ndarray) -> int:
        return sum(1 for _ in self.split(timestamps))


def subsample_rows(idx: np.ndarray, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    """Losowe (deterministyczne) ograniczenie liczby wierszy treningowych z zachowaniem kolejności."""
    if max_rows <= 0 or len(idx) <= max_rows:
        return idx
    chosen = rng.choice(len(idx), size=max_rows, replace=False)
    return idx[np.sort(chosen)]
