"""
Zarządzanie wątkami i zasobami: szeregowanie LPT, pula wątków roboczych z równoważeniem
obciążenia oraz monitor pamięci RAM (pułap M_max).

Moduł jest wykorzystywany zarówno przez rzeczywisty potok (inżynieria cech, modele),
jak i przez benchmark skalowalności (prawo Amdahla).
"""

from __future__ import annotations

import gc
import heapq
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # psutil jest opcjonalny; bez niego monitor RAM działa w trybie „best effort”
    import psutil

    HAS_PSUTIL = True
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore
    HAS_PSUTIL = False


class PipelineCancelledError(RuntimeError):
    """Wyjątek zgłaszany przy bezpiecznym przerwaniu potoku przez użytkownika."""


# ----------------------------------------------------------------------
# SZEREGOWANIE LPT (Longest Processing Time first)
# ----------------------------------------------------------------------


def compute_lpt_schedule(
    task_weights: Sequence[Tuple[str, float]], num_workers: int
) -> Dict[str, Any]:
    """Algorytm zachłanny LPT: zadania malejąco wg wagi, każde do najmniej obciążonego wątku."""
    num_workers = max(1, int(num_workers))
    sorted_tasks = sorted(task_weights, key=lambda x: x[1], reverse=True)
    worker_heap: List[Tuple[float, int]] = [(0.0, w_id) for w_id in range(num_workers)]
    heapq.heapify(worker_heap)

    assignments: Dict[int, List[str]] = {w_id: [] for w_id in range(num_workers)}
    worker_loads: Dict[int, float] = {w_id: 0.0 for w_id in range(num_workers)}

    for task_id, weight in sorted_tasks:
        curr_load, w_id = heapq.heappop(worker_heap)
        new_load = curr_load + float(weight)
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


def run_lpt_tasks(
    task_weights: Sequence[Tuple[str, float]],
    worker_fn: Callable[[str], Any],
    n_workers: int,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Wykonuje zadania w puli wątków wg harmonogramu LPT (każdy wątek dostaje własną kolejkę).
    Zwraca (wyniki_po_id_zadania, informacje_o_harmonogramie).
    """
    schedule = compute_lpt_schedule(task_weights, n_workers)
    results: Dict[str, Any] = {}
    lock = threading.Lock()

    def run_queue(task_ids: List[str]) -> float:
        t_local = time.perf_counter()
        for tid in task_ids:
            if cancel_event is not None and cancel_event.is_set():
                raise PipelineCancelledError("Obliczenia przerwane przez użytkownika.")
            res = worker_fn(tid)
            with lock:
                results[tid] = res
        return time.perf_counter() - t_local

    assignments: Dict[int, List[str]] = schedule["assignments"]
    if n_workers <= 1 or len(task_weights) <= 1:
        for w_id in range(max(1, n_workers)):
            run_queue(assignments.get(w_id, []))
        return results, schedule

    with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="dss-lpt") as ex:
        futures = [ex.submit(run_queue, assignments[w]) for w in assignments if assignments[w]]
        for fut in as_completed(futures):
            fut.result()
    return results, schedule


# ----------------------------------------------------------------------
# MONITOR PAMIĘCI RAM (M_max)
# ----------------------------------------------------------------------


class ResourceMonitor:
    """
    Kontrola pułapu pamięci RAM procesu. Gdy `psutil` jest niedostępny,
    monitor loguje ostrzeżenie i działa w trybie informacyjnym (bez przerywania obliczeń).
    """

    def __init__(self, ram_limit_gb: float, logger: Optional[logging.Logger] = None) -> None:
        self.ram_limit_gb = float(ram_limit_gb)
        self.logger = logger or logging.getLogger(__name__)
        self.peak_gb = 0.0
        self._proc = psutil.Process(os.getpid()) if HAS_PSUTIL else None
        self.snapshots: Dict[str, float] = {}

    def rss_gb(self, include_children: bool = True) -> float:
        """RSS procesu głównego wraz (domyślnie) ze wszystkimi procesami potomnymi (np. pula SARIMAX)."""
        if self._proc is None:
            return 0.0
        try:
            total = int(self._proc.memory_info().rss)
            if include_children:
                for ch in self._proc.children(recursive=True):
                    try:
                        total += int(ch.memory_info().rss)
                    except Exception:  # proces potomny mógł się zakończyć
                        continue
            return float(total) / (1024**3)
        except Exception:  # pragma: no cover
            return 0.0

    def sample_peak(self, interval_sec: float = 0.05) -> "PeakSampler":
        """Kontekst próbkujący RSS (proces główny + potomne) w tle i zapamiętujący szczyt."""
        return PeakSampler(self, interval_sec)

    def available_gb(self) -> float:
        if not HAS_PSUTIL:
            return float("inf")
        return float(psutil.virtual_memory().available) / (1024**3)

    def snapshot(self, label: str) -> float:
        rss = self.rss_gb()
        self.peak_gb = max(self.peak_gb, rss)
        self.snapshots[label] = rss
        return rss

    def headroom_gb(self) -> float:
        return self.ram_limit_gb - self.rss_gb()

    def over_limit(self) -> bool:
        return HAS_PSUTIL and self.rss_gb() > self.ram_limit_gb

    def enforce(self, label: str) -> None:
        """Próbuje zwolnić pamięć (GC); przy dalszym przekroczeniu pułapu zgłasza MemoryError."""
        rss = self.snapshot(label)
        if not HAS_PSUTIL or rss <= self.ram_limit_gb:
            return
        gc.collect()
        rss = self.snapshot(label + "_po_gc")
        if rss > self.ram_limit_gb * 1.15:
            raise MemoryError(
                f"Przekroczono limit pamięci RAM ({rss:.2f} GB > {self.ram_limit_gb:.2f} GB) "
                f"na etapie: {label}. Zmniejsz liczbę szeregów lub zwiększ limit RAM."
            )
        self.logger.warning(
            "Zużycie RAM %.2f GB przekracza limit %.2f GB (etap: %s).", rss, self.ram_limit_gb, label
        )


class PeakSampler:
    """Wątek próbkujący sumaryczne RSS (proces główny + potomne); wynik: `peak_gb` po wyjściu z kontekstu."""

    def __init__(self, monitor: "ResourceMonitor", interval_sec: float = 0.05) -> None:
        self._mon = monitor
        self._interval = float(interval_sec)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_gb = 0.0

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak_gb = max(self.peak_gb, self._mon.rss_gb(include_children=True))
            self._stop.wait(self._interval)

    def __enter__(self) -> "PeakSampler":
        self.peak_gb = self._mon.rss_gb(include_children=True)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.peak_gb = max(self.peak_gb, self._mon.rss_gb(include_children=True))
        self._mon.peak_gb = max(self._mon.peak_gb, self.peak_gb)


def plan_worker_count(
    requested: int, bytes_per_worker: float, ram_limit_gb: float, current_rss_gb: float = 0.0
) -> int:
    """Ogranicza liczbę wątków tak, aby suma buforów roboczych mieściła się w pułapie RAM."""
    budget = max(0.1, ram_limit_gb - current_rss_gb) * (1024**3) * 0.6
    by_memory = int(max(1, budget // max(bytes_per_worker, 1.0)))
    return max(1, min(int(requested), by_memory))