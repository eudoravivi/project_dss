"""
Eksport wyników potoku do plików CSV (predykcje, metryki, profilowanie czasowe, itd.).
Warstwa wizualna (PNG / raport HTML) znajduje się w `ui/report_export.py`.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .models import PipelineResult


def _write(df: Optional[pd.DataFrame], path: Path, written: List[str]) -> None:
    if df is None or len(df) == 0:
        return
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.6g")
    written.append(str(path))


def export_results_csv(result: PipelineResult, out_dir: Optional[str] = None) -> Dict[str, Any]:
    """Zapisuje komplet wyników do katalogu; zwraca {'dir': ..., 'files': [...]}."""
    base = Path(out_dir) if out_dir else Path.home() / "demand_dss_reports"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = base / f"raport_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    # 1. Metryki modeli
    mm = result.models_metrics or {}
    if mm:
        df = pd.DataFrame(mm).T.reset_index().rename(columns={"index": "model"})
        df["lider"] = df["model"].eq(result.best_model_name)
        _write(df, folder / "metryki_modeli.csv", written)

    # 2. Predykcje na zbiorze testowym (komplet)
    _write(result.predictions_df, folder / "predykcje_test.csv", written)

    # 3. Metryki hierarchiczne
    _write(result.hierarchy_metrics, folder / "metryki_hierarchia.csv", written)

    # 4. Walidacja krzyżowa czasu (foldy)
    _write(result.cv_metrics, folder / "walidacja_krzyzowa_foldy.csv", written)

    # 5. Istotność cech
    if result.feature_importance:
        parts = []
        for model, tab in result.feature_importance.items():
            t = tab.copy()
            t.insert(0, "model", model)
            parts.append(t)
        _write(pd.concat(parts, ignore_index=True), folder / "istotnosc_cech.csv", written)

    # 6. Test Diebolda-Mariano
    if result.dm_test_results:
        _write(pd.DataFrame(result.dm_test_results), folder / "test_diebold_mariano.csv", written)

    # 7. Ablacja
    abl = (result.ablation_results or {}).get("ablation_table")
    if abl:
        t = pd.DataFrame(abl)
        t["removed_features"] = t["removed_features"].apply(lambda v: ";".join(v) if v else "")
        _write(t, folder / "ablacja_cech.csv", written)

    # 8. Profilowanie czasowe: T(p), S(p), E(p)
    am = result.amdahl_lpt_results or {}
    if am.get("worker_counts"):
        _write(
            pd.DataFrame(
                {
                    "p": am["worker_counts"],
                    "T_p_sec": am.get("empirical_times_sec"),
                    "S_p": am.get("empirical_speedup"),
                    "E_p": am.get("parallel_efficiency"),
                    "S_amdahl": am.get("amdahl_theoretical_speedup"),
                }
            ),
            folder / "profilowanie_watki_Tp_Sp_Ep.csv",
            written,
        )
    if result.stage_timings:
        _write(
            pd.DataFrame({"etap": list(result.stage_timings), "czas_s": list(result.stage_timings.values())}),
            folder / "profilowanie_etapy.csv",
            written,
        )
    _write(result.profile_df, folder / "profilowanie_cprofile.csv", written)

    # 9. Czyszczenie danych, bullwhip, wykonalność
    if result.cleaning_report:
        flat = {k: (v if not isinstance(v, dict) else str(v)) for k, v in result.cleaning_report.items()}
        _write(pd.DataFrame([flat]), folder / "czyszczenie_danych.csv", written)
    if result.bullwhip:
        b = pd.DataFrame(result.bullwhip).T.reset_index().rename(columns={"index": "model"})
        _write(b, folder / "bullwhip_zapasy.csv", written)
    if result.feasibility:
        _write(pd.DataFrame([result.feasibility]), folder / "wykonalnosc_T_Tmax.csv", written)

    return {"dir": str(folder), "files": written}
