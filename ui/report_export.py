"""
Eksport raportu wizualnego: wykresy PNG + zbiorczy raport HTML (obok plików CSV z `dss_app.exporting`).
"""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dss_app.exporting import dm_html_sections, export_results_csv
from dss_app.models import PipelineResult
from ui.charts import (
    create_ablation_figure,
    create_dm_figure,
    create_amdahl_figure,
    create_decomposition_figure,
    create_efficiency_figure,
    create_forecast_figure,
    create_importance_figure,
)


def _table(rows: List[List[Any]], header: List[str]) -> str:
    th = "".join(f"<th>{html.escape(str(h))}</th>" for h in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(f'{v:.4g}' if isinstance(v, float) else str(v))}</td>" for v in r) + "</tr>"
        for r in rows
    )
    return f"<table><tr>{th}</tr>{body}</table>"


def export_full_report(result: PipelineResult, out_dir: Optional[str] = None) -> Dict[str, Any]:
    """Zapisuje CSV, wykresy PNG i raport HTML; zwraca {'dir': ..., 'files': [...]}."""
    info = export_results_csv(result, out_dir)
    folder = Path(info["dir"])
    files: List[str] = list(info["files"])

    figures = {
        "prognoza.png": create_forecast_figure(result),
        "istotnosc_cech.png": create_importance_figure(result),
        "dekompozycja_stl.png": create_decomposition_figure(result),
        "test_dm.png": create_dm_figure(result),
        "ablacja.png": create_ablation_figure(result),
        "skalowalnosc_lpt_amdahl.png": create_amdahl_figure(result),
        "skalowalnosc_Tp_Sp_Ep.png": create_efficiency_figure(result),
    }
    for name, fig in figures.items():
        path = folder / name
        fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.15)
        files.append(str(path))

    mm = result.models_metrics or {}
    cols = ["MAE", "RMSE", "MAPE", "WAPE", "Tweedie_dev", "Bias"]
    rows = [[n] + [m.get(c, float("nan")) for c in cols] for n, m in sorted(mm.items(), key=lambda kv: kv[1].get("RMSE", 1e18))]
    parts = [
        f"<h1>Raport prognozy popytu — {html.escape(result.dataset_label)}</h1>",
        f"<p>Wygenerowano: {datetime.now():%Y-%m-%d %H:%M}. Horyzont: {result.effective_horizon} dni. "
        f"Lider (walidacja): <b>{html.escape(result.best_model_name)}</b>. Czas potoku: {result.elapsed_sec:.1f} s.</p>",
        "<h2>Metryki na zbiorze testowym</h2>",
        _table(rows, ["Model"] + cols),
    ]
    parts.append(dm_html_sections(result))
    if result.hierarchy_metrics is not None and len(result.hierarchy_metrics):
        h = result.hierarchy_metrics
        parts += ["<h2>Metryki hierarchiczne</h2>", _table(h.head(60).values.tolist(), list(h.columns))]
    if result.cv_metrics is not None and len(result.cv_metrics):
        c = result.cv_metrics
        parts += ["<h2>Walidacja krzyżowa po czasie (foldy)</h2>", _table(c.values.tolist(), list(c.columns))]
    if result.bullwhip:
        b_rows = [[n, v.get("bullwhip_ratio"), v.get("bullwhip_pct"), v.get("safety_stock_aggregate"), v.get("safety_stock_sku_sum")] for n, v in result.bullwhip.items()]
        parts += ["<h2>Zapasy i efekt byczego bicza</h2>",
                  _table(b_rows, ["Model", "BWE (iloraz)", "β [% war. popytu]", "Zapas bezp. (agreg.)", "Zapas bezp. (suma SKU)"])]
    if result.feasibility:
        f = result.feasibility
        parts.append(f"<h2>Wykonalność T ≤ T_max</h2><p>T_max={f.get('tmax_sec')}, T={f.get('elapsed_sec', 0):.1f} s, "
                     f"spełnione: {f.get('feasible')}</p>")
    if result.notes:
        parts.append("<h2>Uwagi</h2><ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in result.notes) + "</ul>")
    parts.append("<h2>Wykresy</h2>" + "".join(f'<img src="{n}" style="max-width:100%"><br>' for n in figures))

    page = (
        "<!doctype html><html lang='pl'><head><meta charset='utf-8'><title>Raport DSS</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px;max-width:1100px}"
        "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #999;padding:3px 8px;font-size:13px}"
        "th{background:#eee}</style></head><body>" + "".join(parts) + "</body></html>"
    )
    out_html = folder / "raport.html"
    out_html.write_text(page, encoding="utf-8")
    files.append(str(out_html))
    return {"dir": str(folder), "files": files}