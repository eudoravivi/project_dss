from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from dss_app.models import PipelineResult

WHITE_THEME: Dict[str, str] = {
    "fig_bg": "#FFFFFF",
    "ax_bg": "#FFFFFF",
    "fg": "#000000",
    "muted": "#333333",
    "border": "#000000",
    "spine": "#000000",
    "grid": "#CCCCCC",
    "actual": "#000000",
    "blue": "#4E79A7",
    "orange": "#F28E2B",
    "green": "#4DAF4A",
    "purple": "#7B4F9D",
    "red": "#D62728",
}

# Charakter linii i kolory przypisane do konkretnych rodzin modeli
MODEL_LINE_SPECS: List[tuple[tuple[str, ...], Dict[str, Any]]] = [
    (
        ("croston", "naive", "naiwna"),
        {"color": "#D62728", "linestyle": "--", "linewidth": 1.65, "alpha": 0.90},
    ),
    (
        ("sarimax", "arima", "moving", "średnia", "wygładzanie", "ses"),
        {"color": "#F28E2B", "linestyle": "--", "linewidth": 1.75, "alpha": 0.92},
    ),
    (
        ("random forest", "rf"),
        {"color": "#4DAF4A", "linestyle": "-.", "linewidth": 1.75, "alpha": 0.92},
    ),
    (
        ("lightgbm", "lgbm"),
        {"color": "#7B4F9D", "linestyle": ":", "linewidth": 1.95, "alpha": 0.95},
    ),
    (
        ("xgboost", "xgb"),
        {"color": "#4E79A7", "linestyle": "-", "linewidth": 1.85, "alpha": 0.95},
    ),
]

RIVAL_STYLES: List[Dict[str, Any]] = [
    {"color": "#4E79A7", "linestyle": "-", "linewidth": 1.85, "alpha": 0.95},
    {"color": "#4DAF4A", "linestyle": "-.", "linewidth": 1.75, "alpha": 0.92},
    {"color": "#7B4F9D", "linestyle": ":", "linewidth": 1.95, "alpha": 0.95},
    {"color": "#F28E2B", "linestyle": "--", "linewidth": 1.75, "alpha": 0.92},
    {"color": "#D62728", "linestyle": "--", "linewidth": 1.65, "alpha": 0.90},
]


def _clean_model_label(model_name: str) -> str:
    """Usuwa dopiski w nawiasach z nazw modeli (np. '(Optuna)', '(SBA)', '(Lider)')."""
    cleaned = re.sub(r"\s*\([^)]*\)", "", str(model_name)).strip()
    return cleaned if cleaned else str(model_name)


def _get_model_style(model_name: str, fallback_idx: int) -> Dict[str, Any]:
    """Dopasowuje kolor i krój linii (ciągła, przerywana, kropkowana, kreska-kropka) do modelu."""
    name_low = model_name.lower()
    for keywords, style in MODEL_LINE_SPECS:
        if any(kw in name_low for kw in keywords):
            return dict(style)
    return dict(RIVAL_STYLES[fallback_idx % len(RIVAL_STYLES)])


def _style_axis(ax: Axes, palette: Dict[str, str] | None = None) -> None:
    """Spójna stylizacja osi, przerywanej siatki i pełnej ramki wykresu na białym tle."""
    pal = WHITE_THEME
    ax.set_facecolor(pal["ax_bg"])
    ax.tick_params(colors=pal["fg"], labelsize=9)
    ax.xaxis.label.set_color(pal["fg"])
    ax.yaxis.label.set_color(pal["fg"])
    ax.title.set_color(pal["fg"])
    ax.grid(True, linestyle="--", linewidth=0.65, alpha=0.65, color=pal["grid"])
    ax.set_axisbelow(True)

    for spine_name in ("top", "right", "bottom", "left"):
        ax.spines[spine_name].set_visible(True)
        ax.spines[spine_name].set_color(pal["spine"])
        ax.spines[spine_name].set_linewidth(0.85)


def _format_time_axis(ax: Axes, x_values: np.ndarray) -> bool:
    """Konfiguruje oś X jako oś dat YYYY-MM-DD z czytelnym pochyleniem etykiet."""
    if len(x_values) == 0:
        return False
    if np.issubdtype(x_values.dtype, np.datetime64) or isinstance(
        x_values[0], (pd.Timestamp, np.datetime64)
    ):
        locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
        formatter = mdates.DateFormatter("%Y-%m-%d")
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
        ax.tick_params(axis="x", labelrotation=42)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        return True
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    return False




def create_forecast_figure(
    result: PipelineResult,
    history_window: int = 75,
    show_rival_models: bool = True,
    dark_mode: bool = False,
    selected_series: Optional[str] = None,
    figsize: tuple[float, float] = (9.5, 4.6),
) -> Figure:
    pal = WHITE_THEME

    fig = Figure(figsize=figsize, dpi=100, facecolor=pal["fig_bg"])
    ax = fig.add_subplot(111)
    _style_axis(ax, pal)

    ts_train = np.asarray(getattr(result, "train_timestamps", []))
    y_train = np.asarray(getattr(result, "y_train", []), dtype=float)
    ts_test = np.asarray(getattr(result, "test_timestamps", []))
    y_test = np.asarray(getattr(result, "y_test", []), dtype=float)
    y_pred = np.asarray(getattr(result, "y_pred", []), dtype=float)

    best_name = str(getattr(result, "best_model_name", "Model Lider"))
    models_predictions: Dict[str, np.ndarray] = getattr(result, "models_predictions", {}) or {}

    if len(ts_test) == 0 or len(y_pred) == 0:
        return create_empty_figure("Brak danych prognostycznych do wyświetlenia.", dark_mode=False)

    test_sids = getattr(result, "test_series_ids", None)
    if (
        selected_series
        and selected_series != "Wszystkie panele (suma dzienna)"
        and test_sids is not None
        and len(test_sids) == len(ts_test)
    ):
        s_mask = np.asarray([str(s) == str(selected_series) for s in test_sids], dtype=bool)
        if np.any(s_mask):
            ts_test = ts_test[s_mask]
            y_test = y_test[s_mask] if len(y_test) == len(s_mask) else y_test
            y_pred = y_pred[s_mask]
            models_predictions = {
                k: np.asarray(v, dtype=float)[s_mask]
                for k, v in models_predictions.items()
                if len(v) == len(s_mask)
            }

    if len(pd.unique(ts_test)) < len(ts_test):
        df_agg = pd.DataFrame({"ts": ts_test, "y_pred": y_pred})
        if len(y_test) == len(ts_test):
            df_agg["y_test"] = y_test
        valid_rivals: List[str] = []
        for m_name, m_pred in models_predictions.items():
            if len(m_pred) == len(ts_test):
                col_key = f"__m__{m_name}"
                df_agg[col_key] = np.asarray(m_pred, dtype=float)
                valid_rivals.append(m_name)

        grouped = df_agg.groupby("ts", as_index=False).sum().sort_values("ts")
        ts_test = grouped["ts"].to_numpy()
        y_pred = grouped["y_pred"].to_numpy(dtype=float)
        if "y_test" in grouped.columns:
            y_test = grouped["y_test"].to_numpy(dtype=float)
        models_predictions = {
            m_name: grouped[f"__m__{m_name}"].to_numpy(dtype=float)
            for m_name in valid_rivals
        }

    show_history = history_window > 0 and len(y_train) > 0 and not show_rival_models
    if show_history:
        if len(pd.unique(ts_train)) < len(ts_train):
            tr_df = (
                pd.DataFrame({"ts": ts_train, "y": y_train})
                .groupby("ts", as_index=False)
                .sum()
                .sort_values("ts")
            )
            ts_train = tr_df["ts"].to_numpy()
            y_train = tr_df["y"].to_numpy(dtype=float)
        ts_train_plot = ts_train[-history_window:] if len(y_train) > history_window else ts_train
        y_train_plot = y_train[-history_window:] if len(y_train) > history_window else y_train
        all_ts = np.concatenate([ts_train_plot, ts_test])
    else:
        ts_train_plot = np.array([])
        y_train_plot = np.array([], dtype=float)
        all_ts = ts_test

    _format_time_axis(ax, all_ts)

    if len(y_train_plot) > 0:
        sns.lineplot(
            x=ts_train_plot,
            y=y_train_plot,
            ax=ax,
            color="#666666",
            linewidth=1.3,
            alpha=0.85,
            label="Historia",
            zorder=2,
        )
        ax.axvline(
            x=ts_test[0],
            color="#000000",
            linestyle=":",
            linewidth=1.1,
            label="Start prognozy",
            zorder=2,
        )

    # 1. Rzeczywista sprzedaż
    if len(y_test) == len(ts_test):
        sns.lineplot(
            x=ts_test,
            y=y_test,
            ax=ax,
            color=pal["actual"],
            linestyle="-",
            linewidth=2.3,
            marker="o",
            markersize=3.8,
            label="Rzeczywista sprzedaż",
            zorder=10,
        )

    # 2. Prognozy wszystkich modeli (czyste nazwy bez dopisków w nawiasach)
    if show_rival_models and models_predictions:
        ordered_items: List[tuple[str, np.ndarray]] = []
        priority_order = ("croston", "sarimax", "random forest", "lightgbm", "xgboost")
        used_names: set[str] = set()
        for kw in priority_order:
            for m_name, m_pred in models_predictions.items():
                if m_name not in used_names and kw in m_name.lower() and len(m_pred) == len(ts_test):
                    ordered_items.append((m_name, m_pred))
                    used_names.add(m_name)
        for m_name, m_pred in models_predictions.items():
            if m_name not in used_names and len(m_pred) == len(ts_test):
                ordered_items.append((m_name, m_pred))
                used_names.add(m_name)

        for idx, (model_name, model_pred) in enumerate(ordered_items):
            style = _get_model_style(model_name, idx)
            is_leader = model_name == best_name
            sns.lineplot(
                x=ts_test,
                y=model_pred,
                ax=ax,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"] + (0.25 if is_leader else 0.0),
                alpha=style["alpha"],
                label=_clean_model_label(model_name),
                zorder=8 if is_leader else (4 + idx),
            )
    else:
        leader_style = _get_model_style(best_name, 0)
        sns.lineplot(
            x=ts_test,
            y=y_pred,
            ax=ax,
            color=leader_style["color"],
            linestyle=leader_style["linestyle"],
            linewidth=2.1,
            label=_clean_model_label(best_name),
            zorder=8,
        )

    title_text = "Porównanie rzeczywistej sprzedaży z prognozami modeli"
    if selected_series and selected_series != "Wszystkie panele (suma dzienna)":
        title_text = f"{title_text} — {selected_series}"

    ax.set_title(
        title_text,
        fontsize=11.5,
        fontweight="bold",
        loc="center",
        pad=10,
    )
    ax.set_ylabel("Sprzedaż [szt.]", fontsize=10)
    ax.set_xlabel(f"Data (horyzont testowy {len(ts_test)} dni)", fontsize=10)
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        labelcolor="#000000",
        fontsize=8.3,
        ncol=1,
    )

    fig.tight_layout()
    return fig


def create_amdahl_figure(
    result: PipelineResult,
    dark_mode: bool = False,
    figsize: tuple[float, float] = (9.5, 4.4),
) -> Figure:
    """Tworzy dwupanelowy wykres skalowalności Amdahla oraz balansowania wątków LPT na białym tle."""
    pal = WHITE_THEME
    amdahl_data: Dict[str, Any] = getattr(result, "amdahl_lpt_results", {}) or {}

    worker_counts: List[int] = list(amdahl_data.get("worker_counts", []))
    emp_speedup: List[float] = list(amdahl_data.get("empirical_speedup", []))
    serial_s: float = float(amdahl_data.get("serial_fraction_s", 0.25))
    max_speedup: float = float(amdahl_data.get("max_theoretical_speedup", 1.0 / max(serial_s, 1e-6)))
    lpt_schedules: Dict[int, Dict[str, Any]] = amdahl_data.get("lpt_schedules", {}) or {}

    if not worker_counts or not emp_speedup:
        return create_empty_figure("Brak wyników benchmarku LPT / prawa Amdahla.", dark_mode=False)

    fig = Figure(figsize=figsize, dpi=100, facecolor=pal["fig_bg"])
    ax_left = fig.add_subplot(121)
    ax_right = fig.add_subplot(122)
    _style_axis(ax_left, pal)
    _style_axis(ax_right, pal)

    p_dense = np.linspace(1.0, max(worker_counts), 100)
    amdahl_dense = 1.0 / (serial_s + (1.0 - serial_s) / p_dense)

    sns.lineplot(
        x=p_dense,
        y=p_dense,
        ax=ax_left,
        color=pal["purple"],
        linestyle=":",
        linewidth=1.4,
        label="Przyspieszenie idealne (S = P)",
    )
    sns.lineplot(
        x=p_dense,
        y=amdahl_dense,
        ax=ax_left,
        color=pal["orange"],
        linestyle="--",
        linewidth=2.0,
        label=f"Prawo Amdahla (s = {serial_s:.2f})",
    )
    sns.lineplot(
        x=worker_counts,
        y=emp_speedup,
        ax=ax_left,
        color=pal["blue"],
        marker="o",
        markersize=5.5,
        linewidth=2.2,
        label="Pomiar empiryczny (LPT)",
    )

    if max_speedup <= max(worker_counts) * 1.5:
        ax_left.axhline(
            y=max_speedup,
            color=pal["red"],
            linestyle="-.",
            linewidth=1.2,
            label=f"Limit S_max = {max_speedup:.2f}x",
        )

    for p_val, s_val in zip(worker_counts, emp_speedup):
        ax_left.annotate(
            f"{s_val:.2f}x",
            xy=(p_val, s_val),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=pal["fg"],
        )

    ax_left.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_left.set_title("Skalowalność wg prawa Amdahla", fontsize=10.5, fontweight="bold", loc="left")
    ax_left.set_xlabel("Liczba wątków roboczych (P)", fontsize=9)
    ax_left.set_ylabel("Przyspieszenie S(P) = T(1) / T(P)", fontsize=9)
    ax_left.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CCCCCC",
        labelcolor="#000000",
        fontsize=8,
    )

    max_p = max(lpt_schedules.keys()) if lpt_schedules else max(worker_counts)
    sched = lpt_schedules.get(max_p, {})
    worker_loads: Dict[int, float] = sched.get("worker_loads", {})

    if worker_loads:
        w_ids = sorted(worker_loads.keys())
        loads = np.asarray([worker_loads[w] for w in w_ids], dtype=float)
        makespan = float(np.max(loads)) if np.max(loads) > 0 else 1.0
        rel_loads = (loads / makespan) * 100.0
        mean_rel = float(np.mean(rel_loads))
        imbalance = float(sched.get("imbalance_ratio", 1.0))

        labels = [str(w + 1) for w in w_ids]
        sns.barplot(
            x=labels,
            y=rel_loads,
            ax=ax_right,
            color=pal["green"],
            edgecolor="#000000",
            linewidth=0.8,
            width=0.55,
            alpha=0.9,
        )
        bars = list(ax_right.patches)
        ax_right.axhline(
            y=mean_rel,
            color=pal["orange"],
            linestyle="--",
            linewidth=1.4,
            label=f"Średnie obciążenie ({mean_rel:.1f}%)",
        )
        ax_right.set_ylim(0, 118)

        for bar, val in zip(bars, rel_loads):
            ax_right.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 2.5,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=pal["fg"],
            )

        ax_right.set_title(
            f"Harmonogram LPT (P={max_p}, nierównowaga={imbalance:.2f})",
            fontsize=10.5,
            fontweight="bold",
            loc="left",
        )
        ax_right.set_ylabel("Względne obciążenie [% C_max]", fontsize=9)
        ax_right.set_xlabel("Wątek", fontsize=9)
        ax_right.legend(
            loc="lower right",
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#CCCCCC",
            labelcolor="#000000",
            fontsize=8,
        )
    else:
        ax_right.text(
            0.5,
            0.5,
            "Brak szczegółów przydziału LPT",
            ha="center",
            va="center",
            color=pal["muted"],
            transform=ax_right.transAxes,
        )

    fig.tight_layout()
    return fig

def create_ablation_figure(
    result: PipelineResult,
    dark_mode: bool = False,
    figsize: tuple[float, float] = (9.5, 4.3),
) -> Figure:
    """Tworzy poziomy wykres słupkowy wpływu usunięcia grup cech na błąd RMSE na białym tle."""
    pal = WHITE_THEME
    ablation_data: Dict[str, Any] = getattr(result, "ablation_results", {}) or {}
    table: List[Dict[str, Any]] = list(ablation_data.get("ablation_table", []))
    baseline_rmse: float = float(ablation_data.get("baseline_rmse", 0.0))

    rows = [r for r in table if r.get("removed_features")]
    if not rows:
        return create_empty_figure(
            "Brak wystarczającej liczby grup cech do przeprowadzenia ablacji.",
            dark_mode=False,
        )

    rows_plot = list(rows)  # Seaborn rysuje pierwszą kategorię na górze
    labels = [str(r["group"]) for r in rows_plot]
    deltas_pct = [float(r.get("delta_rmse_pct", 0.0)) for r in rows_plot]
    deltas_abs = [float(r.get("delta_rmse", 0.0)) for r in rows_plot]

    colors = [
        pal["red"] if d > 0.05 else (pal["green"] if d < -0.05 else "#94A3B8")
        for d in deltas_pct
    ]

    fig = Figure(figsize=figsize, dpi=100, facecolor=pal["fig_bg"])
    ax = fig.add_subplot(111)
    _style_axis(ax, pal)

    sns.barplot(
        x=deltas_pct,
        y=labels,
        hue=labels,
        palette=dict(zip(labels, colors)),
        orient="h",
        legend=False,
        ax=ax,
        edgecolor="#000000",
        linewidth=0.75,
        width=0.58,
        alpha=0.92,
    )
    bars = list(ax.patches)
    ax.axvline(x=0.0, color="#000000", linewidth=1.1)

    max_abs_pct = max(abs(v) for v in deltas_pct) if deltas_pct else 1.0
    pad_x = max(1.5, max_abs_pct * 0.25)
    min_x = min(0.0, min(deltas_pct)) - pad_x
    max_x = max(0.0, max(deltas_pct)) + pad_x * 1.45
    ax.set_xlim(min_x, max_x)

    for bar, d_pct, d_abs in zip(bars, deltas_pct, deltas_abs):
        sign = "+" if d_pct >= 0 else ""
        offset = max_abs_pct * 0.03 if d_pct >= 0 else -max_abs_pct * 0.03
        ha = "left" if d_pct >= 0 else "right"
        ax.text(
            d_pct + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{sign}{d_pct:.1f}% ({sign}{d_abs:.2f})",
            va="center",
            ha=ha,
            fontsize=8.5,
            color=pal["fg"],
            fontweight="bold",
        )

    ax.tick_params(axis="y", labelsize=9.2, colors=pal["fg"])
    ax.set_xlabel("Zmiana błędu RMSE po usunięciu grupy cech [%]  (wzrost = cechy kluczowe)", fontsize=9)
    ax.set_title(
        f"Analiza ablacji grup cech  |  Bazowe RMSE (pełny model): {baseline_rmse:.3f}",
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=10,
    )

    fig.tight_layout()
    return fig


def create_empty_figure(
    message: str = "Uruchom potok obliczeniowy, aby wygenerować wizualizację.",
    dark_mode: bool = False,
    figsize: tuple[float, float] = (9.5, 4.3),
) -> Figure:
    """Zwraca estetyczną pustą figurę na białym tle dla stanu początkowego kart."""
    pal = WHITE_THEME
    fig = Figure(figsize=figsize, dpi=100, facecolor=pal["fig_bg"])
    ax = fig.add_subplot(111)
    ax.set_facecolor(pal["ax_bg"])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#000000")
        spine.set_linestyle("--")
        spine.set_linewidth(0.8)

    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        fontsize=10.5,
        color="#333333",
        transform=ax.transAxes,
    )
    fig.tight_layout()
    return fig


def create_importance_figure(
    result: PipelineResult,
    model_name: Optional[str] = None,
    top_n: int = 15,
    dark_mode: bool = False,
    figsize: tuple[float, float] = (9.5, 4.6),
) -> Figure:
    """Poziomy wykres słupkowy istotności cech wybranego modelu drzewiastego (domyślnie lider ML)."""
    pal = WHITE_THEME
    tables: Dict[str, pd.DataFrame] = getattr(result, "feature_importance", {}) or {}
    if not tables:
        return create_empty_figure("Brak istotności cech (wymaga modelu drzewiastego).", dark_mode=False)

    if model_name is None or model_name not in tables:
        metrics = getattr(result, "models_metrics", {}) or {}
        ranked = sorted(tables, key=lambda m: metrics.get(m, {}).get("Val_RMSE", float("inf")))
        model_name = ranked[0]

    tab = tables[model_name].head(top_n)
    fig = Figure(figsize=figsize, dpi=100, facecolor=pal["fig_bg"])
    ax = fig.add_subplot(111)
    _style_axis(ax, pal)
    sns.barplot(
        x=tab["importance_pct"].to_numpy(dtype=float),
        y=tab["feature"].astype(str).to_numpy(),
        orient="h",
        color=pal["blue"],
        edgecolor="#000000",
        linewidth=0.5,
        ax=ax,
    )
    ax.set_xlabel("Istotność cechy [% sumy]")
    ax.set_title(f"Istotność cech — {model_name}", fontsize=11, color=pal["fg"])
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return fig


def create_decomposition_figure(
    result: PipelineResult,
    dark_mode: bool = False,
    figsize: tuple[float, float] = (9.5, 5.2),
) -> Figure:
    """Dekompozycja STL szeregu zagregowanego (dane treningowe): obserwacje, trend, sezonowość, reszta."""
    pal = WHITE_THEME
    dec = getattr(result, "decomposition", None)
    if not dec:
        return create_empty_figure("Brak dekompozycji STL (zbyt krótka historia lub brak statsmodels).", dark_mode=False)

    dates = pd.to_datetime(dec["dates"])
    fig = Figure(figsize=figsize, dpi=100, facecolor=pal["fig_bg"])
    panels = [
        ("Obserwacje (suma po SKU)", dec["observed"], pal["actual"]),
        ("Trend", dec["trend"], pal["blue"]),
        (f"Sezonowość (okres={dec['period']})", dec["seasonal"], pal["green"]),
        ("Reszta", dec["resid"], pal["red"]),
    ]
    for i, (title, vals, color) in enumerate(panels, start=1):
        ax = fig.add_subplot(4, 1, i)
        _style_axis(ax, pal)
        sns.lineplot(x=dates, y=np.asarray(vals, dtype=float), ax=ax, color=color, linewidth=1.2)
        ax.set_xlabel("Data" if i == 4 else "", fontsize=8)
        ax.set_ylabel(title, fontsize=8)
        ax.tick_params(labelsize=8)
        if i < 4:
            ax.set_xticklabels([])
    fig.suptitle(
        f"STL: siła trendu F_T={dec['trend_strength']:.2f}, siła sezonowości F_S={dec['seasonal_strength']:.2f}",
        fontsize=10,
        color=pal["fg"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def create_efficiency_figure(
    result: PipelineResult,
    dark_mode: bool = False,
    figsize: tuple[float, float] = (9.5, 2.9),
) -> Figure:
    """T(p), S(p) vs Amdahl oraz efektywność E(p) = S(p)/p z benchmarku równoległości."""
    pal = WHITE_THEME
    am: Dict[str, Any] = getattr(result, "amdahl_lpt_results", {}) or {}
    p = list(am.get("worker_counts", []))
    if not p:
        return create_empty_figure("Brak benchmarku T(p)/S(p)/E(p).", dark_mode=False, figsize=figsize)
    t = list(am.get("empirical_times_sec", []))
    s_emp = list(am.get("empirical_speedup", []))
    s_th = list(am.get("amdahl_theoretical_speedup", []))
    e = list(am.get("parallel_efficiency", []))

    fig = Figure(figsize=figsize, dpi=100, facecolor=pal["fig_bg"])
    a1, a2, a3 = fig.add_subplot(131), fig.add_subplot(132), fig.add_subplot(133)
    for ax in (a1, a2, a3):
        _style_axis(ax, pal)
        ax.set_xlabel("liczba wątków p", fontsize=8)
        ax.set_xticks(p)
        ax.tick_params(labelsize=8)
    sns.lineplot(x=p, y=t, ax=a1, marker="o", color=pal["blue"])
    a1.set_title("T(p) [s]", fontsize=9)
    sns.lineplot(x=p, y=s_emp, ax=a2, marker="o", color=pal["blue"], label="S(p) empiryczne")
    sns.lineplot(x=p, y=s_th, ax=a2, linestyle="--", color=pal["red"], label="Amdahl")
    sns.lineplot(x=p, y=p, ax=a2, linestyle=":", color="#888888", label="idealne")
    a2.legend(fontsize=7)
    a2.set_title("S(p) = T(1)/T(p)", fontsize=9)
    sns.barplot(x=[str(x) for x in p], y=e, ax=a3, color=pal["green"], edgecolor="#000000", linewidth=0.5)
    a3.set_xticks(range(len(p)))
    a3.set_xticklabels([str(x) for x in p])
    a3.set_ylabel("")
    a3.axhline(1.0, color="#888888", linestyle=":")
    a3.set_title("E(p) = S(p)/p", fontsize=9)
    over = am.get("oversubscribed_p") or []
    if over:
        fig.text(0.5, 0.01, f"p={over} > liczba rdzeni ({am.get('cpu_count')}): przeciążenie CPU", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig