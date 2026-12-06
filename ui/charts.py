"""
Warstwa wizualizacji (Charts Factory) w pakiecie `ui`.

Czyste fabryki obiektów `matplotlib.figure.Figure` bez globalnego stanu `pyplot`,
utrzymane w czystej, publikacyjnej stylistyce na białym tle z wyrazistym
rozróżnieniem charakteru linii dla poszczególnych modeli prognostycznych.

Wykresy linii i słupków rysowane są przez Seaborn (`sns.lineplot`, `sns.barplot`) na osiach
Matplotlib; stylizacja osi (ramka, siatka, kolory) pozostaje w `_style_axis`, a elementy
bez odpowiednika w Seaborn (linie pionowe/poziome, adnotacje) używają API Matplotlib.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
import textwrap

from dss_app.models import PipelineResult

# Publikacyjna paleta kolorów na białe tło (zgodna z wykresem wzorcowym)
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
    (("naive", "naiwna"), {"color": "#8C8C8C", "linestyle": ":", "linewidth": 1.6, "alpha": 0.95}),
    (("średnia krocząca", "moving", "ma7"), {"color": "#8C564B", "linestyle": "--", "linewidth": 1.6, "alpha": 0.92}),
    (("wygładzanie", "(ses)"), {"color": "#F28E2B", "linestyle": "-.", "linewidth": 1.7, "alpha": 0.92}),
    (("croston",), {"color": "#D62728", "linestyle": (0, (5, 2)), "linewidth": 1.65, "alpha": 0.90}),
    (("sarimax", "arima"), {"color": "#17BECF", "linestyle": (0, (7, 2, 1, 2)), "linewidth": 1.75, "alpha": 0.92}),
    (("random forest", "rf"), {"color": "#4DAF4A", "linestyle": "-.", "linewidth": 1.75, "alpha": 0.92}),
    (("lightgbm", "lgbm"), {"color": "#7B4F9D", "linestyle": "-", "linewidth": 1.95, "alpha": 0.95}),
    (("xgboost", "xgb"), {"color": "#4E79A7", "linestyle": "-", "linewidth": 1.85, "alpha": 0.95}),
]

RIVAL_STYLES: List[Dict[str, Any]] = [
    {"color": "#4E79A7", "linestyle": "-", "linewidth": 1.85, "alpha": 0.95},
    {"color": "#4DAF4A", "linestyle": "-.", "linewidth": 1.75, "alpha": 0.92},
    {"color": "#7B4F9D", "linestyle": ":", "linewidth": 1.95, "alpha": 0.95},
    {"color": "#F28E2B", "linestyle": "--", "linewidth": 1.75, "alpha": 0.92},
    {"color": "#D62728", "linestyle": "--", "linewidth": 1.65, "alpha": 0.90},
]


def _pl(value: float, digits: int = 2) -> str:
    """Liczba z przecinkiem dziesiętnym (polska typografia)."""
    return f"{value:.{digits}f}".replace(".", ",")


def _unit_for_dataset(result: Any) -> str:
    """Jednostka sprzedaży zależna od zbioru: Rossmann raportuje obrót w euro, pozostałe sztuki."""
    label = str(getattr(result, "dataset_label", "") or "").lower()
    return "EUR" if "rossmann" in label else "szt."


def _scale_for(values: Any) -> tuple[float, str]:
    """Dobiera mnożnik osi (1, tys., mln) na podstawie największej wartości bezwzględnej."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak >= 1e6:
        return 1e6, "mln "
    if peak >= 1e4:
        return 1e3, "tys. "
    return 1.0, ""


def _apply_value_axis(ax: Axes, divisor: float, axis: str = "y") -> None:
    """Formatuje tyknięcia osi wartości: spacja jako separator tysięcy, przecinek dziesiętny."""

    def _fmt(v: float, _pos: int) -> str:
        x = v / divisor
        if abs(x - round(x)) < 1e-9 or abs(x) >= 100:
            txt = f"{x:,.0f}"
        else:
            txt = f"{x:,.1f}"
        return txt.replace(",", "\u00a0").replace(".", ",") if "." in txt else txt.replace(",", "\u00a0")

    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(FuncFormatter(_fmt))


def _new_figure(figsize: tuple[float, float]) -> Figure:
    """Figura na białym tle z układem constrained (marginesy, brak ucięć i nakładania opisów)."""
    fig = Figure(figsize=figsize, dpi=100, facecolor=WHITE_THEME["fig_bg"], layout="constrained")
    fig.get_layout_engine().set(w_pad=0.14, h_pad=0.14, wspace=0.06, hspace=0.06)
    return fig


def _legend_below(fig: Figure, ax: Axes, ncol: int = 4) -> None:
    """Legenda pod wykresem (poza polem rysowania), więc nie zasłania danych."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    old = ax.get_legend()
    if old is not None:
        old.remove()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=min(ncol, len(labels)),
        frameon=False,
        fontsize=8.5,
    )


def _wrap(text: str, width: int = 26) -> str:
    return "\n".join(textwrap.wrap(str(text), width=width)) or str(text)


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
        locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
        formatter = mdates.DateFormatter("%Y-%m-%d")
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
        ax.tick_params(axis="x", labelrotation=30)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        return True
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    return False


# ------------------------------------------------------------------
# 1. WYKRES PROGNOZY POPYTU Z PORÓWNANIEM MODELI (BIAŁE TŁO)
# ------------------------------------------------------------------


def create_forecast_figure(
    result: PipelineResult,
    history_window: int = 75,
    show_rival_models: bool = True,
    dark_mode: bool = False,
    selected_series: Optional[str] = None,
    figsize: tuple[float, float] = (9.5, 4.6),
    title_override: Optional[str] = None,
) -> Figure:
    """Tworzy wykres porównania rzeczywistej sprzedaży z prognozami modeli na białym tle."""
    pal = WHITE_THEME

    fig = _new_figure(figsize)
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

    # Opcjonalne filtrowanie do wybranego panelu/SKU, jeśli dostępne są identyfikatory szeregów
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

    # Agregacja dzienna przy danych panelowych (1 punkt na dzień dla przejrzystości linii)
    is_aggregated = len(pd.unique(ts_test)) < len(ts_test)
    if is_aggregated:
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

    # Gdy wyświetlamy porównanie modeli na oknie testowym, zachowujemy pełną czytelność osi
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

    # 1. Rzeczywista sprzedaż (Actual) — czarna pogrubiona linia ciągła z punktami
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

    single = bool(selected_series) and selected_series != "Wszystkie panele (suma dzienna)"
    n_series = int((getattr(result, "data_summary", {}) or {}).get("n_series", 0) or 0)
    unit = _unit_for_dataset(result)
    all_vals = [np.asarray(y_test, dtype=float), np.asarray(y_pred, dtype=float)]
    all_vals += [np.asarray(v, dtype=float) for v in models_predictions.values()]
    divisor, prefix = _scale_for(np.concatenate([v for v in all_vals if v.size])) if any(v.size for v in all_vals) else (1.0, "")
    _apply_value_axis(ax, divisor, "y")

    if single:
        title_text = f"Sprzedaż dzienna i prognozy modeli, szereg {selected_series}"
        y_label = f"Sprzedaż dzienna, {prefix}{unit}"
    elif is_aggregated and n_series > 0:
        title_text = f"Sprzedaż dzienna i prognozy modeli, suma dla {n_series} szeregów"
        y_label = f"Sprzedaż dzienna łącznie, {prefix}{unit}"
    elif is_aggregated:
        title_text = "Sprzedaż dzienna i prognozy modeli, suma po szeregach"
        y_label = f"Sprzedaż dzienna łącznie, {prefix}{unit}"
    else:
        title_text = "Sprzedaż dzienna i prognozy modeli"
        y_label = f"Sprzedaż dzienna, {prefix}{unit}"

    ax.set_title(title_override or title_text, fontsize=11.5, fontweight="bold", loc="center", pad=8)
    ax.set_ylabel(y_label, fontsize=10)
    ax.set_xlabel("Data", fontsize=10)
    _legend_below(fig, ax, ncol=4)

    return fig


TOTAL_LABEL = "Wszystkie panele (suma dzienna)"
HIER_METHODS = ("Bottom-up (suma)", "OLS", "WLS struktura", "WLS wariancja")


def hierarchy_choices(result: PipelineResult) -> List[str]:
    """Pozycje listy wyboru: suma, sklepy, kategorie, produkty (suma po sklepach), szeregi produkt x sklep."""
    nodes = getattr(result, "hierarchy_nodes", None)
    out = [TOTAL_LABEL]
    if nodes:
        names, levels = nodes["names"], nodes["levels"]
        out += [f"Sklep: {n.split(':', 1)[1]}" for n, lv in zip(names, levels) if lv == "sklep"]
        out += [f"Kategoria: {n.split(':', 1)[1]}" for n, lv in zip(names, levels) if lv == "kategoria"]
        if nodes.get("product"):
            out += [f"Produkt (suma po sklepach): {n}" for n in nodes["product"]["names"][:300]]
    return out


def create_hierarchy_figure(
    result: PipelineResult, choice: str, method: str, dark_mode: bool = False
) -> Optional[Figure]:
    """
    Wykres wybranego węzła hierarchii dla okna testowego: rzeczywista sprzedaż i prognozy wszystkich modeli
    według wybranej metody (bottom-up albo uzgadnianie OLS / WLS). Zwraca None, gdy węzeł jest poza danymi
    hierarchii (wtedy wywołujący używa zwykłego wykresu).
    """
    import copy

    nodes = getattr(result, "hierarchy_nodes", None)
    if not nodes:
        return None
    key = {"Bottom-up (suma)": "bottom-up"}.get(method, method)
    names, levels = list(nodes["names"]), np.asarray(nodes["levels"])
    note = ""
    if choice == TOTAL_LABEL:
        j = names.index("SUMA")
        truth, fc = nodes["truth"][:, j], {m: v[key][:, j] for m, v in nodes["forecasts"].items()}
        label = "suma wszystkich szeregów"
    elif choice.startswith("Sklep: ") or choice.startswith("Kategoria: "):
        j = names.index(("sklep:" if choice.startswith("Sklep") else "kategoria:") + choice.split(": ", 1)[1])
        truth, fc = nodes["truth"][:, j], {m: v[key][:, j] for m, v in nodes["forecasts"].items()}
        label = choice
    elif choice.startswith("Produkt (suma po sklepach): ") and nodes.get("product"):
        pn = nodes["product"]
        j = pn["names"].index(choice.split(": ", 1)[1])
        truth, fc = pn["truth"][:, j], {m: v[:, j] for m, v in pn["forecasts"].items()}
        label = choice
        if key != "bottom-up":
            note = " [poziom spoza hierarchii uzgadnianej: bottom-up]"
    elif choice in names:
        j = names.index(choice)
        truth, fc = nodes["truth"][:, j], {m: v[key][:, j] for m, v in nodes["forecasts"].items()}
        label = f"szereg {choice}"
    else:
        return None

    res2 = copy.copy(result)
    res2.test_timestamps = np.asarray(nodes["dates"])
    res2.y_test = np.asarray(truth, dtype=float)
    best = getattr(result, "best_model_name", None)
    res2.models_predictions = {m: np.asarray(v, dtype=float) for m, v in fc.items()}
    res2.y_pred = np.asarray(fc.get(best, next(iter(fc.values()))), dtype=float)
    res2.test_series_ids = None
    res2.train_timestamps, res2.y_train = np.array([]), np.array([])
    method_txt = "bottom-up (proste sumowanie)" if key == "bottom-up" else f"uzgadnianie {method}"
    title = f"Sprzedaż dzienna i prognozy modeli, {label}; {method_txt}{note}"
    return create_forecast_figure(res2, dark_mode=dark_mode, selected_series=None, title_override=title)


# ------------------------------------------------------------------
# 2. WYKRES PRAWA AMDAHLA + BALANSOWANIA OBCIĄŻEŃ LPT (BIAŁE TŁO)
# ------------------------------------------------------------------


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

    fig = _new_figure(figsize)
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
        label="Przyspieszenie idealne",
    )
    sns.lineplot(
        x=p_dense,
        y=amdahl_dense,
        ax=ax_left,
        color=pal["orange"],
        linestyle="--",
        linewidth=2.0,
        label="Prawo Amdahla",
    )
    sns.lineplot(
        x=worker_counts,
        y=emp_speedup,
        ax=ax_left,
        color=pal["blue"],
        marker="o",
        markersize=5.5,
        linewidth=2.2,
        label="Pomiar empiryczny",
    )

    if max_speedup <= max(worker_counts) * 1.5:
        ax_left.axhline(
            y=max_speedup,
            color=pal["red"],
            linestyle="-.",
            linewidth=1.2,
            label=f"Granica teoretyczna {_pl(max_speedup)}",
        )

    for p_val, s_val in zip(worker_counts, emp_speedup):
        ax_left.annotate(
            _pl(s_val),
            xy=(p_val, s_val),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=pal["fg"],
        )

    ax_left.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_left.set_title("Skalowalność", fontsize=10.5, fontweight="bold")
    ax_left.set_xlabel("Liczba wątków", fontsize=9)
    ax_left.set_ylabel("Przyspieszenie", fontsize=9)
    ax_left.margins(x=0.06, y=0.12)
    ax_left.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", labelcolor="#000000", fontsize=8)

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
            label=f"Średnie obciążenie {_pl(mean_rel, 1)}%",
        )
        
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

        ax_right.set_title(f"Obciążenie wątków, {max_p} wątków", fontsize=10.5, fontweight="bold")
        ax_right.set_ylabel("Obciążenie względne, %", fontsize=9)
        ax_right.set_xlabel("Numer wątku", fontsize=9)
        ax_right.set_ylim(0, 135)
        ax_right.legend(loc="upper center", ncol=1, frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", labelcolor="#000000", fontsize=8)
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

    return fig


# ------------------------------------------------------------------
# 3. WYKRES ANALIZY ABLACJI GRUP CECH (BIAŁE TŁO)
# ------------------------------------------------------------------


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
    labels = [_wrap(_clean_model_label(str(r["group"])), 24) for r in rows_plot]
    deltas_pct = [float(r.get("delta_rmse_pct", 0.0)) for r in rows_plot]
    deltas_abs = [float(r.get("delta_rmse", 0.0)) for r in rows_plot]

    colors = [
        pal["red"] if d > 0.05 else (pal["green"] if d < -0.05 else "#94A3B8")
        for d in deltas_pct
    ]

    fig = _new_figure(figsize)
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
            f"{sign}{_pl(d_pct, 1)}%",
            va="center",
            ha=ha,
            fontsize=8.5,
            color=pal["fg"],
            fontweight="bold",
        )

    ax.tick_params(axis="y", labelsize=9.2, colors=pal["fg"])
    _apply_value_axis(ax, 1.0, "x")
    ax.set_xlabel("Zmiana RMSE po usunięciu grupy cech, %", fontsize=9.5)
    ax.set_title(
        f"Analiza ablacji grup cech, RMSE odniesienia {_pl(baseline_rmse, 3)}",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )

    reported = ablation_data.get("reported_test_rmse")
    if reported:
        fig.text(
            0.01, -0.02,
            f"Odniesienie = refit pełnego zestawu cech tą samą procedurą co warianty; RMSE w rankingu testowym: {_pl(float(reported), 3)}.",
            fontsize=7.5, color="#475569", ha="left", va="top",
        )
    return fig


# ------------------------------------------------------------------
# 4. WYKRES ZASTĘPCZY (STAN POCZĄTKOWY / BRAK DANYCH)
# ------------------------------------------------------------------


def create_empty_figure(
    message: str = "Uruchom potok obliczeniowy, aby wygenerować wizualizację.",
    dark_mode: bool = False,
    figsize: tuple[float, float] = (9.5, 4.3),
) -> Figure:
    """Zwraca estetyczną pustą figurę na białym tle dla stanu początkowego kart."""
    pal = WHITE_THEME
    fig = _new_figure(figsize)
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
    return fig

# ----------------------------------------------------------------------
# ROZSZERZENIA: ISTOTNOŚĆ CECH, DEKOMPOZYCJA STL, EFEKTYWNOŚĆ RÓWNOLEGŁA
# ----------------------------------------------------------------------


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
    fig = _new_figure(figsize)
    ax = fig.add_subplot(111)
    _style_axis(ax, pal)
    sns.barplot(
        x=tab["importance_pct"].to_numpy(dtype=float),
        y=[_wrap(_clean_model_label(f), 30) for f in tab["feature"].astype(str).to_numpy()],
        orient="h",
        color=pal["blue"],
        edgecolor="#000000",
        linewidth=0.5,
        ax=ax,
    )
    _apply_value_axis(ax, 1.0, "x")
    ax.set_xlabel("Udział w sumie istotności, %", fontsize=9.5)
    ax.set_title(f"Istotność cech, model {_clean_model_label(model_name)}", fontsize=11, fontweight="bold", color=pal["fg"], pad=8)
    ax.tick_params(axis="y", labelsize=8)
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
    fig = _new_figure(figsize)
    unit = _unit_for_dataset(result)
    n_series = int((getattr(result, "data_summary", {}) or {}).get("n_series", 0) or 0)
    obs_div, obs_prefix = _scale_for(dec["observed"])
    panels = [
        ("Obserwacje", dec["observed"], pal["actual"], f"{obs_prefix}{unit}"),
        ("Trend", dec["trend"], pal["blue"], f"{obs_prefix}{unit}"),
        ("Sezonowość", dec["seasonal"], pal["green"], f"{obs_prefix}{unit}"),
        ("Reszta", dec["resid"], pal["red"], f"{obs_prefix}{unit}"),
    ]
    axes = fig.subplots(4, 1, sharex=True)
    for i, (ax, (title, vals, color, unit_txt)) in enumerate(zip(axes, panels), start=1):
        _style_axis(ax, pal)
        sns.lineplot(x=dates, y=np.asarray(vals, dtype=float), ax=ax, color=color, linewidth=1.2)
        div_i, prefix_i = _scale_for(vals)
        _apply_value_axis(ax, div_i, "y")
        ax.set_xlabel("")
        ax.set_ylabel(f"{title}\n{prefix_i}{unit}", fontsize=8)
        ax.tick_params(labelsize=8)
    axes[-1].set_xlabel("Data", fontsize=9)
    base = "Dekompozycja STL sprzedaży dziennej łącznie"
    if n_series > 0:
        base += f" dla {n_series} szeregów"
    fig.suptitle(
        f"{base}\nsiła trendu {_pl(dec['trend_strength'])}, siła sezonowości {_pl(dec['seasonal_strength'])}",
        fontsize=10,
        fontweight="bold",
        color=pal["fg"],
    )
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

    fig = _new_figure(figsize)
    a1, a2, a3 = fig.subplots(1, 3)
    for ax in (a1, a2, a3):
        _style_axis(ax, pal)
        ax.set_xlabel("Liczba wątków", fontsize=8.5)
        ax.set_xticks(p)
        ax.tick_params(labelsize=8)
    sns.lineplot(x=p, y=t, ax=a1, marker="o", color=pal["blue"])
    a1.set_title("Czas wykonania, s", fontsize=9.5, fontweight="bold")
    sns.lineplot(x=p, y=s_emp, ax=a2, marker="o", color=pal["blue"], label="Pomiar")
    sns.lineplot(x=p, y=s_th, ax=a2, linestyle="--", color=pal["red"], label="Prawo Amdahla")
    sns.lineplot(x=p, y=p, ax=a2, linestyle=":", color="#888888", label="Idealne")
    a2.legend(fontsize=7.5, loc="upper left", frameon=True, edgecolor="#CCCCCC")
    a2.set_title("Przyspieszenie", fontsize=9.5, fontweight="bold")
    a2.set_ylabel("")
    sns.barplot(x=[str(x) for x in p], y=e, ax=a3, color=pal["green"], edgecolor="#000000", linewidth=0.5)
    a3.set_xticks(range(len(p)))
    a3.set_xticklabels([str(x) for x in p])
    a3.set_ylabel("")
    a3.axhline(1.0, color="#888888", linestyle=":")
    a3.set_title("Efektywność", fontsize=9.5, fontweight="bold")
    a1.set_ylabel("")
    over = am.get("oversubscribed_p") or []
    if over:
        fig.supxlabel(
            f"Liczba wątków {', '.join(str(x) for x in over)} przekracza liczbę rdzeni {am.get('cpu_count')}, procesor jest przeciążony",
            fontsize=8,
        )
    return fig


def create_dm_figure(result: PipelineResult, dark_mode: bool = False) -> Figure:
    """
    Wykres testów istotności: każdy model ML vs każda metoda klasyczna (kroczące okna testowe).

    Lewy panel: różnica WAPE [p.p.] (ujemna = ML lepszy) z 95% przedziałem bootstrapu klastrowego.
    Prawy panel: -log10 jednostronnej wartości p testu DM (SE, H1: ML ma mniejszą stratę) po korekcie
    Holma; linia przerywana = próg alfa. Każdy model ML ma własny kolor (jak na wykresie prognoz),
    a każda metoda klasyczna własny kolor tła i etykiety grupy.
    """
    roll = getattr(result, "rolling_results", None) or {}
    rows = [r for r in (roll.get("tests", []) or []) if r.get("family") == "ML vs klasyczny"]
    rolling = bool(rows)
    if not rows:
        why = roll.get("reason") or "wymaga co najmniej jednego modelu ML i jednej metody klasycznej"
        return create_empty_figure(f"Test DM wymaga kroczących okien testowych: {why}.", dark_mode, figsize=(9.5, 4.3))
    pal = WHITE_THEME
    classical = list(dict.fromkeys(r["model_2"] for r in rows))
    ml_models = list(dict.fromkeys(r["model_1"] for r in rows))
    alpha = 0.05  # zgodne z ForecastingPipelineService.ALPHA_TESTS
    n_ml = len(ml_models)
    bar_h = 0.8 / max(1, n_ml)
    fig = _new_figure((11.0, max(4.6, 1.15 * len(classical) + 1.8)))
    ax1, ax2 = fig.subplots(1, 2, sharey=True)
    ytick, ylab, ycol = [], [], []
    p_floor = 1e-4
    for gi, cm in enumerate(classical):
        c_col = _get_model_style(cm, gi)["color"]
        base = gi
        for ax in (ax1, ax2):
            ax.axhspan(base - 0.45, base + 0.45, color=c_col, alpha=0.10, lw=0, zorder=0)
        ytick.append(base)
        ylab.append(_clean_model_label(cm))
        ycol.append(c_col)
        for mi, mm in enumerate(ml_models):
            r = next((x for x in rows if x["model_1"] == mm and x["model_2"] == cm), None)
            if r is None:
                continue
            y = base - 0.4 + bar_h * (mi + 0.5)
            m_col = _get_model_style(mm, mi)["color"]
            d = r["wape_diff_pp"] if rolling else r["dm_stat_se"]
            ax1.barh(y, d, height=bar_h * 0.85, color=m_col, alpha=0.92, zorder=3,
                     label=_clean_model_label(mm) if gi == 0 else None)
            if rolling:
                lo, hi = r["wape_diff_ci_low"], r["wape_diff_ci_high"]
                ax1.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="none", ecolor="#222222", elinewidth=1.0,
                             capsize=2.5, zorder=4)
            p_h = float(r.get("p_one_se_holm", 1.0))
            val = -np.log10(max(p_h, p_floor))
            ax2.barh(y, val, height=bar_h * 0.85, color=m_col, alpha=0.92, zorder=3)
            sig = "✓" if p_h < alpha else "—"
            ax2.text(val + 0.06, y, f"{sig} " + (f"p={_pl(p_h, 4)}" if p_h >= p_floor else "p<0,0001"),
                     va="center", ha="left", fontsize=7.5, color="#222222", zorder=5)
    for ax in (ax1, ax2):
        _style_axis(ax, pal)
        ax.set_ylim(len(classical) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
    ax1.axvline(0, color="#222222", lw=1.0, zorder=2)
    ax1.set_xlabel("Δ WAPE [p.p.]; ujemna = ML lepszy (95% CI)" if rolling else "Statystyka DM (SE); ujemna = ML lepszy")
    ax1.set_yticks(ytick)
    ax1.set_yticklabels(ylab, fontsize=9.5, fontweight="bold")
    for tl, col in zip(ax1.get_yticklabels(), ycol):
        tl.set_color(col)
    ax2.axvline(-np.log10(alpha), color="#D62728", ls="--", lw=1.2, zorder=2,
                label=f"próg α = {_pl(alpha, 2)}")
    ax2.set_xlabel("−log10(p), DM jednostronny (SE), Holm")
    xmax = max(ax2.get_xlim()[1], -np.log10(p_floor) + 1.6)
    ax2.set_xlim(0, xmax)
    ax1.set_title("Wielkość przewagi ML (WAPE)" if rolling else "Statystyka DM", fontsize=10.5, fontweight="bold")
    ax2.set_title("Istotność przewagi ML: test DM (H1: ML lepszy)", fontsize=10.5, fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="outside lower center", ncol=len(l1) + len(l2), frameon=False, fontsize=8.5)
    fig.suptitle("Przewaga każdego modelu ML nad każdą metodą klasyczną (" + ("kroczące okna" if rolling else "pojedyncze okno testowe, niska moc") + ", korekta Holma)",
                 fontsize=11.5, fontweight="bold")
    return fig