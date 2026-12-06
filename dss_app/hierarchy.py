from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def _metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "WAPE": np.nan, "Bias": np.nan}
    err = p - y
    denom = float(np.sum(np.abs(y)))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE": float(np.sum(np.abs(err)) / denom * 100.0) if denom > 1e-12 else np.nan,
        "Bias": float(np.mean(err)),
    }


def _aggregate_eval(
    rows: List[Dict], level: str, key: np.ndarray, dates: np.ndarray, y: np.ndarray,
    preds: Dict[str, np.ndarray], max_groups: int = 25,
) -> None:
    frame = pd.DataFrame({"g": key, "d": dates, "y": y})
    for m, p in preds.items():
        frame[m] = p
    agg = frame.groupby(["g", "d"], observed=True).sum(numeric_only=True).reset_index()
    volume = agg.groupby("g", observed=True)["y"].sum().sort_values(ascending=False)
    for g in list(volume.index[:max_groups]):
        sub = agg[agg["g"] == g]
        for m in preds:
            rows.append(
                {"level": level, "group": str(g), "model": m, "n": int(len(sub)),
                 **_metrics(sub["y"].to_numpy(), sub[m].to_numpy())}
            )


def evaluate_hierarchy(
    y_true: np.ndarray,
    preds: Dict[str, np.ndarray],
    dates: np.ndarray,
    categories: Optional[np.ndarray] = None,
    stores: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Zwraca tabelę (level, group, model, n, MAE, RMSE, WAPE, Bias)."""
    rows: List[Dict] = []
    y_true = np.asarray(y_true, dtype=float)
    dates = pd.to_datetime(dates).to_numpy()

    # 1) Poziom jednostkowy (wszystkie szeregi)
    for m, p in preds.items():
        rows.append(
            {"level": "Jednostkowy (SKU)", "group": "wszystkie", "model": m,
             "n": int(len(y_true)), **_metrics(y_true, p)}
        )

    # 2) Rozbicie ex-post na kategorie (prognozy jednostkowe, metryki w obrębie kategorii)
    if categories is not None and len(categories) == len(y_true):
        cats = np.asarray(categories).astype(str)
        for c in np.unique(cats):
            sel = cats == c
            for m, p in preds.items():
                rows.append(
                    {"level": "Kategoria (ex-post)", "group": str(c), "model": m,
                     "n": int(sel.sum()), **_metrics(y_true[sel], np.asarray(p)[sel])}
                )
        _aggregate_eval(rows, "Agregacja bottom-up: kategoria", cats, dates, y_true, preds)

    # 3) Agregacja bottom-up do sklepów
    if stores is not None and len(stores) == len(y_true):
        _aggregate_eval(
            rows, "Agregacja bottom-up: sklep", np.asarray(stores).astype(str), dates, y_true, preds
        )

    # 4) Suma całkowita
    _aggregate_eval(rows, "Agregacja bottom-up: suma", np.full(len(y_true), "SUMA"), dates, y_true, preds)
    return pd.DataFrame(rows)



RECON_METHODS = ("OLS", "WLS struktura", "WLS wariancja")


def build_summing_matrix(bottom_stores: np.ndarray, bottom_cats: np.ndarray):
    """Zwraca (S, nazwy_węzłów, poziomy) dla hierarchii grupowanej: suma, sklepy, kategorie, szeregi jednostkowe."""
    nb = len(bottom_stores)
    stores = list(pd.unique(bottom_stores))
    cats = list(pd.unique(bottom_cats))
    rows = [np.ones(nb)]
    names = ["SUMA"]
    levels = ["suma"]
    for s in stores:
        rows.append((bottom_stores == s).astype(float))
        names.append(f"sklep:{s}")
        levels.append("sklep")
    if len(cats) > 1:  # jedna kategoria (np. Favorita bez items.csv) = duplikat sumy: poziom pomijamy
        for c in cats:
            rows.append((bottom_cats == c).astype(float))
            names.append(f"kategoria:{c}")
            levels.append("kategoria")
    S = np.vstack(rows + [np.eye(nb)])
    names += [f"szereg:{i}" for i in range(nb)]
    levels += ["szereg"] * nb
    return S, names, np.array(levels)


def reconcile_forecasts(S: np.ndarray, base: np.ndarray, w_diag: np.ndarray) -> np.ndarray:
    """
    Uzgadnia prognozy bazowe. base: (T, m) wiersz = jedna data, kolumny = węzły w kolejności wierszy S.
    w_diag: (m,) dodatnie wagi (wariancje) macierzy W. Zwraca (T, m) prognozy spójne: y~ = S b~.
    """
    S = np.asarray(S, dtype=float)
    base = np.asarray(base, dtype=float)
    winv = 1.0 / np.maximum(np.asarray(w_diag, dtype=float), 1e-12)
    StWinv = S.T * winv[None, :]                       # (nb, m)
    A = StWinv @ S                                     # (nb, nb)
    P = np.linalg.solve(A, StWinv)                     # (nb, m)  = (S'W^-1 S)^-1 S'W^-1
    b_tilde = base @ P.T                               # (T, nb)
    return b_tilde @ S.T                               # (T, m)


def aggregate_base_forecast(hist: np.ndarray, hist_dates: np.ndarray, target_dates: np.ndarray,
                            season: int = 7) -> np.ndarray:
    """
    Wspólna metoda bazowa dla poziomów zagregowanych: sezonowy (dzień tygodnia) wskaźnik multiplikatywny +
    prosty SES (alfa dobrana siatką po SSE jednokrokowym) na szeregu odsezonowanym; prognoza płaska x wskaźnik.
    Używa wyłącznie historii sprzed okna testowego (bez wycieku).
    """
    hist = np.asarray(hist, dtype=float)
    d = pd.to_datetime(hist_dates)
    dow = np.asarray(d.dayofweek)
    tail = max(season * 8, season)
    idx = np.arange(len(hist))[-tail:]
    overall = float(np.mean(hist[idx])) if len(idx) else 0.0
    factors = np.ones(7)
    if overall > 1e-9:
        for k in range(7):
            sel = idx[dow[idx] == k]
            if len(sel):
                factors[k] = max(float(np.mean(hist[sel])) / overall, 1e-3)
    ds = hist / factors[dow]
    best_a, best_sse = 0.3, np.inf
    for a in (0.05, 0.1, 0.2, 0.3, 0.5):
        lvl, sse = ds[0], 0.0
        for v in ds[1:]:
            sse += (v - lvl) ** 2
            lvl = a * v + (1 - a) * lvl
        if sse < best_sse:
            best_a, best_sse = a, sse
    lvl = ds[0]
    for v in ds[1:]:
        lvl = best_a * v + (1 - best_a) * lvl
    tdow = np.asarray(pd.to_datetime(target_dates).dayofweek)
    return np.maximum(lvl * factors[tdow], 0.0)


def evaluate_reconciliation(
    hist_df: pd.DataFrame, test_df: pd.DataFrame, preds: Dict[str, np.ndarray],
    return_nodes: bool = False,
):
    """
    hist_df: kolumny [date, sid, store, cat, y] (historia przed oknem testowym);
    test_df: kolumny [date, sid, store, cat, y] (okno testowe, ta sama kolejność co wektory prognoz).
    Zwraca tabelę (level, model, method, n, MAE, RMSE, WAPE, Bias): metody = bottom-up + RECON_METHODS.
    """
    bottoms = (test_df.drop_duplicates("sid")[["sid", "store", "cat"]].reset_index(drop=True))
    S, names, levels = build_summing_matrix(bottoms["store"].to_numpy(), bottoms["cat"].to_numpy())
    nb = len(bottoms)
    dates = np.sort(test_df["date"].unique())
    T = len(dates)
    sid_pos = {s: i for i, s in enumerate(bottoms["sid"])}
    di = {d: i for i, d in enumerate(dates)}

    def to_matrix(values: np.ndarray) -> np.ndarray:
        M = np.full((T, nb), np.nan)
        r = test_df["date"].map(di).to_numpy()
        c = test_df["sid"].map(sid_pos).to_numpy()
        M[r, c] = values
        return M

    Y = to_matrix(test_df["y"].to_numpy(float))
    if np.isnan(Y).any():
        raise ValueError("Niepełna siatka (data x szereg) w oknie testowym")
    truth = Y @ S.T                                                   # (T, m) prawdziwe wartości wszystkich węzłów

    # --- prognozy bazowe agregatów: wspólna metoda na zagregowanej historii ---
    hist_dates_all = np.sort(hist_df["date"].unique())
    node_hist = []
    for nm, lv in zip(names[: S.shape[0] - nb], levels[: S.shape[0] - nb]):
        if lv == "suma":
            ser = hist_df.groupby("date")["y"].sum()
        elif lv == "sklep":
            ser = hist_df[hist_df["store"] == nm.split(":", 1)[1]].groupby("date")["y"].sum()
        else:
            ser = hist_df[hist_df["cat"] == nm.split(":", 1)[1]].groupby("date")["y"].sum()
        ser = ser.reindex(hist_dates_all, fill_value=0.0)
        node_hist.append(ser.to_numpy(float))
    n_up = S.shape[0] - nb
    base_up = np.column_stack(
        [aggregate_base_forecast(h, hist_dates_all, dates) for h in node_hist]
    ) if n_up else np.zeros((T, 0))

    # --- wagi: struktura i wariancja reszt sezonowo-naiwnej (lag 7) z ostatnich 90 dni historii ---
    w_struct = S.sum(axis=1)
    hp = hist_df.pivot_table(index="date", columns="sid", values="y", aggfunc="sum").reindex(columns=bottoms["sid"]).fillna(0.0)
    Hb = hp.to_numpy(float)
    Hall = np.column_stack([Hb @ S[: n_up].T, Hb]) if n_up else Hb
    res = (Hall[7:] - Hall[:-7])[-90:]
    w_var = np.maximum(res.var(axis=0), 1e-6) if len(res) > 2 else np.ones(Hall.shape[1])

    rows: List[Dict] = []
    node_fc: Dict[str, Dict[str, np.ndarray]] = {}
    lvl_names = {"suma": "SUMA", "sklep": "Sklepy", "kategoria": "Kategorie", "szereg": "Szeregi jednostkowe"}

    def emit(model: str, method: str, F: np.ndarray) -> None:
        for lv, lbl in lvl_names.items():
            sel = levels == lv
            if not sel.any():
                continue  # poziom nieobecny (np. brak kategorii w Favorita)
            rows.append({"level": lbl, "model": model, "method": method, "n": int(T * sel.sum()),
                         **_metrics(truth[:, sel].ravel(), F[:, sel].ravel())})

    for model, p in preds.items():
        B = to_matrix(np.asarray(p, dtype=float))
        base = np.column_stack([base_up, B])                       # (T, m)
        bu = np.column_stack([B @ S[:n_up].T, B]) if n_up else B   # bottom-up
        emit(model, "bottom-up", bu)
        node_fc[model] = {"bottom-up": bu}
        for method, w in (("OLS", np.ones(S.shape[0])), ("WLS struktura", w_struct), ("WLS wariancja", w_var)):
            F = reconcile_forecasts(S, base, w)
            Bn = np.maximum(F[:, n_up:], 0.0)                      # nieujemność popytu, potem agregacja (spójność)
            Fc = np.column_stack([Bn @ S[:n_up].T, Bn]) if n_up else Bn
            emit(model, method, Fc)
            node_fc[model][method] = Fc
    df_out = pd.DataFrame(rows)
    if not return_nodes:
        return df_out

    # Dane do wykresów GUI: wszystkie węzły hierarchii (suma, sklepy, kategorie, szeregi) dla każdej metody
    node_names = [n if lv != "szereg" else str(bottoms["sid"].iloc[int(n.split(":")[1])])
                  for n, lv in zip(names, levels)]
    nodes: Dict[str, Any] = {
        "dates": dates, "names": node_names, "levels": np.asarray(levels), "truth": truth,
        "forecasts": node_fc, "methods": ["bottom-up"] + list(RECON_METHODS),
    }
    # Poziom „produkt (suma po sklepach)": tylko bottom-up (poza hierarchią uzgadnianą)
    sids = bottoms["sid"].astype(str).to_numpy()
    sts = bottoms["store"].astype(str).to_numpy()
    items = np.array([s[: -(len(st) + 1)] if s.endswith("_" + st) else "" for s, st in zip(sids, sts)])
    if (items != "").all() and 1 < len(np.unique(items)) < nb:
        uitems = list(pd.unique(items))
        Pm = np.vstack([(items == it).astype(float) for it in uitems])      # (P, nb)
        nodes["product"] = {
            "names": uitems,
            "truth": Y @ Pm.T,
            "forecasts": {m: to_matrix(np.asarray(p, float)) @ Pm.T for m, p in preds.items()},
        }
    return df_out, nodes


def _holm(p: np.ndarray) -> np.ndarray:
    """Korekta Holma (1979) dla wektora wartości p (NaN pomijane)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if ok.size == 0:
        return out
    order = ok[np.argsort(p[ok])]
    m = len(order)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        out[i] = min(1.0, run)
    return out


def evaluate_reconciliation_rolling(
    full_df: pd.DataFrame,
    window_bounds: List[tuple],
    preds_pool: Dict[str, np.ndarray],
    pool0: int,
    alpha: float = 0.05,
):
    """
    Uzgadnianie hierarchii na K kroczących oknach (rolling-origin).

    full_df: kolumny [date, sid, store, cat, y] dla WSZYSTKICH wierszy (indeks = pozycja wiersza w danych);
    window_bounds[j] = (początek, koniec) wierszy okna j; historia okna j = wiersze przed jego początkiem;
    preds_pool[model] = prognozy dla wierszy od `pool0` do końca danych (kolejność wierszy zachowana).

    Zwraca (summary, per_window):
      per_window - metryki (level, model, method, window, ...) z każdego okna;
      summary    - średnie po oknach (WAPE_mean, WAPE_sd) oraz, dla metod uzgadniania, różnica WAPE względem
                   bottom-up (d_WAPE <0 = poprawa), jednostronny test t na różnicach z K okien (df = K-1; jednostką
                   jest okno, bo błędy wewnątrz okna są skorelowane) i p po korekcie Holma w obrębie poziomu hierarchii.
    """
    from scipy import stats

    frames = []
    for j, (a, b) in enumerate(window_bounds):
        hist = full_df.iloc[:a]
        test = full_df.iloc[a:b]
        preds_j = {m: np.asarray(p, dtype=float)[a - pool0: b - pool0] for m, p in preds_pool.items()}
        try:
            r = evaluate_reconciliation(hist, test, preds_j)
        except Exception:
            continue
        r["window"] = j
        frames.append(r)
    if not frames:
        return None, None
    per_window = pd.concat(frames, ignore_index=True)
    K = per_window["window"].nunique()

    key = ["level", "model", "method"]
    g = per_window.groupby(key, sort=False)
    summary = g.agg(n_windows=("window", "nunique"), WAPE=("WAPE", "mean"), WAPE_sd=("WAPE", "std"),
                    MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), Bias=("Bias", "mean")).reset_index()

    wmap = {(r.level, r.model, r.method, r.window): r.WAPE for r in per_window.itertuples()}
    d_mean, p_one = [], []
    for row in summary.itertuples():
        if row.method == "bottom-up":
            d_mean.append(0.0)
            p_one.append(np.nan)
            continue
        d = np.array([wmap[(row.level, row.model, row.method, w)] - wmap[(row.level, row.model, "bottom-up", w)]
                      for w in sorted(per_window["window"].unique())
                      if (row.level, row.model, row.method, w) in wmap and (row.level, row.model, "bottom-up", w) in wmap],
                     dtype=float)
        d = d[np.isfinite(d)]
        d_mean.append(float(d.mean()) if len(d) else np.nan)
        if len(d) >= 3 and np.std(d) > 1e-12:
            p_one.append(float(stats.ttest_1samp(d, 0.0, alternative="less").pvalue))   # H1: uzgadnianie zmniejsza WAPE
        else:
            p_one.append(1.0 if len(d) >= 3 else np.nan)
    summary["d_WAPE_vs_bottom_up"] = d_mean
    summary["p_one_sided"] = p_one
    summary["p_holm"] = np.nan
    for lv in summary["level"].unique():
        sel = (summary["level"] == lv) & (summary["method"] != "bottom-up")
        summary.loc[sel, "p_holm"] = _holm(summary.loc[sel, "p_one_sided"].to_numpy(float))
    summary["poprawa_istotna"] = (summary["p_holm"] < alpha) & (summary["d_WAPE_vs_bottom_up"] < 0)
    summary.attrs["n_windows"] = int(K)
    return summary, per_window