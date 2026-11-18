"""
Worker SARIMAX dla pojedynczego szeregu — funkcja najwyższego poziomu (możliwa do przesłania
do procesu potomnego), z lekkimi importami (bez XGBoost / LightGBM / Optuna).

Optymalizacje względem wersji naiwnej:
- opcjonalna estymacja parametrów na ostatnich `fit_window` obserwacjach (szybsza, ale mniej dokładna),
- `cov_type="none"` (pominięcie zbędnej macierzy kowariancji parametrów),
- prognozy z kroczącym początkiem: filtr Kalmana uruchamiany raz, potem `results.extend`.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict

import numpy as np

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    HAS_STATSMODELS = True
except ImportError:  # pragma: no cover
    SARIMAX = None  # type: ignore
    HAS_STATSMODELS = False


def fit_series(p: Dict[str, Any]) -> Dict[str, Any]:
    """Dopasowuje SARIMAX i generuje prognozy h-kroków dla punktów walidacyjnych i testowych."""
    r_idx: np.ndarray = p["r_idx"]
    y_seq: np.ndarray = p["y_seq"]
    horizon: int = p["horizon"]
    s_period: int = p["s_period"]
    fit_window: int = p["fit_window"]
    non_negative: bool = p["non_negative"]
    tr_core_local: np.ndarray = p["tr_core_local"]
    val_local: np.ndarray = p["val_local"]
    test_local: np.ndarray = p["test_local"]

    n_tr = int(np.sum(tr_core_local))
    if n_tr == 0:
        n_tr = int(p["n_full_train"])
    y_tr = y_seq[:n_tr] if n_tr > 0 else y_seq

    exog_seq = None
    exog_tr = None
    cand_exog = p.get("exog")
    if cand_exog is not None and len(y_tr) > 0:
        cand_tr = cand_exog[: len(y_tr)]
        non_const = np.std(cand_tr, axis=0) > 1e-8
        if np.any(non_const):
            exog_seq = cand_exog[:, non_const]
            exog_tr = cand_tr[:, non_const]

    f0 = max(0, len(y_tr) - fit_window)
    y_fit = y_tr[f0:]
    exog_fit = exog_tr[f0:] if exog_tr is not None else None

    use_seasonal = len(y_fit) >= max(2 * s_period + 6, 20)
    d_fixed = 1 if len(y_fit) >= 10 else 0
    D_fixed = 1 if (use_seasonal and len(y_fit) >= 3 * s_period) else 0
    if use_seasonal:
        specs = [
            ((1, d_fixed, 1), (1, D_fixed, 1, s_period)),
            ((0, d_fixed, 1), (0, D_fixed, 1, s_period)),
            ((1, d_fixed, 0), (1, D_fixed, 0, s_period)),
        ]
    else:
        specs = [((1, d_fixed, 1), (0, 0, 0, 0)), ((0, d_fixed, 1), (0, 0, 0, 0)), ((1, d_fixed, 0), (0, 0, 0, 0))]

    best_res, best_aic, best_spec = None, float("inf"), None
    if HAS_STATSMODELS and len(y_fit) >= 8 and float(np.std(y_fit)) > 1e-8:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for order, s_order in specs:
                try:
                    model = SARIMAX(
                        endog=y_fit,
                        exog=exog_fit,
                        order=order,
                        seasonal_order=s_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    fit_res = model.fit(disp=False, maxiter=60, cov_type="none")
                    aic_val = float(fit_res.aic)
                    if np.isfinite(aic_val) and aic_val < best_aic:
                        best_aic, best_res, best_spec = aic_val, fit_res, (order, s_order)
                except Exception:
                    continue

    info = None
    if best_res is not None and best_spec is not None:
        info = {"order": best_spec[0], "seasonal_order": best_spec[1], "aic": round(best_aic, 2)}

    eval_indices = np.flatnonzero(val_local | test_local)
    s_fallback = max(1, min(s_period, max(1, len(y_tr))))
    sigma_fb = float(np.std(np.diff(y_tr))) if len(y_tr) > 2 else max(1e-3, float(np.std(y_tr)))

    preds = np.zeros(len(y_seq), dtype=float)
    lowers = np.zeros(len(y_seq), dtype=float)
    uppers = np.zeros(len(y_seq), dtype=float)

    cur_res = None
    cur_end = -1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for local_t in eval_indices:
            origin_t = max(0, int(local_t - horizon))
            steps_needed = max(1, int(local_t - origin_t))
            try:
                if best_res is None or origin_t + 1 < 6:
                    raise ValueError("krótka historia")
                if cur_res is None or origin_t < cur_end:
                    cur_res = best_res.apply(
                        endog=y_seq[: origin_t + 1],
                        exog=exog_seq[: origin_t + 1] if exog_seq is not None else None,
                    )
                    cur_end = origin_t
                elif origin_t > cur_end:
                    cur_res = cur_res.extend(
                        endog=y_seq[cur_end + 1 : origin_t + 1],
                        exog=exog_seq[cur_end + 1 : origin_t + 1] if exog_seq is not None else None,
                    )
                    cur_end = origin_t

                exog_fut = None
                if exog_seq is not None:
                    raw_fut = exog_seq[origin_t + 1 : origin_t + 1 + steps_needed]
                    if len(raw_fut) < steps_needed:
                        pad = np.repeat(exog_seq[-1:], steps_needed - len(raw_fut), axis=0)
                        exog_fut = np.vstack([raw_fut, pad]) if len(raw_fut) > 0 else pad
                    else:
                        exog_fut = raw_fut

                fc = cur_res.get_forecast(steps=steps_needed, exog=exog_fut)
                mean_fc = float(np.asarray(fc.predicted_mean, dtype=float)[-1])
                ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)[-1]
                ci_low, ci_high = float(ci[0]), float(ci[1])
                if not (np.isfinite(mean_fc) and np.isfinite(ci_low) and np.isfinite(ci_high)):
                    raise ValueError("nieskończona predykcja")
            except Exception:
                cur_res, cur_end = None, -1
                k_back = ((local_t - origin_t - 1) // s_fallback + 1) * s_fallback
                ref_i = max(0, int(local_t - k_back))
                mean_fc = float(y_seq[ref_i])
                margin = float(1.96 * sigma_fb * np.sqrt(max(1.0, float(steps_needed) / float(s_fallback))))
                ci_low, ci_high = mean_fc - margin, mean_fc + margin

            if non_negative:
                mean_fc = max(0.0, mean_fc)
                ci_low = max(0.0, ci_low)
                ci_high = max(mean_fc, ci_high)
            preds[local_t], lowers[local_t], uppers[local_t] = mean_fc, ci_low, ci_high

    return {"sid": p["sid"], "r_idx": r_idx, "pred": preds, "lower": lowers, "upper": uppers, "info": info}
