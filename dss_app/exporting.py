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


# ----------------------------------------------------------------------------------------------
# Wspólne formatowanie wyników testów Diebolda–Mariano (GUI, raport HTML)
# ----------------------------------------------------------------------------------------------
def _short(name: str) -> str:
    return (str(name).replace(" (Optuna)", "").replace("Wygładzanie wykładnicze (SES)", "SES")
            .replace("Średnia krocząca (MA7)", "MA7"))


def _fmt_p(p: Any) -> str:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "—"
    if p != p:
        return "—"
    return "<0,0001" if p < 1e-4 else f"{p:.4f}".replace(".", ",")


def _who(w: Any) -> str:
    return {"model_1": "ML", "model_2": "model 2"}.get(str(w), "—")


def _verdict_short(t: Dict[str, Any]) -> str:
    k1, k2 = int(t.get("criteria_for_model_1", 0)), int(t.get("criteria_for_model_2", 0))
    if k2 > 0:
        return f"przewaga modelu 2 ({k2}/5)"
    if k1 == 5:
        return "POTWIERDZONA 5/5"
    if k1 > 0:
        return f"częściowa {k1}/5"
    return "brak różnicy"


def dm_text_lines(result: PipelineResult) -> List[str]:
    """Sekcje tekstowe GUI: test DM na oknie testowym oraz na kroczących oknach (każdy ML vs każdy klasyczny, Holm)."""
    L: List[str] = []
    single = list(getattr(result, "dm_test_results", []) or [])
    roll = getattr(result, "rolling_results", None) or {}
    tests = list(roll.get("tests", []) or [])
    note = (
        "Ujemna statystyka DM = mniejsza strata modelu pierwszego (ML). p_H = wartość p po korekcie Holma "
        "(alfa = 0,05) liczonej osobno w rodzinie porównań i osobno dla SE (~RMSE) i AE (~MAE/WAPE)."
    )
    L += ["=" * 100, "2. TEST DIEBOLDA–MARIANO I TESTY ISTOTNOŚCI NA KROCZĄCYCH OKNACH TESTOWYCH (PRZEWAGA KAŻDEGO MODELU ML)", "=" * 100]
    if not tests:
        L.append("Test DM nie został wykonany: ewaluacja na kroczących oknach została pominięta (" + str(roll.get("reason") or "wyłączona w konfiguracji") + "). Test DM na pojedynczym oknie 28 dni nie jest raportowany (zbyt niska moc).\n")
        return L
    L.append(
        f"Okna: {roll.get('n_windows')} x {roll.get('horizon_steps')} dni, szeregów: {roll.get('n_series')}, "
        f"obserwacji: {roll.get('n_obs')}, powtórzeń bootstrapu: {roll.get('bootstrap_reps')}."
    )
    pooled = list(roll.get("pooled", []) or [])
    if pooled:
        L += ["", f"Ranking modeli na kroczących oknach (łącznie {roll.get('n_windows')} x {roll.get('horizon_steps')} dni, "
                  f"{roll.get('n_series')} szeregów; sortowanie wg RMSE):", "-" * 100,
              f"{'Model':<34} | {'RMSE':>8} | {'MAE':>8} | {'WAPE [%]':>9} | {'Bias sumy [%]':>13}", "-" * 100]
        for r in sorted(pooled, key=lambda x: x["RMSE"]):
            L.append(f"{_short(r['model']):<34} | {r['RMSE']:>8.3f} | {r['MAE']:>8.3f} | {r['WAPE']:>9.2f} | "
                     f"{r.get('Bias_pct', float('nan')):>13.2f}")
        L.append("Ranking z sekcji 1 dotyczy jednego okna (28 dni); ranking powyżej uśrednia wszystkie okna kroczące "
                 "i jest podstawą porównań istotności oraz wyboru lidera (kryterium: RMSE na wspólnej próbie wszystkich okien; "
                 "wybór lidera nie jest testem hipotez — rodziny testów ML vs klasyczny są z góry ustalone i od lidera nie zależą).")
        L.append("")
    L.append(note)
    L.append("p1_H SE = jednostronny test DM (H1: model pierwszy ma mniejszą stratę kwadratową), po korekcie Holma; "
             "p_H = test dwustronny (wykrywa też przewagę rywala). Każde p DM jest wartością większą z dwóch: "
             "DM z korektą HLN na szeregu dziennym oraz testu t na średnich K okien (okna ≈ niezależne, błędy wewnątrz "
             "okna skorelowane), więc wniosek jest odporny na zależność wewnątrz okna.")
    L.append("Kryteria (5): DM-SE, DM-AE, Wilcoxon (błąd bezwzględny per szereg), bootstrap WAPE, bootstrap RMSE;"
             " przewaga POTWIERDZONA wymaga zgodności wszystkich 5 po korekcie Holma.")
    for fam in ("ML vs klasyczny", "ML vs ML", "lider vs reszta"):
        rows = [t for t in tests if t.get("family") == fam]
        if not rows:
            continue
        L += ["", f"Rodzina: {fam} (liczba porównań: {len(rows)}, korekta Holma)", "-" * 100,
              f"{'Para':<34} | {'p_H SE':>8} | {'p1_H SE':>8} | {'p_H AE':>8} | {'p_H Wil.':>8} | {'dWAPE pp':>8} | Wniosek", "-" * 100]
        for t in rows:
            pair = f"{_short(t['model_1'])} vs {_short(t['model_2'])}"
            L.append(
                f"{pair:<34} | {_fmt_p(t.get('p_value_se_holm')):>8} | {_fmt_p(t.get('p_one_se_holm')):>8} | {_fmt_p(t.get('p_value_ae_holm')):>8} | "
                f"{_fmt_p(t.get('wilcoxon_p_ae_holm')):>8} | {str(round(t['wape_diff_pp'], 2)).replace('.', ',') if False else format(t['wape_diff_pp'], '.2f').replace('.', ','):>8} | {_verdict_short(t)}"
            )
    fam_rows = [t for t in tests if t.get("family") == "ML vs klasyczny"]
    if fam_rows:
        L += ["", "Podsumowanie przewagi modeli ML nad modelami nieuczeniowymi:", "-" * 100]
        for m in sorted({t["model_1"] for t in fam_rows}):
            conf = [_short(t["model_2"]) for t in fam_rows if t["model_1"] == m and t.get("criteria_for_model_1") == 5 and not t.get("criteria_for_model_2")]
            part = [_short(t["model_2"]) for t in fam_rows if t["model_1"] == m and 0 < t.get("criteria_for_model_1", 0) < 5 and not t.get("criteria_for_model_2")]
            none = [_short(t["model_2"]) for t in fam_rows if t["model_1"] == m and not t.get("criteria_for_model_1") and not t.get("criteria_for_model_2")]
            rival = [_short(t["model_2"]) for t in fam_rows if t["model_1"] == m and t.get("criteria_for_model_2")]
            L.append(f"{_short(m)}: potwierdzona nad: {', '.join(conf) or '—'}; częściowa nad: {', '.join(part) or '—'}; "
                     f"brak różnicy: {', '.join(none) or '—'}; rywal lepszy: {', '.join(rival) or '—'}")
    bd = list(roll.get("bias_diagnostics", []) or [])
    if bd:
        L += ["", "Diagnostyka obciążenia sumy prognoz (agregat po szeregach, kroczące okna):", "-" * 100,
              f"{'Model':<34} | {'WAPE agreg. [%]':>15} | {'Bias sumy [%]':>13} | Okna o tym samym znaku | Ocena", "-" * 100]
        for b in bd:
            L.append(f"{_short(b['model']):<34} | {b['agg_wape_pct']:>15.2f} | {b['sum_bias_pct']:>13.2f} | "
                     f"{b['windows_same_sign']:>10}/{b['n_windows']:<11} | {b['direction']}")
        L.append("Systematyczne obciążenie: |bias sumy| > 5% i ten sam znak w co najmniej 80% okien. Taki wynik wymaga "
                 "diagnostyki (funkcja straty Tweedie/Poisson z odwrotnością logarytmiczną, zerowa inflacja, kalibracja sumy).")
    cav = roll.get("caveat")
    if cav:
        L += ["", "Zastrzeżenia: " + str(cav)]
    L.append("")
    return L


def dm_html_sections(result: PipelineResult) -> str:
    """Sekcje HTML z wynikami testów DM (pojedyncze okno i kroczące okna, z korektą Holma)."""
    import html as _h

    def tbl(header: List[str], rows: List[List[Any]]) -> str:
        th = "".join(f"<th>{_h.escape(h)}</th>" for h in header)
        body = "".join("<tr>" + "".join(f"<td>{_h.escape(str(v))}</td>" for v in r) + "</tr>" for r in rows)
        return f"<table><tr>{th}</tr>{body}</table>"

    out: List[str] = []
    single = []  # test DM na pojedynczym oknie nie jest raportowany (niska moc); tylko kroczące okna
    roll = getattr(result, "rolling_results", None) or {}
    tests = list(roll.get("tests", []) or [])
    if single:
        out.append("<h2>Test Diebolda–Mariano: pojedyncze okno testowe (korekta Holma)</h2>"
                   "<p>Ujemna statystyka DM oznacza mniejszą stratę modelu pierwszego. Korekta Holma osobno w rodzinie "
                   "i osobno dla SE i AE. Pojedyncze okno ma niską moc testu.</p>")
        rows = [[r.get("family", ""), _short(r["model_1"]), _short(r["model_2"]), f"{r['dm_stat_se']:.2f}",
                 _fmt_p(r.get("p_value_se_holm", r["p_value_se"])), f"{r['dm_stat_ae']:.2f}",
                 _fmt_p(r.get("p_value_ae_holm", r["p_value_ae"])),
                 f"{_who(r.get('winner_se_holm'))} / {_who(r.get('winner_ae_holm'))}"] for r in single]
        out.append(tbl(["Rodzina", "Model 1", "Model 2", "DM SE", "p_Holm SE", "DM AE", "p_Holm AE", "Lepszy (SE / AE)"], rows))
    if tests:
        out.append(f"<h2>Testy istotności na kroczących oknach ({roll.get('n_windows')} x {roll.get('horizon_steps')} dni)</h2>"
                   "<p>Kryteria: DM-SE, DM-AE, Wilcoxon, bootstrap WAPE, bootstrap RMSE; wartości p po korekcie Holma "
                   "(osobno w rodzinie i dla każdej miary). Przewaga potwierdzona = zgodność wszystkich 5 kryteriów.</p>")
        rows = [[t.get("family", ""), _short(t["model_1"]), _short(t["model_2"]), _fmt_p(t.get("p_value_se_holm")), _fmt_p(t.get("p_one_se_holm")),
                 _fmt_p(t.get("p_value_ae_holm")), _fmt_p(t.get("wilcoxon_p_ae_holm")),
                 f"{t['wape_diff_pp']:.2f} [{t['wape_diff_ci_low']:.2f}; {t['wape_diff_ci_high']:.2f}]",
                 f"{t['rmse_diff']:.3f} [{t['rmse_diff_ci_low']:.3f}; {t['rmse_diff_ci_high']:.3f}]",
                 f"{100 * t['share_series_model1_better_ae']:.1f}%", _verdict_short(t)] for t in tests]
        out.append(tbl(["Rodzina", "Model 1", "Model 2", "p_H SE", "p1_H SE (jednostr.)", "p_H AE", "p_H Wilcoxon", "dWAPE [p.p.] i przedział",
                        "dRMSE i przedział", "Szeregi lepsze (AE)", "Wniosek"], rows))
        if roll.get("caveat"):
            out.append(f"<p><i>{_h.escape(str(roll['caveat']))}</i></p>")
    return "".join(out)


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
    _write(getattr(result, "reconciliation_metrics", None), folder / "metryki_uzgadnianie_hierarchii.csv", written)
    _write(getattr(result, "reconciliation_per_window", None), folder / "metryki_uzgadnianie_hierarchii_okna.csv", written)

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

    # 6b. Kroczące okna testowe: metryki per okno, łączne oraz testy istotności (DM, Wilcoxon, bootstrap)
    roll = getattr(result, "rolling_results", None) or {}
    if roll.get("n_windows"):
        _write(pd.DataFrame(roll.get("per_window", [])), folder / "rolling_metryki_okna.csv", written)
        _write(pd.DataFrame(roll.get("pooled", [])), folder / "rolling_metryki_lacznie.csv", written)
        _write(pd.DataFrame(roll.get("bias_diagnostics", [])), folder / "rolling_diagnostyka_obciazenia.csv", written)
        tests_df = pd.DataFrame(roll.get("tests", []))
        _write(tests_df, folder / "rolling_testy_istotnosci.csv", written)
        if len(tests_df) and "family" in tests_df.columns:
            fam = tests_df[tests_df["family"] == "ML vs klasyczny"]
            if len(fam):
                mat = fam.pivot(index="model_1", columns="model_2", values="wniosek").reset_index()
                _write(mat, folder / "rolling_macierz_ML_vs_klasyczne.csv", written)
        if roll.get("safety_stock_validation"):
            _write(pd.DataFrame(roll["safety_stock_validation"]), folder / "zapas_walidacja_poziomu_obslugi.csv", written)

    # 6b. Podsumowanie strojenia Optuna
    tun_rows = [
        {"model": n, "n_prob": p.get("_n_trials"), "n_prob_startowych_TPE": p.get("_n_startup_trials"), "n_prob_NaN_ukaranych": p.get("_n_nan_trials"),
         "kryterium_CV": p.get("_tuning_metric"), "CV_domyslne": p.get("_cv_score_default"),
         "CV_po_strojeniu": p.get("_cv_score_tuned"), "zysk_procent": p.get("_tuning_gain_pct")}
        for n, p in (result.models_params or {}).items() if "_n_trials" in p
    ]
    if tun_rows:
        _write(pd.DataFrame(tun_rows), folder / "strojenie_optuna_podsumowanie.csv", written)

    # 7. Ablacja
    abl = (result.ablation_results or {}).get("ablation_table")
    if abl:
        t = pd.DataFrame(abl)
        t["removed_features"] = t["removed_features"].apply(lambda v: ";".join(v) if v else "")
        _write(t, folder / "ablacja_cech.csv", written)
        note = (result.ablation_results or {}).get("reference_note")
        if note:
            (folder / "ablacja_cech_uwaga.txt").write_text(note + "\n", encoding="utf-8")
            written.append(folder / "ablacja_cech_uwaga.txt")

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
    stages_b = am.get("stages") or {}
    if stages_b:
        rows = []
        for st_name, st in stages_b.items():
            for i, p_ in enumerate(st["worker_counts"]):
                rows.append({
                    "etap": st_name, "p": p_, "T_p_sec": st["empirical_times_sec"][i],
                    "S_p": st["empirical_speedup"][i], "E_p": st["parallel_efficiency"][i],
                    "S_amdahl": st["amdahl_theoretical_speedup"][i], "s_sekwencyjny": st["serial_fraction_s"],
                    "szczyt_RSS_z_potomnymi_GB": (st.get("peak_rss_gb_by_p") or {}).get(p_),
                })
        _write(pd.DataFrame(rows), folder / "skalowalnosc_etapy_Tp_Sp_Ep.csv", written)
    if result.stage_timings:
        _write(
            pd.DataFrame({"etap": list(result.stage_timings), "czas_s": list(result.stage_timings.values())}),
            folder / "profilowanie_etapy.csv",
            written,
        )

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