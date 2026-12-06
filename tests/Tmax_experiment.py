"""
Eksperyment weryfikacji T_max: ten sam potok uruchamiany dla kilku liczb wątków (p), z pomiarem
rzeczywistego czasu T(p) i szczytowego RSS (proces główny + potomne), porównanym z projekcją
z benchmarku skalowalności i z limitem T_max.

Użycie (z katalogu projektu):
    python -m tests.tmax_experiment                      # dane syntetyczne (szybki test)
    python -m tests.tmax_experiment <katalog_csv> <etykieta> <tmax_sek> [p1,p2,...]
"""
import csv
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dss_app import ForecastingPipelineService, PipelineConfig  # noqa: E402


def main() -> None:
    if len(sys.argv) >= 4:
        paths, label, tmax = sys.argv[1], sys.argv[2], float(sys.argv[3])
        ps = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1, 2, 4, 6]
        csv_paths = [os.path.join(paths, f) for f in sorted(os.listdir(paths)) if f.lower().endswith(".csv")]
        n_trials = 15
    else:
        from tests.synthetic_data import make_m5_like
        d = tempfile.mkdtemp()
        csv_paths, label, tmax, ps, n_trials = make_m5_like(os.path.join(d, "m5")), "synt", 600.0, [1, 2], 2

    rows = []
    for p in ps:
        cfg = PipelineConfig(csv_paths=csv_paths, dataset_label=label, n_trials=n_trials, selected_threads=p,
                             tmax_sec=tmax, save_models=False)
        t0 = time.perf_counter()
        res = ForecastingPipelineService().run(cfg, progress_callback=lambda a, b: None)
        wall = time.perf_counter() - t0
        f, m = res.feasibility, res.memory_report
        rows.append({
            "p": p, "T_zmierzony_s": round(wall, 1), "T_max_s": tmax,
            "spelnia_Tmax": wall <= tmax,
            "T_projekcja_dla_p_s": round(f["projected_pipeline_time_sec"].get(p, float("nan")), 1),
            "szczyt_RSS_z_potomnymi_GB": round(m["peak_rss_gb"], 2),
            "w_limicie_RAM": m["within_limit"],
        })
        print(rows[-1], flush=True)
    out = os.path.join(os.getcwd(), f"tmax_eksperyment_{label}.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("zapisano:", out)


if __name__ == "__main__":
    main()