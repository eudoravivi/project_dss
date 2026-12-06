"""Test end-to-end (headless): M5-like i Rossmann-like, wszystkie modele, retrening, eksport."""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dss_app import ForecastingPipelineService, PipelineConfig  # noqa: E402
from dss_app.exporting import export_results_csv  # noqa: E402
from tests.synthetic_data import make_m5_like, make_rossmann_like  # noqa: E402


def run(label, paths, **kw):
    cfg = PipelineConfig(csv_paths=paths, dataset_label=label, n_trials=2, selected_threads=4,
                         model_store_dir=tempfile.mkdtemp(), **kw)
    t = time.time()
    res = ForecastingPipelineService().run(cfg, progress_callback=lambda p, m: None)
    print(f"[{label}] {time.time()-t:.1f}s lider={res.best_model_name} h={res.effective_horizon}")
    for n, m in res.models_metrics.items():
        print(f"   {n:32s} MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f} MAPE={m['MAPE']:.1f} WAPE={m['WAPE']:.1f}")
    return cfg, res


if __name__ == "__main__":
    d = tempfile.mkdtemp()
    cfg, res = run("m5", make_m5_like(os.path.join(d, "m5")), tmax_sec=600)
    assert res.cv_metrics is not None and len(res.cv_metrics) >= 3
    assert res.hierarchy_metrics is not None and res.feature_importance
    print("notes:", res.notes)
    print("feasibility:", {k: v for k, v in res.feasibility.items() if k != "model_train_times_sec"})
    print("amdahl p:", res.amdahl_lpt_results["worker_counts"], [round(x, 2) for x in res.amdahl_lpt_results["empirical_speedup"]])
    print("loss:", {n: p.get("_loss") for n, p in res.models_params.items() if "_loss" in p})
    out = export_results_csv(res, os.path.join(d, "out"))
    print("csv:", [os.path.basename(f) for f in out["files"]])
    cfg2 = PipelineConfig(**{**cfg.__dict__, "retrain": True, "enabled_models": ["rf", "xgboost", "lightgbm"]})
    res2 = ForecastingPipelineService().run(cfg2)
    assert res2.retrained, "retrening powinien użyć zapisanych parametrów"
    print("retrain ok", res2.notes)
    run("rossmann", make_rossmann_like(os.path.join(d, "ross")))
    print("E2E OK")