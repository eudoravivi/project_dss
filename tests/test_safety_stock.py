"""
Test zapasu bezpieczeństwa dla przerywanego, skośnego popytu.

Sprawdza, że (1) kwantyl empiryczny błędu skumulowanego w czasie dostawy daje osiągnięty poziom
obsługi (CSL) bliski docelowego P na okresie NIEUŻYTYM w kalibracji, (2) wzór normalny z·σ·sqrt(L)
daje na takim popycie CSL poniżej celu (to uzasadnia odejście od założenia normalności),
(3) kalibracja nie korzysta z okna oceny (podział po dacie), (4) `bullwhip_analysis` działa z kalibracją
i bez niej, a BWE nie zależy od metody SS.
Uruchomienie: python tests/test_safety_stock.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dss_app.inventory import bullwhip_analysis, service_level_validation  # noqa: E402

rng = np.random.default_rng(1)
n_ser, n_days, cal_days, L, P = 300, 330, 230, 7, 0.95
dates = pd.date_range("2020-01-01", periods=n_days)
frames = []
for i in range(n_ser):
    p_sale = rng.uniform(0.05, 0.35)                      # przerywany popyt (dużo zer)
    size = rng.lognormal(mean=rng.uniform(0.3, 1.5), sigma=0.9, size=n_days)   # skośne wielkości sprzedaży
    d = np.where(rng.random(n_days) < p_sale, np.round(size), 0.0)
    frames.append(pd.DataFrame({"d": dates, "sid": f"s{i}", "y": d, "f": d[:cal_days].mean()}))
df = pd.concat(frames, ignore_index=True).sort_values(["d", "sid"]).reset_index(drop=True)
split = dates[cal_days]

rows = service_level_validation(
    df["d"].to_numpy(), df["sid"].to_numpy(), df["y"].to_numpy(), {"stala": df["f"].to_numpy()},
    split_date=split, lead_time_steps=L, service_level=P,
)
assert len(rows) == 1, "brak wyniku walidacji"
r = rows[0]
print(f"CSL (cel {P:.2f}): empiryczny={r['csl_empirical']:.3f}, normalny={r['csl_normal']:.3f}, "
      f"n_okien={r['n_eval_windows']}, SS_emp={r['ss_sku_sum_empirical']:.0f}, SS_norm={r['ss_sku_sum_normal']:.0f}")
assert abs(r["csl_empirical"] - P) <= 0.03, "kwantyl empiryczny powinien dawać CSL bliski celowi"
assert r["csl_normal"] < P - 0.01, "wzór normalny na przerywanym popycie powinien niedoszacowywać zapas"
assert r["csl_empirical"] > r["csl_normal"], "kwantyl empiryczny powinien dawać wyższy CSL niż wzór normalny"
print("OK: kwantyl empiryczny osiąga poziom obsługi bliski celu, wzór normalny go nie osiąga")

# brak przecieku: zmiana popytu po dacie podziału nie zmienia SS z kalibracji
y2 = df["y"].to_numpy().copy()
y2[(df["d"] >= split).to_numpy()] *= 5.0
rows2 = service_level_validation(
    df["d"].to_numpy(), df["sid"].to_numpy(), y2, {"stala": df["f"].to_numpy()},
    split_date=split, lead_time_steps=L, service_level=P,
)
assert abs(rows2[0]["ss_sku_sum_empirical"] - r["ss_sku_sum_empirical"]) < 1e-9, "WYCIEK: SS zależy od okna oceny"
assert abs(rows2[0]["ss_sku_sum_normal"] - r["ss_sku_sum_normal"]) < 1e-9, "WYCIEK: SS (normalny) zależy od okna oceny"
print("OK: zapas kalibrowany wyłącznie na danych sprzed okna oceny")

# bullwhip_analysis: z kalibracją i bez; BWE niezależne od metody SS
ev = df[df["d"] >= split]
cal = df[df["d"] < split].assign(e=lambda x: x["y"] - x["f"])[["d", "sid", "e"]]
args = (ev["d"].to_numpy(), ev["sid"].to_numpy(), ev["y"].to_numpy(), {"stala": ev["f"].to_numpy()})
a = bullwhip_analysis(*args, lead_time_steps=L, service_level=P, calibration={"stala": cal})["stala"]
b = bullwhip_analysis(*args, lead_time_steps=L, service_level=P)["stala"]
assert a["ss_basis"] == "kalibracja_okna_kroczace" and b["ss_basis"] == "okno_testowe"
assert abs(a["bullwhip_ratio"] - b["bullwhip_ratio"]) < 1e-9, "BWE nie powinno zależeć od poziomu SS"
assert a["safety_stock_sku_sum"] > a["safety_stock_sku_sum_normal"], "SS empiryczny powinien przewyższać normalny dla skośnego popytu"
print("OK: bullwhip_analysis działa z kalibracją i bez; BWE niezależne od metody SS")