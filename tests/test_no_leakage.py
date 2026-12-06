"""Test braku wycieku: zmiana celu w oknie testowym nie może zmienić ŻADNEJ cechy w wierszach testowych/treningowych."""
import os, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dss_app import ForecastingPipelineService, PipelineConfig
from dss_app.data_cleaning import CleaningConfig, clean_panel
from tests.synthetic_data import make_m5_like

svc = ForecastingPipelineService()
cfg = PipelineConfig(csv_paths=make_m5_like(tempfile.mkdtemp()), dataset_label="leak")
b1, _ = svc._load_and_prepare_data(cfg)
h = 28
val_start, test_start, step = svc._compute_split_boundaries(b1.df["date"], h)
b2, _ = svc._load_and_prepare_data(cfg)
m = (b2.df["date"] >= test_start).to_numpy()
b2.df.loc[m, "target"] = b2.df.loc[m, "target"].to_numpy() * 100 + 7  # drastyczna zmiana celu w teście

# czyszczenie nie może ruszyć wartości testowych
c1, rep = clean_panel(b1.df, fit_end=test_start, cfg=CleaningConfig())
t1 = b1.df.sort_values(["series_id", "date"]); c1s = c1.sort_values(["series_id", "date"])
mt = (t1["date"] >= test_start).to_numpy()
assert np.allclose(t1["target"].to_numpy()[mt], c1s["target"].to_numpy()[mt]), "czyszczenie zmieniło cel testowy"

f1 = svc._extract_features_and_target(b1, cfg, 1, 4.0, None)
f2 = svc._extract_features_and_target(b2, cfg, 1, 4.0, None)
X1, X2 = f1[1], f2[1]
assert list(X1.columns) == list(X2.columns) and X1.shape == X2.shape
diff = [c for c in X1.columns if not np.allclose(X1[c].to_numpy(dtype=float), X2[c].to_numpy(dtype=float), equal_nan=True)]
assert not diff, f"WYCIEK: cechy zależne od celu testowego: {diff}"
print(f"OK: {X1.shape[1]} cech niezależnych od celu w oknie testowym (h={h}); czyszczenie nie zmienia testu")


# --- Zmienna egzogeniczna nieznana w przyszłości (np. cena ropy) ---
# Wartości z dat >= początek okna testowego nie mogą zmieniać cech w wierszach testowych, bo w chwili
# wystawienia prognozy (h dni wcześniej) są jeszcze nieznane.
b3, _ = svc._load_and_prepare_data(cfg)
b4, _ = svc._load_and_prepare_data(cfg)
for b in (b3, b4):
    b.df["dcoilwtico"] = 50.0 + np.sin(b.df["date"].astype("int64").to_numpy() / 8.64e13 / 10.0)
m4 = (b4.df["date"] >= test_start).to_numpy()
b4.df.loc[m4, "dcoilwtico"] = b4.df.loc[m4, "dcoilwtico"].to_numpy() * 3.0 + 11.0  # drastyczna zmiana ropy w teście
g3 = svc._extract_features_and_target(b3, cfg, 1, 4.0, None)
g4 = svc._extract_features_and_target(b4, cfg, 1, 4.0, None)
Y3, Y4 = g3[1], g4[1]
assert "dcoilwtico" in Y3.columns, "brak kolumny dcoilwtico w macierzy cech"
diff_o = [c for c in Y3.columns if not np.allclose(Y3[c].to_numpy(dtype=float), Y4[c].to_numpy(dtype=float), equal_nan=True)]
assert not diff_o, f"WYCIEK ZMIENNEJ EGZOGENICZNEJ: cechy zależne od przyszłej ropy: {diff_o}"
print("OK: ropa z okna testowego nie wpływa na cechy w oknie testowym")


# --- Przyczynowa imputacja braków w zmiennej celu ---
# Uzupełnienie braku w dniu t może zależeć wyłącznie od obserwacji z dni <= t. Zmiana wartości
# PO dniu odcięcia nie może więc zmienić żadnej wartości uzupełnionej w dniach <= odcięcie.
# Dotyczy to wszystkich wspieranych metod; zgłoszenie usuniętej metody "interpolate"
# (korzystającej z przyszłości) musi dawać wynik metody przyczynowej "seasonal_ffill".
rng = np.random.default_rng(0)
n_days, n_ser, cut = 120, 3, 80
dates = pd.date_range("2020-01-01", periods=n_days)
frame = pd.DataFrame({
    "date": np.tile(dates, n_ser),
    "series_id": np.repeat([f"s{i}" for i in range(n_ser)], n_days),
    "target": rng.poisson(5.0, n_days * n_ser).astype(float),
})
gaps = [10, 11, 25, 40, 41, 42, 60, 79]          # luki przed odcięciem (także blisko niego)
for s in range(n_ser):
    frame.loc[frame.index[s * n_days + np.array(gaps + [90, 95])], "target"] = np.nan   # luki także po odcięciu
frame_f = frame.copy()
after = (frame_f["date"] > dates[cut]).to_numpy()
vals = frame_f["target"].to_numpy().copy()
vals[after & ~np.isnan(vals)] = vals[after & ~np.isnan(vals)] * 100 + 13       # drastyczna zmiana przyszłości
frame_f["target"] = vals
before = (frame["date"] <= dates[cut]).to_numpy()

res = {}
for method in ("seasonal_ffill", "ffill", "zero", "interpolate"):
    ccfg = CleaningConfig(outlier_method="none", imputation=method)
    ca, _ = clean_panel(frame, cfg=ccfg)
    cb, _ = clean_panel(frame_f, cfg=ccfg)
    ca = ca.sort_values(["series_id", "date"]).reset_index(drop=True)
    cb = cb.sort_values(["series_id", "date"]).reset_index(drop=True)
    assert not ca["target"].isna().any(), f"{method}: pozostały braki"
    ok = np.allclose(ca["target"].to_numpy()[before], cb["target"].to_numpy()[before])
    assert ok, f"WYCIEK IMPUTACJI ({method}): wartość uzupełniona zależy od obserwacji z przyszłości"
    res[method] = ca["target"].to_numpy()
assert np.allclose(res["interpolate"], res["seasonal_ffill"]), "'interpolate' powinno być zastąpione przez 'seasonal_ffill'"
print("OK: imputacja braków jest przyczynowa (seasonal_ffill, ffill, zero); 'interpolate' zastąpione metodą przyczynową")