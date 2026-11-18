# Demand Forecasting DSS

System wspomagania decyzji do prognozowania popytu (horyzont stały: **28 dni**) — porównanie modeli
klasycznych i uczenia nadzorowanego, z modułem wizualnym (CustomTkinter + Matplotlib).

## Uruchomienie
```
pip install -r requirements.txt
python gui_app_2.py                 # aplikacja okienkowa
python tools/retrain.py --csv ...   # automatyczny retrening (CLI, np. z cron)
python tests/test_e2e.py            # test end-to-end na danych syntetycznych (M5-like, Rossmann-like)
python tests/test_no_leakage.py     # test braku wycieku danych
python build_exe.py                 # PyInstaller -> dist/DemandDSS
```
Obsługiwane zbiory: Walmart M5 (`sales_train_*.csv` + `calendar.csv` + `sell_prices.csv`), Rossmann
(`train.csv` + `store.csv`), Favorita, dowolny CSV z kolumną daty i celu.

## Zgodność z wymaganiami
| Wymaganie | Realizacja (moduł) |
|---|---|
| Czyszczenie, odstające, imputacja | `data_cleaning.py` — progi IQR/z-score liczone **tylko z historii**, winsoryzacja, imputacja sezonowa; wiersze testowe nietykane |
| Cechy: okna kroczące, kalendarz, święta ruchome, opóźnienia | `feature_engineering.py` — wszystkie cechy pochodne celu przesunięte o ≥ h = 28; Wielkanoc (`easter`) + odległość do święta |
| Dekompozycja trend/sezonowość | cechy `decomp_*` (przyczynowe) + STL na szeregu zagregowanym (`analysis.py`, zakładka „Dane i dekompozycja STL”) |
| Baseline’y | Naive y[t-28], MA7, SES, Croston/SBA (`baselines.py`, `forecasting_engine.py`) |
| ≥ 2 modele ML strojone | RandomForest, XGBoost, LightGBM; Optuna TPE; metryka strojenia WAPE |
| Strata dla sprzedaży | Tweedie (`reg:tweedie`, `tweedie`) z strojoną mocą wariancji; RF: kryterium Poissona |
| Walidacja | `PanelTimeSeriesSplit` 5 foldów rozszerzających się po 28 kroków; test = ostatnie 28 dni (out-of-sample) |
| Metryki | MAE, RMSE, MAPE, WAPE, sMAPE, Bias, odchylenie Tweedie; poziom jednostkowy i kategorie/sklepy/suma (`hierarchy.py`) |
| Istotność cech, ablacja, Diebold-Mariano | zakładki „Istotność cech”, „Ablacja cech”, „Ranking modeli i test DM” |
| Bullwhip / zapasy | `inventory.py` — polityka order-up-to, BWE, zapas bezpieczeństwa |
| LPT, Amdahl, T(p)/S(p)/E(p), p ∈ {1,2,4,6,12} | `parallel.py` + benchmark w silniku; zakładka „Skalowalność” |
| Limit RAM M_max | `ResourceMonitor`, kontrola po etapach, automatyczne ograniczanie liczby szeregów gdy szacunek > 60% limitu |
| T ≤ T_max | pole „T_max” w UI; `feasibility` w wyniku i raporcie |
| Retrening / aktualizacja | `persistence.py` (joblib + hiperparametry), przycisk „Retrenuj”, `tools/retrain.py` |
| Eksport CSV, raporty | `exporting.py` (CSV), `ui/report_export.py` (PNG + HTML) |
| Profilowanie | czasy etapów zawsze; cProfile opcjonalnie |

## Zachowane optymalizacje RAM / szybkości
Próbkowanie szeregów świadome struktury (przed `melt` dla M5, warstwowe po kategorii), kompresja typów,
cechy `float32`, wektoryzowane operacje grupowe (cumsum zamiast `groupby.apply`), budowa cech porcjami z
pulą wątków LPT, bloki train/val/test jako widoki (bez kopii), strojenie na próbie wierszy
(`tuning_max_rows`), `tree_method="hist"`.

## Uwagi / ograniczenia
- Random Forest w scikit-learn nie ma funkcji straty Tweedie — używane jest kryterium Poissona (z awaryjnym
  przejściem na MSE, gdy dane tego nie dopuszczają).
- SARIMAX jest liczony per szereg (równolegle w procesach, liczba = „Wątki"), nadal najwolniejszy etap przy wielu szeregach — można go odznaczyć lub skrócić okno estymacji (`sarimax_fit_window`).
- Benchmark mierzy zawsze p ∈ {1,2,4,6,12}; dla p większego niż liczba rdzeni wynik jest oznaczony jako przeciążenie CPU.
- Testy automatyczne obejmują potok, moduły analityczne i eksport; interfejs graficzny został sprawdzony
  kompilacją i testem formatowania raportów, ale nie uruchomiony interaktywnie (środowisko testowe bez Tk).
