# Zestawienie testów automatycznych (2026-11-28 23:53)

| Plik | Zakres | Wymaganie | Przypadki | Wynik | Czas [s] |
|---|---|---|---|---|---|
| test_dm_holm.py | Test Diebolda–Mariano (HLN), korekta Holma, rodziny porównań (15+3 pary), werdykty | FR-07 | 1 | ZALICZONY | 2.3 |
| test_dm_null.py | Rozmiar testu DM przy H0 (symulacja rolling-origin, odsetek odrzuceń ≤ 6,5% przy α=5%) | FR-07, NFR-05 | 1 | ZALICZONY | 3.8 |
| test_reconciliation.py | Uzgadnianie hierarchii: OLS/WLS (przykłady ręczne), spójność, nieujemność, ewaluacja | FR-09 | 6 | ZALICZONY | 2.9 |
| test_safety_stock.py | Zapas bezpieczeństwa: kwantyl empiryczny vs rozkład normalny dla popytu przerywanego | FR-10 | 1 | ZALICZONY | 2.4 |
| test_no_leakage.py | Brak wycieku danych: zmiana celu w oknie testowym nie zmienia cech | FR-04, NFR-04 | 1 | ZALICZONY | 4.8 |

Łącznie: 10 przypadków, 5/5 zestawów zaliczonych.
