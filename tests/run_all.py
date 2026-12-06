"""Uruchamia wszystkie testy automatyczne z katalogu tests/ i zapisuje zestawienie
(zakres, liczba przypadków, wynik, czas) do tests/WYNIKI_TESTOW.md oraz .csv.

Użycie:  python tests/run_all.py            (szybki zestaw)
         python tests/run_all.py --full    (dodatkowo test end-to-end, kilka minut)
"""
import csv
import os
import re
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, "tests")

# (plik, zakres, powiązane wymaganie)
SUITE = [
    ("test_dm_holm.py", "Test Diebolda–Mariano (HLN), korekta Holma, rodziny porównań (15+3 pary), werdykty", "FR-07"),
    ("test_dm_null.py", "Rozmiar testu DM przy H0 (symulacja rolling-origin, odsetek odrzuceń ≤ 6,5% przy α=5%)", "FR-07, NFR-05"),
    ("test_reconciliation.py", "Uzgadnianie hierarchii: OLS/WLS (przykłady ręczne), spójność, nieujemność, ewaluacja", "FR-09"),
    ("test_safety_stock.py", "Zapas bezpieczeństwa: kwantyl empiryczny vs rozkład normalny dla popytu przerywanego", "FR-10"),
    ("test_no_leakage.py", "Brak wycieku danych: zmiana celu w oknie testowym nie zmienia cech", "FR-04, NFR-04"),
]
FULL = [("test_e2e.py", "End-to-end: M5-like i Rossmann-like, wszystkie modele, retrening, eksport CSV", "FR-01..FR-12")]


def run_file(fname):
    path = os.path.join(T, fname)
    src = open(path, encoding="utf-8").read()
    has_pytest = re.search(r"^def test_", src, re.M) is not None
    t0 = time.time()
    if has_pytest:
        p = subprocess.run([sys.executable, "-m", "pytest", path, "-q", "-p", "no:cacheprovider"],
                           capture_output=True, text=True, cwd=ROOT)
        m = re.search(r"(\d+) passed", p.stdout)
        n = int(m.group(1)) if m else 0
    else:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, cwd=ROOT)
        n = 1
    ok = p.returncode == 0
    return n, ok, time.time() - t0, (p.stdout + p.stderr)[-400:]


def main():
    suite = SUITE + (FULL if "--full" in sys.argv else [])
    rows = []
    for fname, scope, req in suite:
        n, ok, dt, tail = run_file(fname)
        rows.append((fname, scope, req, n, "ZALICZONY" if ok else "NIEZALICZONY", round(dt, 1)))
        print(f"{fname:28s} {'OK ' if ok else 'FAIL'} {dt:6.1f}s")
        if not ok:
            print(tail)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(os.path.join(T, "WYNIKI_TESTOW.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["plik", "zakres", "wymaganie", "przypadki", "wynik", "czas_s"])
        w.writerows(rows)
    with open(os.path.join(T, "WYNIKI_TESTOW.md"), "w", encoding="utf-8") as f:
        f.write(f"# Zestawienie testów automatycznych ({stamp})\n\n")
        f.write("| Plik | Zakres | Wymaganie | Przypadki | Wynik | Czas [s] |\n|---|---|---|---|---|---|\n")
        for r in rows:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")
        f.write(f"\nŁącznie: {sum(r[3] for r in rows)} przypadków, "
                f"{sum(r[4] == 'ZALICZONY' for r in rows)}/{len(rows)} zestawów zaliczonych.\n")
    sys.exit(0 if all(r[4] == "ZALICZONY" for r in rows) else 1)


if __name__ == "__main__":
    main()