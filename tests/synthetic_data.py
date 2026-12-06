"""Generatory syntetycznych zbiorów w formatach Walmart M5 i Rossmann (do testów end-to-end)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd


def make_m5_like(out_dir: str, n_items: int = 12, n_stores: int = 3, n_days: int = 400, seed: int = 0) -> list:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2014-01-01", periods=n_days, freq="D")
    cal = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": (dates.year - 2000) * 100 + dates.isocalendar().week.to_numpy(),
            "d": [f"d_{i + 1}" for i in range(n_days)],
            "event_name_1": np.where(rng.random(n_days) < 0.03, "Event", None),
            "snap_CA": rng.integers(0, 2, n_days),
            "snap_TX": rng.integers(0, 2, n_days),
            "snap_WI": rng.integers(0, 2, n_days),
        }
    )
    stores = [("CA_1", "CA"), ("TX_1", "TX"), ("WI_1", "WI")][:n_stores]
    rows, price_rows = [], []
    dow = dates.dayofweek.to_numpy()
    for i in range(n_items):
        cat = ["FOODS", "HOBBIES", "HOUSEHOLD"][i % 3]
        item = f"{cat}_1_{i:03d}"
        for st, state in stores:
            base = rng.gamma(1.5, 1.2)
            seas = 1 + 0.4 * np.sin(2 * np.pi * dow / 7) + 0.2 * np.sin(2 * np.pi * np.arange(n_days) / 365)
            lam = np.maximum(0.05, base * seas) * (rng.random(n_days) > 0.15)
            sales = rng.poisson(lam)
            if rng.random() < 0.5:
                sales[rng.integers(30, n_days - 40)] += 60  # odstająca
            rec = {"id": f"{item}_{st}_validation", "item_id": item, "dept_id": f"{cat}_1", "cat_id": cat,
                   "store_id": st, "state_id": state}
            rec.update({f"d_{k + 1}": int(v) for k, v in enumerate(sales)})
            rows.append(rec)
            for wk in sorted(cal["wm_yr_wk"].unique()):
                price_rows.append((st, item, int(wk), round(float(rng.uniform(1, 9)), 2)))
    paths = []
    for name, df in (
        ("sales_train_validation.csv", pd.DataFrame(rows)),
        ("calendar.csv", cal),
        ("sell_prices.csv", pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])),
    ):
        p = os.path.join(out_dir, name)
        df.to_csv(p, index=False)
        paths.append(p)
    return paths


def make_rossmann_like(out_dir: str, n_stores: int = 10, n_days: int = 365, seed: int = 1) -> list:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2014-01-01", periods=n_days, freq="D")
    rows = []
    for s in range(1, n_stores + 1):
        base = rng.uniform(3000, 9000)
        for d in dates:
            openf = 0 if d.dayofweek == 6 else 1
            promo = int(rng.random() < 0.3)
            sales = openf * base * (1 + 0.15 * promo + 0.1 * np.sin(d.dayofweek)) * rng.uniform(0.85, 1.15)
            rows.append((s, d.dayofweek + 1, d.strftime("%Y-%m-%d"), round(sales, 1), openf, promo,
                         "0" if rng.random() > 0.02 else "a", int(rng.random() < 0.1)))
    train = pd.DataFrame(rows, columns=["Store", "DayOfWeek", "Date", "Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday"])
    store = pd.DataFrame({"Store": range(1, n_stores + 1), "StoreType": rng.choice(list("abcd"), n_stores),
                          "Assortment": rng.choice(list("abc"), n_stores), "CompetitionDistance": rng.uniform(100, 5000, n_stores)})
    p1, p2 = os.path.join(out_dir, "train.csv"), os.path.join(out_dir, "store.csv")
    train.to_csv(p1, index=False)
    store.to_csv(p2, index=False)
    return [p1, p2]
