"""Regenerate the sample datasets in samples/ (deterministic, seeded)."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "samples"
rng = np.random.default_rng(7)


def sales() -> pd.DataFrame:
    # Daily sales with a weekly cycle, upward trend, duplicates, nulls and messy formatting.
    n = 120
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    region = rng.choice(["North", "South", "East", "West"], n, p=[0.3, 0.25, 0.25, 0.2])
    promo = rng.choice(["yes", "no"], n, p=[0.3, 0.7])
    units = (
        100
        + 0.6 * np.arange(n)
        + 25 * (promo == "yes")
        + 15 * np.sin(np.arange(n) * 2 * np.pi / 7)
        + rng.normal(0, 10, n)
    ).round()
    price = rng.normal(50, 3, n).round(2)
    revenue = (units * price * rng.normal(1, 0.03, n)).round(2)
    satisfaction = np.clip(4.2 + 0.004 * (units - 120) + rng.normal(0, 0.2, n), 1, 5).round(1)
    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "region": region,
            "promotion": promo,
            "units_sold": units.astype(int).astype(str),
            "unit_price": price,
            "revenue": ["$" + f"{v:,.2f}" for v in revenue],
            "customer_satisfaction": satisfaction,
        }
    )
    df.loc[[5, 33, 71], "units_sold"] = "null"
    df.loc[[12, 90], "customer_satisfaction"] = np.nan
    df.loc[[44], "region"] = "N/A"
    return pd.concat([df, df.iloc[[3, 3, 60]]], ignore_index=True)


def housing() -> pd.DataFrame:
    n = 300
    size = rng.normal(140, 40, n).clip(40, 350).round()
    bedrooms = np.clip((size / 45 + rng.normal(0, 0.7, n)).round(), 1, 6).astype(int)
    age = rng.integers(0, 60, n)
    neighborhood = rng.choice(["Downtown", "Suburb", "Rural"], n, p=[0.3, 0.5, 0.2])
    premium = pd.Series(neighborhood).map({"Downtown": 60000, "Suburb": 20000, "Rural": -30000})
    price = (
        50000
        + 1800 * size
        + 8000 * bedrooms
        - 900 * age
        + premium.to_numpy()
        + rng.normal(0, 25000, n)
    ).round(-2)
    df = pd.DataFrame(
        {
            "house_id": np.arange(1, n + 1),
            "size_m2": size,
            "bedrooms": bedrooms,
            "age_years": age,
            "neighborhood": neighborhood,
            "price": price,
        }
    )
    df.loc[rng.choice(n, 8, replace=False), "age_years"] = np.nan
    return df


def churn() -> pd.DataFrame:
    n = 400
    tenure = rng.integers(1, 72, n)
    monthly = rng.normal(70, 25, n).clip(15, 150).round(2)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.5, 0.3, 0.2])
    tickets = rng.poisson(1.5, n)
    logit = (
        -1.0
        - 0.05 * tenure
        + 0.02 * monthly
        + 0.45 * tickets
        + pd.Series(contract)
        .map({"month-to-month": 1.2, "one-year": 0, "two-year": -1.3})
        .to_numpy()
    )
    churned = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:04d}" for i in range(n)],
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "contract": contract,
            "support_tickets": tickets,
            "churned": np.where(churned, "yes", "no"),
        }
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, fn in {"sales": sales, "housing": housing, "churn": churn}.items():
        fn().to_csv(OUT / f"{name}.csv", index=False)
        print("wrote", OUT / f"{name}.csv")
