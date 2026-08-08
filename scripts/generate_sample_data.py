"""Generate the simulated house dataset the pipeline expects.

The real dataset is not committed (see .gitignore), so this script produces a
reproducible stand-in at data/raw/simulated_house_data.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd

OUTPUT_PATH = "data/raw/simulated_house_data.csv"
NEIGHBORHOODS = ["A", "B", "C", "D", "E"]
HEATING_TYPES = ["Electric", "Gas", "Oil"]
NEIGHBORHOOD_PREMIUM = {"A": 0, "B": 15_000, "C": 30_000, "D": 55_000, "E": 90_000}


def generate(n_rows=1500, seed=42):
    rng = np.random.default_rng(seed)

    lot_area = rng.integers(3_000, 20_000, n_rows)
    gr_liv_area = rng.integers(700, 4_000, n_rows)
    bedrooms = rng.integers(1, 6, n_rows)
    bathrooms = rng.integers(1, 4, n_rows)
    year_built = rng.integers(1950, 2021, n_rows)
    garage_area = rng.integers(0, 900, n_rows)
    pool_area = np.where(rng.random(n_rows) < 0.08, rng.integers(200, 700, n_rows), 0)
    overall_qual = rng.integers(1, 11, n_rows)
    overall_cond = rng.integers(1, 11, n_rows)
    fireplaces = rng.integers(0, 4, n_rows)
    neighborhood = rng.choice(NEIGHBORHOODS, n_rows)
    heating = rng.choice(HEATING_TYPES, n_rows)

    premium = np.array([NEIGHBORHOOD_PREMIUM[n] for n in neighborhood])
    sale_price = (
        30_000
        + 55 * gr_liv_area
        + 3 * lot_area
        + 6_000 * bedrooms
        + 9_000 * bathrooms
        + 40 * garage_area
        + 25 * pool_area
        + 12_000 * overall_qual
        + 3_000 * overall_cond
        + 5_000 * fireplaces
        + 400 * (year_built - 1950)
        + premium
        + rng.normal(0, 20_000, n_rows)
    ).round(0)

    return pd.DataFrame(
        {
            "LotArea": lot_area,
            "GrLivArea": gr_liv_area,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "YearBuilt": year_built,
            "GarageArea": garage_area,
            "PoolArea": pool_area,
            "OverallQual": overall_qual,
            "OverallCond": overall_cond,
            "Fireplaces": fireplaces,
            "Neighborhood": neighborhood,
            "Heating": heating,
            "SalePrice": sale_price.clip(min=35_000),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=OUTPUT_PATH)
    args = parser.parse_args()

    df = generate(n_rows=args.rows, seed=args.seed)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
