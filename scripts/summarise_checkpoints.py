"""Pool the photo-checkpoint errors of several sectors and summarise them by method and coast type.

Usage:
    python scripts/summarise_checkpoints.py --sectors bari foggia bat brindisi lecce taranto --tag _pooled
Output:
    outputs/evaluation/apulia_checkpoints{tag}_by_coast_type.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEEP = {"canny_otsu": "Canny-Otsu", "U-Net pooled": "U-Net (pooled)", "DeepLabV3+ pooled": "DeepLabV3+ (pooled)",
        "ndwi_otsu": "NDWI-Otsu"}


def stats(e: pd.Series) -> pd.Series:
    a = e.dropna().abs()
    return pd.Series({"points": int(e.notna().sum()), "no_crossing": int(e.isna().sum()),
                      "median_error_m": e.median(), "mae_m": a.mean(), "sd_m": e.std(),
                      "within_30m_pct": 100 * (a <= 30).mean(), "within_60m_pct": 100 * (a <= 60).mean()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sectors", nargs="+", required=True)
    parser.add_argument("--tag", default="_pooled")
    parser.add_argument("--year", default="2018")
    args = parser.parse_args()
    frames = []
    for s in args.sectors:
        df = pd.read_csv(ROOT / "outputs" / "evaluation" / f"{s}_checkpoints_{args.year}{args.tag}_errors.csv")
        frames.append(df.assign(sector=s))
    errors = pd.concat(frames)
    errors = errors[errors["method"].isin(KEEP)].assign(method=lambda d: d["method"].map(KEEP))
    errors["group"] = errors["coast_type"].replace({"river": "artificial", "unknown": "artificial"})
    by_type = errors.groupby(["group", "method"])["error_m"].apply(stats).unstack().round(1)
    overall = errors.groupby("method")["error_m"].apply(stats).unstack().round(1)
    overall.index = pd.MultiIndex.from_product([["all"], overall.index], names=["group", "method"])
    table = pd.concat([by_type, overall])
    table.to_csv(ROOT / "outputs" / "evaluation" / f"apulia_checkpoints{args.tag}_by_coast_type.csv")
    with pd.option_context("display.width", 200):
        print(table.to_string())
    print("\ncheckpoints per coast type:", errors.drop_duplicates(["sector", "checkpoint"])["group"].value_counts().to_dict())


if __name__ == "__main__":
    main()
