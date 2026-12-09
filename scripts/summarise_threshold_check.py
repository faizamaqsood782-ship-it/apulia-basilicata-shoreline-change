"""Summarise the threshold robustness check (check_local_threshold.py) by municipality and sector.

For each transect, the main rate is the `sector` variant (the method used for the results). A trend is
called robust when the main variant classes it as significant erosion (accretion) and the rate has the
same sign in every variant. Per municipality and sector the table gives the main mean rate, the range
of the mean rate across variants, and the shares of robust erosion and accretion.

Usage:
    python scripts/summarise_threshold_check.py --sectors foggia bat bari brindisi lecce taranto metaponto
Output:
    outputs/regional/threshold_sensitivity_by_municipality.csv
    outputs/regional/threshold_sensitivity_by_sector.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SERIES = {"sentinel2": "Sentinel-2 2016-2024", "landsat_1990_2009": "Landsat 5/7 1990-2009"}
NAMES = {"foggia": "Foggia", "bat": "BAT", "bari": "Bari", "brindisi": "Brindisi", "lecce": "Lecce",
         "taranto": "Taranto", "metaponto": "Matera (Ionian Basilicata)"}


def with_official_main(table: pd.DataFrame, stem: str, series: str) -> pd.DataFrame:
    """Replace the re-extracted `sector` variant by the official rates of the main pipeline.

    The check re-extracts the main shorelines; on a few transects (Foggia and Metaponto Sentinel-2) the
    re-extraction differs slightly from the shorelines behind outputs/dsas/*_rates.gpkg. Using the official
    rates keeps the main values identical to every other table, figure and map."""
    import geopandas as gpd
    official = gpd.read_file(ROOT / "outputs" / "dsas" / f"{stem}_{series}_rates.gpkg", layer="rates")
    official = official[(official["ShrCount"] >= 3) & ~official["flag_structure"].astype(bool)]
    main = pd.DataFrame({"variant": "sector", "TransOrder": official["TransOrder"].astype(int),
                         "municipality": official["municipality"], "LRR": official["LRR"],
                         "class": official["LRR_class"]})
    return pd.concat([table[table["variant"] != "sector"], main], ignore_index=True)


def robust_classes(table: pd.DataFrame) -> pd.DataFrame:
    """One row per transect: main LRR and class, min/max LRR over variants, robust class."""
    wide = table.pivot_table(index=["TransOrder", "municipality"], columns="variant", values="LRR").reset_index()
    main = table[table["variant"] == "sector"].set_index("TransOrder")
    variants = [c for c in wide.columns if c not in ("TransOrder", "municipality")]
    wide = wide[wide["TransOrder"].isin(main.index)].copy()
    wide["LRR_main"] = wide["TransOrder"].map(main["LRR"])
    wide["class_main"] = wide["TransOrder"].map(main["class"])
    lrr = wide[variants]
    complete = lrr.notna().all(axis=1)
    wide["LRR_min"], wide["LRR_max"] = lrr.min(axis=1), lrr.max(axis=1)
    all_neg, all_pos = complete & (lrr < 0).all(axis=1), complete & (lrr > 0).all(axis=1)
    wide["robust"] = "not robust"
    wide.loc[(wide["class_main"] == "erosion") & all_neg, "robust"] = "erosion"
    wide.loc[(wide["class_main"] == "accretion") & all_pos, "robust"] = "accretion"
    wide.loc[~wide["class_main"].isin(["erosion", "accretion"]), "robust"] = "no significant change"
    return wide, variants


def block(df: pd.DataFrame, table: pd.DataFrame, variants: list[str]) -> dict:
    sub = table[table["TransOrder"].isin(df["TransOrder"])]
    means = sub.groupby("variant")["LRR"].mean().reindex(variants)
    return {"transects": len(df), "mean_LRR_main": df["LRR_main"].mean(), "median_LRR_main": df["LRR_main"].median(),
            "mean_LRR_min_variant": means.min(), "mean_LRR_max_variant": means.max(),
            "pct_erosion_main": 100 * (df["class_main"] == "erosion").mean(),
            "pct_erosion_robust": 100 * (df["robust"] == "erosion").mean(),
            "pct_accretion_main": 100 * (df["class_main"] == "accretion").mean(),
            "pct_accretion_robust": 100 * (df["robust"] == "accretion").mean()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sectors", nargs="+", required=True)
    args = parser.parse_args()
    by_muni, by_sector = [], []
    for series, label in SERIES.items():
        for s in args.sectors:
            path = ROOT / "outputs" / "evaluation" / f"{s}_{series}_all_threshold_rates.csv"
            if not path.exists():
                print("missing", path.name)
                continue
            table = with_official_main(pd.read_csv(path), s, series)
            wide, variants = robust_classes(table)
            wide.to_csv(ROOT / "outputs" / "evaluation" / f"{s}_{series}_robust_classes.csv", index=False)
            by_sector.append({"series": label, "sector": NAMES.get(s, s), **block(wide, table, variants)})
            for m, g in wide.groupby("municipality"):
                by_muni.append({"series": label, "sector": NAMES.get(s, s), "municipality": m,
                                **block(g, table, variants)})
    out = ROOT / "outputs" / "regional"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(by_muni).round(2).to_csv(out / "threshold_sensitivity_by_municipality.csv", index=False)
    sectors = pd.DataFrame(by_sector).round(2)
    sectors.to_csv(out / "threshold_sensitivity_by_sector.csv", index=False)
    with pd.option_context("display.width", 200):
        print(sectors.to_string(index=False))


if __name__ == "__main__":
    main()
