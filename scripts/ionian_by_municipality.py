"""Ionian Basilicata rates by municipality (main method and threshold variants), compared in the paper with Colonna and Dal Sasso (2026).

Usage:  python scripts/ionian_by_municipality.py"""
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
pd.set_option("display.width", 220)
usable = pd.read_csv(ROOT / "outputs" / "paper" / "usable_transects_long.csv")
U = usable[usable.sector == "Ionian Basilicata"]
for key, label in [("sentinel2", "Sentinel-2 2016-2024"), ("landsat_1990_2009", "Landsat 5/7 1990-2009")]:
    allt = gpd.read_file(ROOT / "outputs" / "dsas" / f"metaponto_{key}_rates.gpkg", layer="rates")
    tot = allt.groupby("municipality").size()
    u = U[U.series == label].set_index("TransOrder")
    r = pd.read_csv(ROOT / "outputs" / "evaluation" / f"metaponto_{key}_robust_classes.csv")
    r = r[r.TransOrder.isin(u.index)]
    vcols = [c for c in r.columns if c.startswith(("eng_", "fixed_"))] + ["LRR_main"]
    rows = []
    for m, g in list(r.groupby("municipality")) + [("ALL", r)]:
        means = g[vcols].mean()
        rows.append({"municipality": m, "all_transects": tot.get(m, tot.sum()) if m != "ALL" else tot.sum(),
                     "usable": len(g), "main": means["LRR_main"], "variant_median": means.median(),
                     "vmin": means.min(), "vmax": means.max()})
    print(f"\n== {label} ==")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
