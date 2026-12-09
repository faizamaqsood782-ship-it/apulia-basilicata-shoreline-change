"""Compute DSAS rate statistics from the transects and intersections stored in a DSAS 6.2 project.

DSAS 6.2.104 stops ("IPY: There is something wrong with the dates") at the first transect where
every shoreline crosses at exactly the same distance, which is common for shorelines traced along
30 m pixel edges. DSAS still writes all transects and intersections to its project GeoPackage.
This script copies that project, reads DSAS's own transects and seaward intersections, and applies
the DSAS formulas (scripts/transect_analysis.py:rates, checked to match DSAS to 5 decimals on the
transects DSAS did complete). Transects where nothing moved get rate 0 and an undefined R2.

Usage:
    python scripts/dsas_rates_from_project.py --config config/bari.yaml

Outputs (outputs/dsas/):
    {stem}_dsas_project_snapshot.gpkg     copy of the DSAS project used
    {stem}_dsas_rates.gpkg / .csv         one row per DSAS transect, DSAS field names
    {stem}_dsas_rates_by_municipality.csv
    {stem}_dsas_check.csv                 our values vs DSAS's for the transects DSAS completed
"""
from __future__ import annotations

import argparse
import re
import shutil
import sqlite3
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import Point

from transect_analysis import rates, trend_class

ROOT = Path(__file__).resolve().parents[1]
DSAS_FIELDS = ["LRR", "LR2", "LCI", "LSE", "WLR", "WR2", "WCI", "WSE", "EPR", "EPRUNC", "NSM", "SCE"]


def latest_table(cur, prefix: str) -> str:
    names = [r[0] for r in cur.execute("select name from sqlite_master where type='table'")]
    stamped = sorted(n for n in names if re.fullmatch(re.escape(prefix) + r"_\d{8}_\d{6}", n))
    if not stamped:
        raise RuntimeError(f"No table named {prefix}_YYYYMMDD_HHMMSS in the DSAS project")
    return stamped[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, d_cfg, crs = args.config.stem, config["dsas"], config["study"]["crs"]
    out_dir = ROOT / "outputs" / "dsas"
    snapshot = out_dir / f"{stem}_dsas_project_snapshot.gpkg"
    shutil.copy2(Path(d_cfg["project_path"]), snapshot)

    transect_layer = d_cfg["transect_layer"]
    transects = gpd.read_file(snapshot, layer=transect_layer)
    con = sqlite3.connect(snapshot)
    cur = con.cursor()
    intersect_table = latest_table(cur, f"{transect_layer}_intersect")
    rates_table = latest_table(cur, f"{transect_layer}_rates")
    crossings = pd.read_sql(f'select TransOrder, ShoreDate, DecimalYr, Distance, IntersectX, IntersectY, Uncy '
                            f'from "{intersect_table}"', con)
    all_hits = pd.read_sql(f'select TransOrder, ShoreDate from "{transect_layer}_intersect_tmp"', con) \
        if cur.execute("select 1 from sqlite_master where name=?", (f"{transect_layer}_intersect_tmp",)).fetchone() else None
    dsas_rates = pd.read_sql(f'select TransOrder, ShrCount, {", ".join(DSAS_FIELDS)} from "{rates_table}"', con)
    con.close()

    multi = set()
    if all_hits is not None:
        counts = all_hits.groupby(["TransOrder", "ShoreDate"]).size()
        multi = set(counts[counts > 1].index.get_level_values(0))

    study = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    municipalities = gpd.read_file(study, layer="municipalities")
    rows = []
    for order, group in crossings.groupby("TransOrder"):
        group = group.sort_values("DecimalYr")
        row = {"TransOrder": int(order), "ShrCount": len(group)}
        if len(group) >= d_cfg.get("shoreline_threshold", 2):
            r = rates(group["DecimalYr"].to_numpy(float), group["Distance"].to_numpy(float),
                      group["Uncy"].to_numpy(float), d_cfg["confidence"])
            row.update({k: r[k] for k in ("LRR", "LR2", "LCI", "LSE", "WLR", "WR2", "WCI", "WSE",
                                          "EPR", "NSM", "SCE", "first_year", "last_year")})
            row["EPRUNC"] = r["ECI"]
        centre = Point(group["IntersectX"].mean(), group["IntersectY"].mean())
        row["municipality"] = municipalities.iloc[municipalities.distance(centre).argmin()]["COMUNE"]
        row["flag_structure"] = int(order) in multi
        row["all_identical"] = bool(group["Distance"].nunique() == 1)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["LRR_class"] = [trend_class(r, c) for r, c in zip(table["LRR"], table["LCI"])]
    table["EPR_class"] = [trend_class(r, c) for r, c in zip(table["EPR"], table["EPRUNC"])]

    merged = transects.merge(table, on="TransOrder", how="left")
    target = out_dir / f"{stem}_dsas_rates.gpkg"
    target.unlink(missing_ok=True)
    gpd.GeoDataFrame(merged, geometry="geometry", crs=crs).to_file(target, layer="rates", driver="GPKG")
    merged.drop(columns="geometry").to_csv(out_dir / f"{stem}_dsas_rates.csv", index=False)

    done = dsas_rates.dropna(subset=["LRR"]).merge(table, on="TransOrder", suffixes=("_dsas", "_ours"))
    check = pd.DataFrame([{"TransOrder": r["TransOrder"], "field": f,
                           "dsas": r[f"{f}_dsas"], "ours": r[f"{f}_ours"]} for _, r in done.iterrows() for f in DSAS_FIELDS])
    check["abs_diff"] = (check["dsas"] - check["ours"]).abs()
    check.to_csv(out_dir / f"{stem}_dsas_check.csv", index=False)

    usable = table[(table["ShrCount"] >= 3) & ~table["flag_structure"]]
    summary = usable.groupby("municipality").agg(
        transects=("TransOrder", "size"), mean_LRR=("LRR", "mean"), median_LRR=("LRR", "median"),
        mean_NSM=("NSM", "mean"), min_LRR=("LRR", "min"), max_LRR=("LRR", "max"),
        identical_all_years=("all_identical", "sum"),
        pct_erosion=("LRR_class", lambda c: 100 * (c == "erosion").mean()),
        pct_accretion=("LRR_class", lambda c: 100 * (c == "accretion").mean()),
        pct_no_change=("LRR_class", lambda c: 100 * (c == "no significant change").mean())).round(2)
    total = usable.agg(transects=("TransOrder", "size"), mean_LRR=("LRR", "mean"), median_LRR=("LRR", "median"),
                       mean_NSM=("NSM", "mean"), min_LRR=("LRR", "min"), max_LRR=("LRR", "max"))
    summary.loc["All"] = [len(usable), usable["LRR"].mean(), usable["LRR"].median(), usable["NSM"].mean(),
                          usable["LRR"].min(), usable["LRR"].max(), int(usable["all_identical"].sum()),
                          100 * (usable["LRR_class"] == "erosion").mean(),
                          100 * (usable["LRR_class"] == "accretion").mean(),
                          100 * (usable["LRR_class"] == "no significant change").mean()]
    summary = summary.round(2)
    summary.to_csv(out_dir / f"{stem}_dsas_rates_by_municipality.csv")

    print(f"DSAS tables: {intersect_table}, {rates_table}")
    print(f"{len(table)} transects; {len(crossings)} intersections; {int(table['all_identical'].sum())} transects with "
          f"identical positions in every year; {int(table['flag_structure'].sum())} cross a structure or cove")
    print(f"Check vs DSAS on {done['TransOrder'].nunique()} completed transects: max difference {check['abs_diff'].max():.2e}")
    print(usable["LRR_class"].value_counts().to_string())
    print(summary.to_string())


if __name__ == "__main__":
    main()
