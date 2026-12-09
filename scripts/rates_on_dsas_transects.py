"""Compute DSAS statistics for any shoreline set on the transects cast by DSAS.

Uses the transect geometry from the DSAS project snapshot and the seaward intersection (closest to
the offshore baseline), as DSAS does; on Landsat shorelines this reproduces DSAS's own intersection
distances to within millimetres. Formulas: scripts/transect_analysis.py:rates (checked against DSAS).

Usage:
    python scripts/rates_on_dsas_transects.py --config config/bari.yaml \
        --shorelines outputs/shorelines/bari_shorelines_sentinel2.gpkg --tag sentinel2

Outputs (outputs/dsas/): {stem}_{tag}_rates.gpkg / .csv, {stem}_{tag}_rates_by_municipality.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import Point

from transect_analysis import decimal_year, intersections, rates, trend_class

ROOT = Path(__file__).resolve().parents[1]


def drop_position_outliers(dist: dict, limit_m: float) -> int:
    """Remove, in place, positions further than limit_m from the transect's median position.

    A jump of hundreds of metres in one year that the other years do not share is an extraction
    error (e.g. a shallow-water patch taken for land), not shoreline change."""
    if len(dist) < 3:
        return 0
    median = float(np.median(list(dist.values())))
    bad = [k for k, v in dist.items() if abs(v - median) > limit_m]
    for k in bad:
        del dist[k]
    return len(bad)


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    usable = table[(table["ShrCount"] >= 3) & ~table["flag_structure"]]
    def block(df):
        return pd.Series({
            "transects": len(df), "mean_LRR": df["LRR"].mean(), "median_LRR": df["LRR"].median(),
            "mean_NSM": df["NSM"].mean(), "min_LRR": df["LRR"].min(), "max_LRR": df["LRR"].max(),
            "pct_erosion": 100 * (df["LRR_class"] == "erosion").mean(),
            "pct_accretion": 100 * (df["LRR_class"] == "accretion").mean(),
            "pct_no_change": 100 * (df["LRR_class"] == "no significant change").mean()})
    out = usable.groupby("municipality").apply(block)
    out.loc["All"] = block(usable)
    return out.round(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    parser.add_argument("--shorelines", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--years", type=int, nargs=2, metavar=("FROM", "TO"), help="only shorelines in this year range")
    parser.add_argument("--transects", type=Path,
                        help="transects cast in Python (transect_analysis.py output) instead of a DSAS project")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, d_cfg, crs = args.config.stem, config["dsas"], config["study"]["crs"]
    if args.transects:
        transects = gpd.read_file(ROOT / args.transects, layer="transects").rename(columns={"TransectID": "TransOrder"})
    else:
        transects = gpd.read_file(ROOT / "outputs" / "dsas" / f"{stem}_dsas_project_snapshot.gpkg",
                                  layer=d_cfg["transect_layer"])
    shorelines = gpd.read_file(ROOT / args.shorelines, layer="shorelines").sort_values("year")
    if args.years:
        shorelines = shorelines[shorelines["year"].between(*args.years)]
    years = np.array([decimal_year(d) for d in shorelines["date"]])
    uncert = shorelines["uncert_m"].to_numpy(float)
    municipalities = gpd.read_file(ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg",
                                   layer="municipalities")

    outlier_m = d_cfg.get("position_outlier_m", 300.0)
    rows, dropped_total = [], 0
    for _, t in transects.iterrows():
        dist, multi, pts = {}, False, []
        for k, geom in enumerate(shorelines.geometry):
            hits = intersections(t.geometry, geom)
            if hits:
                dist[k] = -hits[0]                       # DSAS sign: negative = landward of offshore baseline
                multi |= len(hits) > 1
                pts.append(t.geometry.interpolate(hits[0]))
        dropped = drop_position_outliers(dist, outlier_m)
        dropped_total += dropped
        row = {"TransOrder": int(t["TransOrder"]), "ShrCount": len(dist), "flag_structure": multi,
               "dropped_outliers": dropped}
        if len(dist) >= d_cfg.get("shoreline_threshold", 2):
            ks = np.array(sorted(dist))
            r = rates(years[ks], np.array([dist[k] for k in ks]), uncert[ks], d_cfg["confidence"])
            row.update({k: r[k] for k in ("LRR", "LR2", "LCI", "LSE", "WLR", "WR2", "WCI", "WSE", "EPR", "NSM", "SCE",
                                          "first_year", "last_year")})
            row["EPRUNC"] = r["ECI"]
            row["all_identical"] = bool(len(set(np.round([dist[k] for k in ks], 6))) == 1)
        centre = Point(np.mean([p.x for p in pts]), np.mean([p.y for p in pts])) if pts else t.geometry.interpolate(0.5, normalized=True)
        row["municipality"] = municipalities.iloc[municipalities.distance(centre).argmin()]["COMUNE"]
        rows.append(row)
    table = pd.DataFrame(rows)
    for col in ("LRR", "LCI", "EPR", "EPRUNC"):
        table[col] = table.get(col, np.nan)
    table["LRR_class"] = [trend_class(r, c) for r, c in zip(table["LRR"], table["LCI"])]
    table["EPR_class"] = [trend_class(r, c) for r, c in zip(table["EPR"], table["EPRUNC"])]

    out_dir = ROOT / "outputs" / "dsas"
    name = f"{stem}_{args.tag}_rates"
    gdf = gpd.GeoDataFrame(transects[["TransOrder", "geometry"]].merge(table, on="TransOrder"), geometry="geometry", crs=crs)
    (out_dir / f"{name}.gpkg").unlink(missing_ok=True)
    gdf.to_file(out_dir / f"{name}.gpkg", layer="rates", driver="GPKG")
    table.to_csv(out_dir / f"{name}.csv", index=False)
    summary = summarise(table)
    summary.to_csv(out_dir / f"{name}_by_municipality.csv")
    usable = table[(table["ShrCount"] >= 3) & ~table["flag_structure"]]
    print(f"{args.tag}: {len(shorelines)} shorelines ({shorelines['year'].min()}-{shorelines['year'].max()}), "
          f"{len(table)} transects, {int(table['flag_structure'].sum())} flagged, {len(usable)} used, "
          f"{dropped_total} positions dropped as outliers (more than {outlier_m:.0f} m from the transect median)")
    print(usable["LRR_class"].value_counts().to_string())
    print("EPR classes:", usable["EPR_class"].value_counts().to_dict())
    print(summary.to_string())


if __name__ == "__main__":
    main()
