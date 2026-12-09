"""Build municipalities, reference coastline and processing extent for a study area.

Usage:
    python scripts/build_study_area.py --config config/bari.yaml
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_DIR = ROOT / "data" / "raw" / "boundaries" / "istat_2026"
MIN_COAST_M = 100.0
GRID_M = 30


def snapped_extent(bounds: tuple[float, float, float, float], buffer_m: float) -> tuple[float, ...]:
    west, south, east, north = bounds
    return (math.floor((west - buffer_m) / GRID_M) * GRID_M,
            math.floor((south - buffer_m) / GRID_M) * GRID_M,
            math.ceil((east + buffer_m) / GRID_M) * GRID_M,
            math.ceil((north + buffer_m) / GRID_M) * GRID_M)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    study = config["study"]
    crs = study["crs"]

    paths = [p for p in BOUNDARY_DIR.rglob("Com*.shp")]
    if len(paths) != 1:
        raise RuntimeError(f"Expected one municipal shapefile, found {len(paths)}.")
    italy = gpd.read_file(paths[0]).to_crs(crs)
    italy["geometry"] = italy.geometry.make_valid()

    national_edge = italy.geometry.union_all().boundary
    unit = italy[italy["COD_UTS"].astype(int) == study["metropolitan_or_province_code"]].copy()
    unit["coast_geom"] = unit.geometry.boundary.intersection(national_edge)
    unit["coast_km"] = unit["coast_geom"].length / 1000
    coastal = unit[unit["coast_km"] * 1000 > MIN_COAST_M].copy()

    coastal = coastal[~coastal["COMUNE"].isin(study.get("exclude_municipalities", []))]
    found = set(coastal["COMUNE"])
    if study["municipalities"] != "all":
        expected = set(study["municipalities"])
        if expected != found:
            raise RuntimeError(f"Municipality mismatch. Missing: {sorted(expected - found)}; "
                               f"extra: {sorted(found - expected)}")

    municipalities = coastal[["PRO_COM", "COMUNE", "coast_km", "geometry"]].sort_values(
        "coast_km", ascending=False)
    coastline = gpd.GeoDataFrame(
        coastal[["PRO_COM", "COMUNE", "coast_km"]], geometry=coastal["coast_geom"], crs=crs)
    extent = snapped_extent(tuple(coastline.total_bounds), study["processing_buffer_m"])
    extent_gdf = gpd.GeoDataFrame(
        {"name": [study["name"]], "width_px": [int((extent[2] - extent[0]) / GRID_M)],
         "height_px": [int((extent[3] - extent[1]) / GRID_M)]},
        geometry=[box(*extent)], crs=crs)

    out = ROOT / "data" / "processed" / "study_area" / f"{args.config.stem}_study_area.gpkg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    municipalities.to_file(out, layer="municipalities", driver="GPKG")
    coastline.to_file(out, layer="reference_coastline", driver="GPKG")
    extent_gdf.to_file(out, layer="processing_extent", driver="GPKG")

    figure_path = ROOT / "outputs" / "figures" / f"{args.config.stem}_study_area.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 7), dpi=150)
    context = unit.cx[extent[0]:extent[2], extent[1]:extent[3]]
    context.plot(ax=ax, color="#eeeeee", edgecolor="#bbbbbb", linewidth=0.4)
    municipalities.plot(ax=ax, column="COMUNE", cmap="Set2", edgecolor="#555555", linewidth=0.6, alpha=0.9)
    coastline.plot(ax=ax, color="#b00020", linewidth=1.2)
    extent_gdf.boundary.plot(ax=ax, color="#1f4e79", linestyle="--", linewidth=1)
    for _, row in municipalities.iterrows():
        point = row.geometry.representative_point()
        ax.annotate(row["COMUNE"], (point.x, point.y), ha="center", fontsize=8)
    ax.set_title(f"{study['name']}: coastal municipalities and processing extent")
    ax.set_xlabel(f"Easting (m, {crs})")
    ax.set_ylabel(f"Northing (m, {crs})")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(figure_path)

    report = pd.DataFrame(municipalities.drop(columns="geometry"))
    print(report.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    total = report["coast_km"].sum()
    print(f"Total generalized coastline: {total:.1f} km (about {total * 10:.0f} transects at 100 m)")
    print(f"Other municipalities in unit: {len(unit) - len(coastal)}")
    print(f"Processing extent: {extent_gdf.width_px[0]} x {extent_gdf.height_px[0]} pixels at {GRID_M} m")
    print(f"Saved {out.name} and {figure_path.name}")


if __name__ == "__main__":
    main()
