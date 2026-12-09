"""Prepare DSAS inputs: an offshore baseline and shorelines with date and uncertainty fields.

The baseline is the seaward edge of a buffer around all shorelines and the study coastline,
so it lies at least `baseline_offset_m` seaward of every shoreline, ports included. Its ends
are trimmed where the buffer would wrap round the coastline ends.

Field names follow DSAS conventions (shorelines: DATE_ as MM/DD/YYYY text, UNCERTAINTY in
metres; baseline: ID, Group, OFFshore). Check them against the DSAS 6.2 Quick Start Guide.

Usage:
    python scripts/prepare_dsas_inputs.py --config config/bari.yaml

Outputs (in outputs/dsas/):
    {stem}_dsas_inputs.gpkg (layers baseline, shorelines) and the same as shapefiles
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import yaml
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import linemerge, unary_union

ROOT = Path(__file__).resolve().parents[1]


def main_line(geometry) -> LineString:
    merged = linemerge(geometry) if geometry.geom_type == "MultiLineString" else geometry
    return max(getattr(merged, "geoms", [merged]), key=lambda g: g.length)


def seaward_baselines(shorelines, coastline: LineString, land, offset_m: float, end_margin_m: float,
                      min_length_m: float = 2000.0) -> list[LineString]:
    """Seaward edge of the offset buffer, trimmed to the stretch facing the coastline, as one or more
    segments ordered along the coast.

    Land within half the offset (port breakwaters, islets) cuts the edge into pieces; every piece of
    at least `min_length_m` is kept. Keeping only the longest piece dropped half of the Brindisi coast
    (south of the port)."""
    tolerance = offset_m / 20
    lines = [coastline] + [g for geom in shorelines for g in getattr(geom, "geoms", [geom])]
    envelope = unary_union([line.simplify(tolerance).buffer(offset_m, quad_segs=8) for line in lines])
    ring = max(getattr(envelope, "geoms", [envelope]), key=lambda g: g.area).exterior
    seaward = ring.difference(land.simplify(tolerance).buffer(offset_m / 2, quad_segs=4))
    pieces = []
    for part in getattr(seaward, "geoms", [seaward]):
        coords = [c for c in part.coords
                  if end_margin_m < coastline.project(Point(c)) < coastline.length - end_margin_m]
        if len(coords) >= 2:
            pieces.append(LineString(coords))
    if not pieces:
        raise RuntimeError("Could not build a seaward baseline")
    merged = linemerge(MultiLineString(pieces)) if len(pieces) > 1 else pieces[0]
    segments = [g for g in getattr(merged, "geoms", [merged]) if g.length >= min_length_m]
    if not segments:
        segments = [main_line(merged)]
    oriented = []
    for line in segments:
        start, end = coastline.project(line.interpolate(0)), coastline.project(line.interpolate(line.length))
        oriented.append(line if start < end else LineString(line.coords[::-1]))
    return sorted(oriented, key=lambda g: coastline.project(g.interpolate(0)))


def seaward_baseline(shorelines, coastline: LineString, land, offset_m: float, end_margin_m: float) -> LineString:
    """Seaward edge of the offset buffer, trimmed to the stretch facing the coastline (longest piece only;
    used by the per-image engine on Metaponto, whose baseline is not cut).

    Geometry is simplified first (tolerance well below the offset), which keeps this fast."""
    tolerance = offset_m / 20
    # Buffering the union of many nearly coincident lines is very slow in GEOS, so each line is
    # buffered on its own and the polygons are merged.
    lines = [coastline] + [g for geom in shorelines for g in getattr(geom, "geoms", [geom])]
    envelope = unary_union([line.simplify(tolerance).buffer(offset_m, quad_segs=8) for line in lines])
    ring = max(getattr(envelope, "geoms", [envelope]), key=lambda g: g.area).exterior
    seaward = ring.difference(land.simplify(tolerance).buffer(offset_m / 2, quad_segs=4))
    pieces = []
    for part in getattr(seaward, "geoms", [seaward]):
        coords = [c for c in part.coords
                  if end_margin_m < coastline.project(Point(c)) < coastline.length - end_margin_m]
        if len(coords) >= 2:
            pieces.append(LineString(coords))
    if not pieces:
        raise RuntimeError("Could not build a seaward baseline")
    line = main_line(linemerge(MultiLineString(pieces)) if len(pieces) > 1 else pieces[0])
    start, end = coastline.project(line.interpolate(0)), coastline.project(line.interpolate(line.length))
    return line if start < end else LineString(line.coords[::-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, d_cfg = args.config.stem, config["dsas"]
    crs = config["study"]["crs"]
    shorelines = gpd.read_file(ROOT / "outputs" / "shorelines" / f"{stem}_shorelines.gpkg", layer="shorelines")
    study = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    coastline = main_line(gpd.read_file(study, layer="reference_coastline").geometry.union_all())
    boundary_files = list((ROOT / "data" / "raw" / "boundaries" / "istat_2026").rglob("Com*.shp"))
    italy = gpd.read_file(boundary_files[0]).to_crs(crs)
    extent = gpd.read_file(study, layer="processing_extent").geometry.iloc[0]
    land = italy[italy.intersects(extent)].geometry.union_all()

    segments = seaward_baselines(list(shorelines.geometry), coastline, land,
                                 d_cfg["baseline_offset_m"], d_cfg["baseline_end_margin_m"],
                                 d_cfg.get("baseline_min_segment_m", 2000.0))
    baseline = MultiLineString(segments) if len(segments) > 1 else segments[0]
    min_gap = min(baseline.distance(g) for g in shorelines.geometry)

    out_dir = ROOT / "outputs" / "dsas"
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(segments)
    base_gdf = gpd.GeoDataFrame({"ID": list(range(1, n + 1)), "Group": [0] * n, "OFFshore": [1] * n},
                                geometry=segments, crs=crs)
    shore_gdf = gpd.GeoDataFrame({"DATE_": shorelines["date"], "UNCERTAINTY": shorelines["uncert_m"].astype(float),
                                  "YEAR": shorelines["year"].astype(int), "SENSOR": shorelines["sensor"]},
                                 geometry=shorelines.geometry, crs=crs)
    gpkg = out_dir / f"{stem}_dsas_inputs.gpkg"
    gpkg.unlink(missing_ok=True)
    base_gdf.to_file(gpkg, layer="baseline", driver="GPKG")
    shore_gdf.to_file(gpkg, layer="shorelines", driver="GPKG")
    base_gdf.to_file(out_dir / f"{stem}_baseline.shp")
    shore_gdf.to_file(out_dir / f"{stem}_shorelines.shp")
    print(f"Baseline {baseline.length / 1000:.1f} km in {n} segment(s) "
          f"({', '.join(f'{s.length / 1000:.1f}' for s in segments)} km), closest shoreline {min_gap:.0f} m away; "
          f"{len(shore_gdf)} shorelines; saved in {out_dir.relative_to(ROOT)}")
    if min_gap < 0.9 * d_cfg["baseline_offset_m"]:
        print("WARNING: baseline closer to a shoreline than intended")
    if not baseline.is_simple:
        print("WARNING: baseline crosses itself")


if __name__ == "__main__":
    main()
