"""Extract the mainland shoreline for every configured year with Canny-Otsu.

For each annual composite: NDWI (clipped to [-1, 1]) -> Canny-Otsu water map, with the threshold
set only from edges inside the coastal zone -> sea = largest
water body -> mainland = largest land body (detached breakwaters and islets count as sea, inland
lakes count as land) -> sub-pixel contour between mainland and sea (marching squares, 0.5 level).
Contours are kept only within a buffer of the study coastline and dropped where the composite
has too few clear views (configured per year, e.g. 1993).

Usage:
    python scripts/extract_shorelines.py --config config/bari.yaml

Outputs:
    outputs/shorelines/{stem}_shorelines.gpkg (layer shorelines; one feature per year)
    outputs/shorelines/{stem}_shorelines_summary.csv
    outputs/shorelines/water_maps/{stem}_canny_otsu_{year}.tif
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import yaml
from scipy import ndimage
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge
from skimage.measure import find_contours

from segmentation_eval import NODATA, canny_otsu, ndwi, sea_only

ROOT = Path(__file__).resolve().parents[1]


def largest_component(mask: np.ndarray) -> np.ndarray:
    components, n = ndimage.label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    return components == sizes.argmax()


def mainland(water: np.ndarray) -> np.ndarray:
    """Mainland mask: largest land body once only the sea counts as water."""
    sea = sea_only(water) == 1
    return largest_component((water != NODATA) & ~sea)


def contour_lines(land: np.ndarray, usable: np.ndarray, transform) -> list[LineString]:
    """Sub-pixel land/sea contour in map coordinates, drawn only where `usable` is True."""
    lines = []
    for contour in find_contours(land.astype(np.float32), 0.5, mask=usable):
        if len(contour) < 2:
            continue
        rows, cols = contour[:, 0], contour[:, 1]
        xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
        lines.append(LineString(np.column_stack([xs, ys])))
    return lines


def clip_lines(lines: list[LineString], zone, min_length_m: float) -> MultiLineString:
    pieces = []
    for line in lines:
        clipped = line.intersection(zone)
        for part in getattr(clipped, "geoms", [clipped]):
            if part.geom_type == "LineString" and part.length >= min_length_m:
                pieces.append(part)
    merged = linemerge(pieces) if pieces else MultiLineString()
    parts = [p for p in getattr(merged, "geoms", [merged]) if not p.is_empty]
    return MultiLineString(parts)


def drop_far_pieces(lines: MultiLineString, coast, max_offset_m: float) -> MultiLineString:
    """Drop pieces whose median distance from the reference (ISTAT) coastline exceeds max_offset_m.

    Found in Lecce 2014 and 2024 and BAT 1993: pieces 500-900 m offshore where shallow water was
    taken for land. Real shorelines in the study sit within about 250 m of the ISTAT line."""
    keep = []
    for part in lines.geoms:
        pts = [part.interpolate(f, normalized=True) for f in np.linspace(0, 1, 21)]
        if np.median([p.distance(coast) for p in pts]) <= max_offset_m:
            keep.append(part)
    return MultiLineString(keep)


def read_composite(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with rasterio.open(path) as src:
        names = list(src.descriptions)
        green, nir, clear = (src.read(names.index(b) + 1) for b in ("green", "nir", "clear_obs"))
        profile = src.profile
    valid = (green != -32768) & (nir != -32768)
    index = ndwi(green / 10000.0, nir / 10000.0)
    return index, valid, clear, profile


def source_settings(config: dict, stem: str, source: str) -> dict:
    """Years, composite paths, clear-view limits, uncertainties and output names for one image source."""
    if source == "landsat":
        table = pd.read_csv(ROOT / "data" / "processed" / "uncertainty" / f"{stem}_shoreline_uncertainty.csv")
        return {"entries": [(int(e["year"]), e["sensor"]) for e in config["shorelines"]],
                "composite": lambda y: ROOT / "data" / "processed" / "composites" / f"{stem}_landsat_{y}.tif",
                "min_views": {int(k): v for k, v in (config["composite"].get("exclude_below_clear_views") or {}).items()},
                "uncertainty": table.set_index("year")["uncertainty_m"].to_dict(),
                "suffix": ""}
    s2, u = config["sentinel2"], config["uncertainty"]
    total = float(np.sqrt(s2["georeferencing_error_m"] ** 2 + s2["pixel_error_m"] ** 2
                          + (u["tidal_range_m"] / u["foreshore_slope"]) ** 2))
    return {"entries": [(int(y), "sentinel_2") for y in s2["years"]],
            "composite": lambda y: ROOT / "data" / "processed" / "composites_sentinel2" / f"{stem}_sentinel2_{y}.tif",
            "min_views": {int(y): s2["min_clear_views"] for y in s2["years"]},
            "uncertainty": {int(y): round(total, 2) for y in s2["years"]},
            "suffix": "_sentinel2"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    parser.add_argument("--source", choices=["landsat", "sentinel2"], default="landsat")
    parser.add_argument("--years", type=int, nargs="*", help="subset of years (output name gets no change)")
    parser.add_argument("--water-maps", choices=["unet", "deeplabv3plus"],
                        help="use model water maps (predict_water_maps.py) instead of Canny-Otsu")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, s_cfg = args.config.stem, config["shoreline_extraction"]
    crs = config["study"]["crs"]
    coast = gpd.read_file(ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg",
                          layer="reference_coastline")
    coast_geom = coast.geometry.union_all()
    zone = coast_geom.buffer(s_cfg["zone_buffer_m"])
    src = source_settings(config, stem, args.source)
    uncertainty, min_views = src["uncertainty"], src["min_views"]
    entries = [e for e in src["entries"] if not args.years or e[0] in args.years]

    out_dir = ROOT / "outputs" / "shorelines"
    (out_dir / "water_maps").mkdir(parents=True, exist_ok=True)
    features, rows = [], []
    for year, sensor in entries:
        index, valid, clear, profile = read_composite(src["composite"](year))
        zone_px = rasterio.features.geometry_mask([zone], valid.shape, profile["transform"], invert=True)
        if args.water_maps:
            with rasterio.open(out_dir / "water_maps" / f"{stem}{src['suffix']}_{args.water_maps}_{year}.tif") as wm:
                water = wm.read(1)
            threshold = float("nan")
        else:
            water, threshold = canny_otsu(index, valid, region=zone_px)
        land = mainland(water)
        usable = valid.copy()
        weak = np.zeros_like(valid)
        if year in min_views:
            weak = ndimage.binary_dilation(clear < min_views[year], iterations=1)
            usable &= ~weak
        lines = clip_lines(contour_lines(land, usable, profile["transform"]), zone, s_cfg["min_piece_m"])
        lines = drop_far_pieces(lines, coast_geom, s_cfg.get("max_piece_offset_m", 450.0))
        method = args.water_maps or "canny_otsu"
        if not args.water_maps:
            with rasterio.open(out_dir / "water_maps" / f"{stem}{src['suffix']}_canny_otsu_{year}.tif", "w",
                               **{**profile, "count": 1, "dtype": "uint8", "nodata": NODATA}) as dst:
                dst.write(water, 1)
                dst.update_tags(values="0=land,1=water,255=nodata", method="canny_otsu", threshold=f"{threshold:.4f}")
        date = f"{s_cfg['date_month_day']}/{year}"
        features.append({"year": year, "date": date, "sensor": sensor, "method": method,
                         "threshold": round(threshold, 4), "uncert_m": float(uncertainty[year]),
                         "pieces": len(lines.geoms), "length_km": round(lines.length / 1000, 2), "geometry": lines})
        rows.append({"year": year, "sensor": sensor, "threshold": round(threshold, 4), "pieces": len(lines.geoms),
                     "length_km": round(lines.length / 1000, 2),
                     "weak_view_px_in_zone": int((weak & zone_px).sum())})
        print(f"{year} {sensor}: threshold {threshold:.3f}, {len(lines.geoms)} pieces, "
              f"{lines.length / 1000:.1f} km", flush=True)

    gdf = gpd.GeoDataFrame(features, crs=crs)
    name = (f"{stem}_shorelines{src['suffix']}" + (f"_{args.water_maps}" if args.water_maps else "")
            + ("_subset" if args.years else ""))
    target = out_dir / f"{name}.gpkg"
    target.unlink(missing_ok=True)
    gdf.to_file(target, layer="shorelines", driver="GPKG")
    pd.DataFrame(rows).to_csv(out_dir / f"{name}_summary.csv", index=False)
    print(f"Saved {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
