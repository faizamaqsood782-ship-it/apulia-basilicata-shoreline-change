"""Create draft NDWI water labels and flag areas that need manual review.

Label values: 0 = land, 1 = water, 255 = no data.

Usage:
    python scripts/prepare_draft_labels.py --config config/bari.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize, shapes
from scipy import ndimage
from shapely.geometry import shape
from skimage.filters import threshold_otsu
from skimage.measure import label as connected_label
import yaml

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_DIR = ROOT / "data" / "raw" / "boundaries" / "istat_2026"
PIXEL_M = 30
SHORE_BAND_M = 300
PRIORITY_DISTANCE_M = 500
REFERENCE_TOLERANCE_PX = 3
LOW_VIEWS = 3
MIN_REGION_PX = 4
CHIPS = 24
CHIP_RADIUS_PX = 45
FLAG_BITS = {"inland_water": 1, "land_in_sea": 2, "index_disagreement": 4,
             "reference_mismatch": 8, "low_views": 16}


def normalized_difference(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    a = np.maximum(first, 1).astype(np.float32)
    b = np.maximum(second, 1).astype(np.float32)
    return (a - b) / (a + b)


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels = connected_label(mask, connectivity=1)
    if labels.max() == 0:
        return np.zeros_like(mask, dtype=bool)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return labels == counts.argmax()


def draft_from_bands(green: np.ndarray, nir: np.ndarray, swir1: np.ndarray, clear: np.ndarray,
                     land_reference: np.ndarray, nodata: int,
                     dark_water_nir: float = 0.05) -> dict[str, np.ndarray | float]:
    valid = (green != nodata) & (nir != nodata) & (swir1 != nodata)
    ndwi = normalized_difference(green, nir)
    mndwi = normalized_difference(green, swir1)
    ndwi_threshold = float(threshold_otsu(ndwi[valid]))
    mndwi_threshold = float(threshold_otsu(mndwi[valid]))

    water = valid & ((ndwi > ndwi_threshold) | (nir < dark_water_nir * 10000))
    land = valid & ~water
    sea = largest_component(water)
    mainland = largest_component(land)
    labels = np.full(green.shape, 255, dtype=np.uint8)
    labels[land] = 0
    labels[water] = 1

    shoreline = sea & ~ndimage.binary_erosion(sea, border_value=1)
    distance_m = ndimage.distance_transform_edt(~shoreline) * PIXEL_M
    near_shore = distance_m <= SHORE_BAND_M
    deep_land = ndimage.binary_erosion(land_reference, iterations=REFERENCE_TOLERANCE_PX, border_value=1)
    deep_sea = ndimage.binary_erosion(~land_reference, iterations=REFERENCE_TOLERANCE_PX, border_value=1)

    flags = np.zeros(green.shape, dtype=np.uint8)
    flags[water & ~sea] |= FLAG_BITS["inland_water"]
    flags[land & ~mainland] |= FLAG_BITS["land_in_sea"]
    # Ignore one-pixel-wide differences, which are normal mixed pixels along the shoreline.
    disagreement = valid & near_shore & ((mndwi > mndwi_threshold) != water)
    disagreement = ndimage.binary_opening(disagreement, structure=np.ones((2, 2), dtype=bool))
    flags[disagreement] |= FLAG_BITS["index_disagreement"]
    flags[(sea & deep_land) | (land & deep_sea)] |= FLAG_BITS["reference_mismatch"]
    flags[near_shore & (clear < LOW_VIEWS)] |= FLAG_BITS["low_views"]
    return {"labels": labels, "flags": flags, "ndwi": ndwi,
            "ndwi_threshold": ndwi_threshold, "mndwi_threshold": mndwi_threshold}


def flag_regions(flags: np.ndarray, study_distance_m: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    flagged = flags > 0
    grouped = connected_label(ndimage.binary_dilation(flagged, iterations=1), connectivity=2)
    ids = np.where(flagged, grouped, 0)
    rows, keep = [], np.zeros(int(ids.max()) + 1, dtype=np.int32)
    for raw_id, slices in enumerate(ndimage.find_objects(ids), start=1):
        if slices is None:
            continue
        member = ids[slices] == raw_id
        size = int(member.sum())
        if size < MIN_REGION_PX:
            continue
        values = flags[slices][member]
        categories = [name for name, bit in FLAG_BITS.items() if np.any(values & bit)]
        distance = float(study_distance_m[slices][member].min())
        new_id = len(rows) + 1
        keep[raw_id] = new_id
        row_pixels, col_pixels = np.nonzero(member)
        rows.append({
            "region_id": new_id, "pixels": size, "area_ha": size * PIXEL_M**2 / 10000,
            "categories": ",".join(categories), "distance_to_study_coast_m": distance,
            "priority": "coast" if distance <= PRIORITY_DISTANCE_M else "inland",
            "row": int(slices[0].start + row_pixels.mean()), "col": int(slices[1].start + col_pixels.mean()),
        })
    return keep[ids], pd.DataFrame(rows)


def save_raster(path: Path, data: np.ndarray, profile: dict, nodata: int | None) -> None:
    output = {**profile, "count": 1, "dtype": "uint8", "nodata": nodata, "predictor": 1}
    with rasterio.open(path, "w", **output) as dst:
        dst.write(data, 1)


def review_sheet(path: Path, year: int, rgb: np.ndarray, labels: np.ndarray, region_ids: np.ndarray,
                 table: pd.DataFrame) -> None:
    chosen = table[table["priority"] == "coast"].sort_values("pixels", ascending=False).head(CHIPS)
    if chosen.empty:
        return
    columns = 6
    rows = int(np.ceil(len(chosen) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.6, rows * 2.9), dpi=130, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, item) in zip(axes.ravel(), chosen.iterrows()):
        r0, c0 = max(item["row"] - CHIP_RADIUS_PX, 0), max(item["col"] - CHIP_RADIUS_PX, 0)
        r1, c1 = r0 + 2 * CHIP_RADIUS_PX, c0 + 2 * CHIP_RADIUS_PX
        ax.imshow(rgb[r0:r1, c0:c1], interpolation="nearest")
        ax.contour(labels[r0:r1, c0:c1] == 1, levels=[0.5], colors="cyan", linewidths=0.6)
        ax.contour(region_ids[r0:r1, c0:c1] == item["region_id"], levels=[0.5], colors="magenta", linewidths=0.9)
        short = item["categories"].replace("index_disagreement", "index").replace("reference_mismatch", "reference")
        ax.set_title(f"#{item['region_id']} {item['area_ha']:.1f} ha\n{short}", fontsize=6.5)
    fig.suptitle(f"{year}: largest flagged coastal areas (cyan = draft water edge, magenta = flagged)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, crs = args.config.stem, config["study"]["crs"]
    study_gpkg = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    coast = gpd.read_file(study_gpkg, layer="reference_coastline").to_crs(crs)
    out_dir = ROOT / "data" / "processed" / "labels"
    figure_dir = ROOT / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    municipal_files = list(BOUNDARY_DIR.rglob("Com*.shp"))
    if len(municipal_files) != 1:
        raise RuntimeError("Expected one ISTAT municipal shapefile.")
    summary = []
    for role, year in (("train", config["labels"]["train_year"]), ("test", config["labels"]["test_year"])):
        with rasterio.open(ROOT / "data" / "processed" / "composites" / f"{stem}_landsat_{year}.tif") as src:
            data = src.read()
            profile, transform, nodata = src.profile.copy(), src.transform, int(src.nodata)
            bounds = src.bounds
        shape_2d = data.shape[1:]
        land_polygons = gpd.read_file(municipal_files[0]).to_crs(crs).cx[
            bounds.left:bounds.right, bounds.bottom:bounds.top]
        land_reference = rasterize(((g, 1) for g in land_polygons.geometry), out_shape=shape_2d,
                                   transform=transform, dtype="uint8").astype(bool)
        coast_raster = rasterize(((g, 1) for g in coast.geometry), out_shape=shape_2d, transform=transform,
                                 dtype="uint8", all_touched=True).astype(bool)
        study_distance = ndimage.distance_transform_edt(~coast_raster) * PIXEL_M

        result = draft_from_bands(data[1], data[3], data[4], data[6], land_reference, nodata,
                                  config["labels"]["dark_water_nir"])
        labels, flags = result["labels"], result["flags"]
        region_ids, table = flag_regions(flags, study_distance)
        table.insert(0, "year", year)

        save_raster(out_dir / f"{stem}_label_draft_{year}.tif", labels, profile, 255)
        save_raster(out_dir / f"{stem}_label_flags_{year}.tif", flags, profile, None)
        polygons = [{"region_id": int(value), "geometry": shape(geometry)}
                    for geometry, value in shapes(region_ids.astype(np.int32), mask=region_ids > 0, transform=transform)]
        regions = gpd.GeoDataFrame(polygons, crs=crs).dissolve("region_id").reset_index().merge(table, on="region_id")
        nearest = gpd.sjoin_nearest(regions.set_geometry(regions.representative_point()),
                                    coast[["COMUNE", "geometry"]], how="left")
        nearest = nearest.drop_duplicates("region_id").set_index("region_id")["COMUNE"]
        regions["nearest_municipality"] = regions["region_id"].map(nearest)
        review_path = out_dir / f"{stem}_label_review_{year}.gpkg"
        review_path.unlink(missing_ok=True)
        regions.to_file(review_path, layer="flagged_regions", driver="GPKG")
        regions.drop(columns="geometry").to_csv(out_dir / f"{stem}_label_review_{year}.csv", index=False)

        rgb = np.clip(np.stack([data[4], data[3], data[2]], -1) / 3500, 0, 1)
        review_sheet(figure_dir / f"{stem}_label_review_{year}.png", year, rgb, labels, region_ids, table)

        coastal = regions[regions["priority"] == "coast"]
        summary.append({
            "year": year, "role": role, "ndwi_otsu": result["ndwi_threshold"],
            "mndwi_otsu": result["mndwi_threshold"], "water_pct": 100 * float((labels == 1).mean()),
            "nodata_pct": 100 * float((labels == 255).mean()), "regions_total": len(regions),
            "regions_coast": len(coastal), "coast_area_ha": float(coastal["area_ha"].sum()),
            **{f"coast_{name}": int(coastal["categories"].str.contains(name).sum()) for name in FLAG_BITS},
        })
    report = pd.DataFrame(summary)
    report.to_csv(out_dir / f"{stem}_label_draft_summary.csv", index=False)
    print(report.T.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
