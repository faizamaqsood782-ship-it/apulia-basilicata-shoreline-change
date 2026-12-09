"""Build annual Sentinel-2 L2A median composites (10 m) along the coast with Earth Engine.

Collection COPERNICUS/S2_SR_HARMONIZED (offset-corrected, so values are comparable across years),
masked with Cloud Score+ (cs_cdf at or above the configured threshold). Output bands are surface
reflectance x 10000 (Int16) for blue, green, red, nir (10 m) and swir1, swir2 (20 m, resampled to
10 m), plus the clear observation count. Only 512 x 512 blocks within `zone_buffer_m` of the study
coastline are downloaded; the rest of the grid is nodata.

Usage:
    python scripts/build_sentinel2_composites.py --config config/bari.yaml [--overwrite] [--years 2019]
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import rasterio
import yaml
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
NODATA = -32768
BLOCK = 512
WORKERS = 4
REQUEST_DEADLINE_MS = 180_000
COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
OUTPUT_BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
SOURCE_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]


def composite(year: int, region: ee.Geometry, min_score: float, max_scene_cloud: float) -> tuple[ee.Image, ee.ImageCollection]:
    scenes = (ee.ImageCollection(COLLECTION)
              .filterBounds(region)
              .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
              .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_scene_cloud))
              .linkCollection(ee.ImageCollection(CLOUD_SCORE), ["cs_cdf"]))

    def prepare(image):
        optical = image.select(SOURCE_BANDS, OUTPUT_BANDS)
        valid = optical.gt(0).reduce(ee.Reducer.min())
        clear = image.select("cs_cdf").gte(min_score)
        return optical.updateMask(valid.And(clear)).copyProperties(image, ["system:time_start"])

    masked = scenes.map(prepare)
    median = masked.median().round().unmask(NODATA).toInt16()
    clear_obs = masked.select("green").count().unmask(0).toInt16().rename("clear_obs")
    return median.select(OUTPUT_BANDS).addBands(clear_obs), scenes


_worker_image = None


def init_worker(project: str, year: int, bounds: list[float], crs: str, min_score: float, max_cloud: float) -> None:
    global _worker_image
    ee.Initialize(project=project)
    ee.data.setDeadline(REQUEST_DEADLINE_MS)
    _worker_image, _ = composite(year, ee.Geometry.Rectangle(bounds, crs, False), min_score, max_cloud)


def fetch_in_worker(crs: str, west: float, north: float, pixel: float,
                    col: int, row: int, width: int, height: int, retries: int = 6) -> np.ndarray:
    request = {
        "expression": _worker_image, "fileFormat": "NUMPY_NDARRAY",
        "grid": {"dimensions": {"width": width, "height": height},
                 "affineTransform": {"scaleX": pixel, "shearX": 0, "translateX": west + col * pixel,
                                     "shearY": 0, "scaleY": -pixel, "translateY": north - row * pixel},
                 "crsCode": crs},
    }
    for attempt in range(retries):
        try:
            data = ee.data.computePixels(request)
            return np.stack([data[name] for name in OUTPUT_BANDS + ["clear_obs"]]).astype(np.int16)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("Unreachable")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--years", type=int, nargs="*", help="subset of the configured years")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    s2 = config["sentinel2"]
    project, crs, stem = config["earth_engine"]["project"], config["study"]["crs"], args.config.stem
    pixel = float(s2["pixel_m"])
    ee.Initialize(project=project)
    ee.data.setDeadline(REQUEST_DEADLINE_MS)

    gpkg = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    west, south, east, north = gpd.read_file(gpkg, layer="processing_extent").total_bounds
    zone = gpd.read_file(gpkg, layer="reference_coastline").geometry.union_all().buffer(s2["zone_buffer_m"])
    width, height = int(round((east - west) / pixel)), int(round((north - south) / pixel))
    windows = []
    for r in range(0, height, BLOCK):
        for c in range(0, width, BLOCK):
            w = Window(c, r, min(BLOCK, width - c), min(BLOCK, height - r))
            footprint = box(west + c * pixel, north - (r + w.height) * pixel, west + (c + w.width) * pixel, north - r * pixel)
            if footprint.intersects(zone):
                windows.append(w)
    region = ee.Geometry.Rectangle([float(west), float(south), float(east), float(north)], crs, False)
    out_dir = ROOT / "data" / "processed" / "composites_sentinel2"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Grid {width} x {height} at {pixel:.0f} m; {len(windows)} of "
          f"{-(-width // BLOCK) * -(-height // BLOCK)} blocks touch the coastal zone", flush=True)

    for year in args.years or s2["years"]:
        path = out_dir / f"{stem}_sentinel2_{year}.tif"
        if path.exists() and not args.overwrite:
            print(f"{year}: exists, skipped", flush=True)
            continue
        started = time.time()
        _, scenes = composite(year, region, s2["cloud_score_min"], s2["max_scene_cloud"])
        scene_count = scenes.size().getInfo()
        profile = {"driver": "GTiff", "width": width, "height": height, "count": 7, "dtype": "int16", "crs": crs,
                   "transform": from_origin(west, north, pixel, pixel), "nodata": NODATA, "tiled": True,
                   "blockxsize": 256, "blockysize": 256, "compress": "deflate", "predictor": 2, "BIGTIFF": "IF_SAFER"}
        partial = path.with_suffix(".partial.tif")
        with rasterio.open(partial, "w", **profile) as dst:
            args_w = (project, year, [float(west), float(south), float(east), float(north)], crs,
                      s2["cloud_score_min"], s2["max_scene_cloud"])
            with ProcessPoolExecutor(WORKERS, initializer=init_worker, initargs=args_w) as pool:
                jobs = [pool.submit(fetch_in_worker, crs, float(west), float(north), pixel, int(w.col_off),
                                    int(w.row_off), int(w.width), int(w.height)) for w in windows]
                for done, (window, job) in enumerate(zip(windows, jobs), start=1):
                    dst.write(job.result(), window=window)
                    if done % 10 == 0 or done == len(windows):
                        print(f"{year}: {done}/{len(windows)} blocks", flush=True)
            for index, name in enumerate(OUTPUT_BANDS + ["clear_obs"], start=1):
                dst.set_band_description(index, name)
            dst.update_tags(year=year, sensor="sentinel_2", collection=COLLECTION, cloud_mask=CLOUD_SCORE,
                            cloud_score_min=s2["cloud_score_min"], reducer="median", scenes_used=scene_count,
                            reflectance_scale="value / 10000")
            dst.build_overviews([2, 4, 8], Resampling.nearest)
        partial.replace(path)
        print(f"{year}: {scene_count} scenes, {path.stat().st_size / 1e6:.1f} MB, {time.time() - started:.0f} s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
