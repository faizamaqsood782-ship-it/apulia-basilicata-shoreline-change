"""Build annual Landsat Collection 2 Level 2 median composites with Earth Engine.

Output bands are surface reflectance x 10000 (Int16), plus the clear observation count.

Usage:
    python scripts/build_landsat_composites.py --config config/bari.yaml [--overwrite]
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
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window
import yaml

ROOT = Path(__file__).resolve().parents[1]
NODATA = -32768
PIXEL_M = 30
BLOCK = 512
WORKERS = 4
REQUEST_DEADLINE_MS = 180_000
MAX_SCENE_CLOUD = 80
OUTPUT_BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
TM_BANDS = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]
OLI_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
SENSORS = {
    "landsat_5": ("LANDSAT/LT05/C02/T1_L2", TM_BANDS),
    "landsat_7": ("LANDSAT/LE07/C02/T1_L2", TM_BANDS),
    "landsat_8": ("LANDSAT/LC08/C02/T1_L2", OLI_BANDS),
    "landsat_9": ("LANDSAT/LC09/C02/T1_L2", OLI_BANDS),
}
# QA_PIXEL bits: fill (0), dilated cloud (1), cirrus (2), cloud (3), cloud shadow (4).
QA_MASKS = {"strict": 0b11111, "no_dilation": 0b11101}


def prepare(image: ee.Image, source_bands: list[str], qa_reject: int) -> ee.Image:
    clear = image.select("QA_PIXEL").bitwiseAnd(qa_reject).eq(0)
    unsaturated = image.select("QA_RADSAT").eq(0)
    optical = image.select(source_bands, OUTPUT_BANDS)
    valid = optical.gt(0).reduce(ee.Reducer.min())
    # DN x 0.0000275 - 0.2 gives reflectance; multiplied by 10000 for Int16 storage.
    return (optical.multiply(0.275).add(-2000)
            .updateMask(clear.And(unsaturated).And(valid))
            .copyProperties(image, ["system:time_start"]))


def composite(sensor: str, year: int, region: ee.Geometry,
              qa_reject: int = QA_MASKS["strict"]) -> tuple[ee.Image, ee.ImageCollection]:
    collection_id, source_bands = SENSORS[sensor]
    scenes = (ee.ImageCollection(collection_id)
              .filterBounds(region)
              .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
              .filter(ee.Filter.lt("CLOUD_COVER", MAX_SCENE_CLOUD)))
    masked = scenes.map(lambda image: ee.Image(prepare(image, source_bands, qa_reject)))
    median = masked.median().round().unmask(NODATA).toInt16()
    clear_obs = masked.select("blue").count().unmask(0).toInt16().rename("clear_obs")
    return median.select(OUTPUT_BANDS).addBands(clear_obs), scenes


def fetch_block(image: ee.Image, crs: str, west: float, north: float,
                window: Window, retries: int = 6) -> tuple[Window, np.ndarray]:
    request = {
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": int(window.width), "height": int(window.height)},
            "affineTransform": {
                "scaleX": PIXEL_M, "shearX": 0, "translateX": west + window.col_off * PIXEL_M,
                "shearY": 0, "scaleY": -PIXEL_M, "translateY": north - window.row_off * PIXEL_M,
            },
            "crsCode": crs,
        },
    }
    for attempt in range(retries):
        try:
            data = ee.data.computePixels(request)
            names = OUTPUT_BANDS + ["clear_obs"]
            return window, np.stack([data[name] for name in names]).astype(np.int16)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("Unreachable")


_worker_image = None


def init_worker(project: str, sensor: str, year: int, bounds: list[float], crs: str,
                qa_reject: int) -> None:
    """Give each process its own Earth Engine client, with a request deadline."""
    global _worker_image
    ee.Initialize(project=project)
    ee.data.setDeadline(REQUEST_DEADLINE_MS)
    region = ee.Geometry.Rectangle(bounds, crs, False)
    _worker_image, _ = composite(sensor, year, region, qa_reject)


def fetch_in_worker(crs: str, west: float, north: float,
                    col: int, row: int, width: int, height: int) -> np.ndarray:
    return fetch_block(_worker_image, crs, west, north, Window(col, row, width, height))[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--mask", choices=sorted(QA_MASKS), default=None,
                        help="Overrides composite.qa_mask in the configuration.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "composites")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.mask = args.mask or config["composite"]["qa_mask"]
    qa_reject = QA_MASKS[args.mask]
    ee.Initialize(project=config["earth_engine"]["project"])
    ee.data.setDeadline(REQUEST_DEADLINE_MS)
    crs = config["study"]["crs"]
    stem = args.config.stem

    gpkg = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    extent = gpd.read_file(gpkg, layer="processing_extent")
    west, south, east, north = extent.total_bounds
    width, height = int((east - west) / PIXEL_M), int((north - south) / PIXEL_M)
    region = ee.Geometry.Rectangle([west, south, east, north], crs, False)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    windows = [Window(c, r, min(BLOCK, width - c), min(BLOCK, height - r))
               for r in range(0, height, BLOCK) for c in range(0, width, BLOCK)]

    for item in config["shorelines"]:
        year, sensor = item["year"], item["sensor"]
        path = out_dir / f"{stem}_landsat_{year}.tif"
        if path.exists() and not args.overwrite:
            print(f"{year}: exists, skipped", flush=True)
            continue
        started = time.time()
        image, scenes = composite(sensor, year, region, qa_reject)
        scene_count = scenes.size().getInfo()
        profile = {
            "driver": "GTiff", "width": width, "height": height, "count": 7, "dtype": "int16",
            "crs": crs, "transform": from_origin(west, north, PIXEL_M, PIXEL_M), "nodata": NODATA,
            "tiled": True, "blockxsize": 256, "blockysize": 256, "compress": "deflate",
            "predictor": 2, "BIGTIFF": "IF_SAFER",
        }
        partial = path.with_suffix(".partial.tif")
        with rasterio.open(partial, "w", **profile) as dst:
            worker_args = (config["earth_engine"]["project"], sensor, year,
                           [float(west), float(south), float(east), float(north)], crs, qa_reject)
            with ProcessPoolExecutor(WORKERS, initializer=init_worker, initargs=worker_args) as pool:
                jobs = [pool.submit(fetch_in_worker, crs, float(west), float(north), int(w.col_off),
                                    int(w.row_off), int(w.width), int(w.height)) for w in windows]
                for done, (window, job) in enumerate(zip(windows, jobs), start=1):
                    dst.write(job.result(), window=window)
                    if done % 6 == 0 or done == len(windows):
                        print(f"{year}: {done}/{len(windows)} blocks", flush=True)
            for index, name in enumerate(OUTPUT_BANDS + ["clear_obs"], start=1):
                dst.set_band_description(index, name)
            dst.update_tags(year=year, sensor=sensor, collection=SENSORS[sensor][0], reducer="median",
                            scenes_used=scene_count, max_scene_cloud=MAX_SCENE_CLOUD,
                            reflectance_scale="value / 10000", qa_mask=args.mask, qa_reject_value=qa_reject)
            dst.build_overviews([2, 4, 8], Resampling.nearest)
        partial.replace(path)
        print(f"{year}: {sensor}, {scene_count} scenes, {path.stat().st_size / 1e6:.1f} MB, "
              f"{time.time() - started:.0f} s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
