"""Per-image shoreline engine: one sub-pixel shoreline for every clear Landsat or Sentinel-2 date.

For each acquisition date (same-day scenes of one sensor merged), Earth Engine computes NDWI
(clipped to [-1, 1], cloud-masked: Landsat QA_PIXEL without dilated cloud, Sentinel-2 Cloud Score+)
and returns it only for 512 x 512 blocks within `zone_buffer_m` of the coastline. Locally:
  1. clear fraction of the coastal zone; dates below `min_clear_fraction` are recorded and skipped;
  2. Canny-Otsu threshold from edges inside the zone (as for Bari);
  3. sea = largest water body, mainland = largest land body;
  4. sub-pixel shoreline = the NDWI contour at that threshold, kept only within 2 pixels of the
     mainland/sea boundary, clipped to the zone, pieces shorter than `min_piece_m` dropped.
Images are not stored; each date leaves one JSON line (metadata + shoreline as WKT), so a run can
be stopped and resumed.

Usage:
    python scripts/shoreline_engine.py --config config/metaponto.yaml [--sensors sentinel_2 landsat_8]
        [--start 2019-01-01 --end 2020-01-01] [--limit 5]

Output: outputs/engine/{stem}/shorelines.jsonl (one line per date, appended)
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio.features
import yaml
from rasterio.transform import from_origin
from scipy import ndimage
from shapely import wkt
from shapely.geometry import LineString, MultiLineString, box
from skimage.measure import find_contours

from extract_shorelines import clip_lines
from segmentation_eval import _classify, canny_otsu

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 512
INT_NODATA = -32768
LANDSAT = {
    "landsat_5": ("LANDSAT/LT05/C02/T1_L2", "SR_B2", "SR_B4"),
    "landsat_7": ("LANDSAT/LE07/C02/T1_L2", "SR_B2", "SR_B4"),
    "landsat_8": ("LANDSAT/LC08/C02/T1_L2", "SR_B3", "SR_B5"),
    "landsat_9": ("LANDSAT/LC09/C02/T1_L2", "SR_B3", "SR_B5"),
}
QA_MASKS = {"strict": 0b11111, "no_dilation": 0b11101}
S2 = "COPERNICUS/S2_SR_HARMONIZED"
S2_CLOUD = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"


# ---------------------------------------------------------------- local processing (no Earth Engine)

def large_bodies(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    """All connected bodies of `mask` with at least `min_pixels` pixels."""
    labels, n = ndimage.label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_pixels
    keep[0] = False
    return keep[labels]


def extract_shoreline(index: np.ndarray, valid: np.ndarray, zone_px: np.ndarray, transform,
                      zone_geom, min_piece_m: float, min_body_m2: float = 500_000,
                      sea_seed: np.ndarray | None = None,
                      land_seed: np.ndarray | None = None,
                      threshold: float | None = None) -> tuple[MultiLineString, float, float]:
    """Sub-pixel sea/land shoreline from one water-index image (NDWI or MNDWI).

    Sea = water bodies of at least `min_body_m2` that reach `sea_seed` (pixels known to be open sea,
    when given), so inland ponds and flooded fields never make a shoreline while a cloud band that
    splits the coast keeps both halves. Land = land bodies of at least `min_body_m2`, so breakwaters,
    rocks and boats do not either. The threshold is Canny-Otsu on the zone unless `threshold` is
    given (robustness checks). Returns (shoreline, threshold, clear fraction of the zone)."""
    clear_fraction = float(valid[zone_px].mean()) if zone_px.any() else 0.0
    if threshold is None:
        water, threshold = canny_otsu(index, valid, region=zone_px & valid)
    else:
        water = _classify(index, valid, threshold)
    min_pixels = max(1, int(min_body_m2 / abs(transform.a * transform.e)))
    sea = large_bodies(water == 1, min_pixels)
    if sea_seed is not None:
        labels, _ = ndimage.label(sea)
        reached = np.unique(labels[sea_seed & sea])
        sea = np.isin(labels, reached[reached > 0])
    land = large_bodies(water == 0, min_pixels)
    if land_seed is not None:  # offshore patches below the threshold (turbid water, glint) are not land
        labels, _ = ndimage.label(land)
        reached = np.unique(labels[land_seed & land])
        land = np.isin(labels, reached[reached > 0])
    touches_land = ndimage.binary_dilation(land, structure=ndimage.generate_binary_structure(2, 1))
    sea_edge = sea & touches_land
    near = ndimage.binary_dilation(sea_edge, iterations=2) & valid
    field = np.where(valid, index, threshold).astype(np.float32)
    lines = []
    for contour in find_contours(field, threshold, mask=near):
        if len(contour) < 2:
            continue
        xs, ys = rasterio.transform.xy(transform, contour[:, 0], contour[:, 1], offset="center")
        lines.append(LineString(np.column_stack([xs, ys])))
    return clip_lines(lines, zone_geom, min_piece_m), float(threshold), clear_fraction


def zone_windows(width: int, height: int, west: float, north: float, pixel: float, zone_geom) -> list[tuple[int, int, int, int]]:
    out = []
    for r in range(0, height, BLOCK):
        for c in range(0, width, BLOCK):
            w, h = min(BLOCK, width - c), min(BLOCK, height - r)
            if box(west + c * pixel, north - (r + h) * pixel, west + (c + w) * pixel, north - r * pixel).intersects(zone_geom):
                out.append((c, r, w, h))
    return out


# ---------------------------------------------------------------- Earth Engine side

LANDSAT_SWIR1 = {"landsat_5": "SR_B5", "landsat_7": "SR_B5", "landsat_8": "SR_B6", "landsat_9": "SR_B6"}


def _landsat_index(ee, image, green: str, other: str, qa_reject: int):
    """(green - other) / (green + other): other = NIR gives NDWI, SWIR1 gives MNDWI."""
    clear = image.select("QA_PIXEL").bitwiseAnd(qa_reject).eq(0).And(image.select("QA_RADSAT").eq(0))
    g = image.select(green).multiply(0.0000275).add(-0.2)
    o = image.select(other).multiply(0.0000275).add(-0.2)
    valid = image.select(green).gt(0).And(image.select(other).gt(0))
    return g.subtract(o).divide(g.add(o)).clamp(-1, 1).updateMask(clear.And(valid)).rename("ndwi")


def _s2_index(ee, image, min_score: float, other: str):
    g = image.select("B3").divide(10000)
    o = image.select(other).divide(10000)
    valid = image.select("B3").gt(0).And(image.select(other).gt(0))
    clear = image.select("cs_cdf").gte(min_score)
    return g.subtract(o).divide(g.add(o)).clamp(-1, 1).updateMask(clear.And(valid)).rename("ndwi")


def collection(ee, sensor: str, region, start: str, end: str, cfg: dict):
    if sensor == "sentinel_2":
        return (ee.ImageCollection(S2).filterBounds(region).filterDate(start, end)
                .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cfg["max_scene_cloud"]))
                .linkCollection(ee.ImageCollection(S2_CLOUD), ["cs_cdf"]))
    cid = LANDSAT[sensor][0]
    return (ee.ImageCollection(cid).filterBounds(region).filterDate(start, end)
            .filter(ee.Filter.lt("CLOUD_COVER", cfg["max_scene_cloud"])))


def date_image(ee, sensor: str, region, day: str, cfg: dict):
    """Water index x 10000 (Int16) for all scenes of one sensor on one day, merged.
    cfg['index'] = 'ndwi' (green, NIR) or 'mndwi' (green, SWIR1; Sentinel-2 B11 at 20 m)."""
    nxt = ee.Date(day).advance(1, "day")
    col = collection(ee, sensor, region, day, nxt, cfg)
    mndwi = cfg.get("index", "ndwi") == "mndwi"
    if sensor == "sentinel_2":
        other = "B11" if mndwi else "B8"
        index = col.map(lambda im: _s2_index(ee, im, cfg["sentinel2"]["cloud_score_min"], other)).mosaic()
    else:
        _, green, nir = LANDSAT[sensor]
        other = LANDSAT_SWIR1[sensor] if mndwi else nir
        qa = QA_MASKS[cfg["landsat"]["qa_mask"]]
        index = col.map(lambda im: _landsat_index(ee, im, green, other, qa)).mosaic()
    return index.multiply(10000).round().unmask(INT_NODATA).toInt16()


_ee = None


def _init_worker(project: str) -> None:
    global _ee
    import ee
    ee.Initialize(project=project)
    ee.data.setDeadline(180_000)
    _ee = ee


def process_date(job: dict) -> dict:
    """Download one date's NDWI blocks and extract its shoreline (runs in a worker process)."""
    ee = _ee
    region = ee.Geometry.Rectangle(job["region"], job["crs"], False)
    image = date_image(ee, job["sensor"], region, job["day"], job["cfg"])
    pixel, west, north = job["pixel"], job["west"], job["north"]
    index = np.full((job["height"], job["width"]), INT_NODATA, dtype=np.int16)
    for c, r, w, h in job["windows"]:
        request = {"expression": image, "fileFormat": "NUMPY_NDARRAY",
                   "grid": {"dimensions": {"width": w, "height": h},
                            "affineTransform": {"scaleX": pixel, "shearX": 0, "translateX": west + c * pixel,
                                                "shearY": 0, "scaleY": -pixel, "translateY": north - r * pixel},
                            "crsCode": job["crs"]}}
        for attempt in range(5):
            try:
                data = ee.data.computePixels(request)
                index[r:r + h, c:c + w] = data["ndwi"]
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** (attempt + 1))
    valid = index != INT_NODATA
    transform = from_origin(west, north, pixel, pixel)
    zone_geom = wkt.loads(job["zone_wkt"])
    zone_px = rasterio.features.geometry_mask([zone_geom], index.shape, transform, invert=True)
    seed_px = rasterio.features.geometry_mask([wkt.loads(job["seed_wkt"])], index.shape, transform, invert=True)
    land_seed_px = rasterio.features.geometry_mask([wkt.loads(job["land_seed_wkt"])], index.shape, transform, invert=True)
    record = {"day": job["day"], "sensor": job["sensor"], "times_ms": job["times_ms"], "scenes": job["scenes"],
              "clear_fraction": round(float(valid[zone_px].mean()), 4)}
    if record["clear_fraction"] < job["cfg"]["min_clear_fraction"]:
        return {**record, "status": "cloudy", "threshold": None, "length_m": 0.0, "pieces": 0, "wkt": None}
    try:
        lines, threshold, _ = extract_shoreline(index / 10000.0, valid, zone_px, transform, zone_geom,
                                                job["cfg"]["min_piece_m"], job["cfg"]["min_body_m2"], seed_px,
                                                land_seed_px)
    except ValueError as error:  # too few edges, e.g. a nearly empty image
        return {**record, "status": f"failed: {error}", "threshold": None, "length_m": 0.0, "pieces": 0, "wkt": None}
    return {**record, "status": "ok", "threshold": round(threshold, 4), "length_m": round(lines.length, 1),
            "pieces": len(lines.geoms), "wkt": lines.wkt if not lines.is_empty else None}


def list_dates(ee, sensor: str, region, start: str, end: str, cfg: dict) -> list[dict]:
    col = collection(ee, sensor, region, start, end, cfg)
    info = ee.Dictionary({"t": col.aggregate_array("system:time_start"),
                          "id": col.aggregate_array("system:index")}).getInfo()
    days: dict[str, dict] = {}
    for t, sid in zip(info["t"], info["id"]):
        day = datetime.fromtimestamp(t / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        entry = days.setdefault(day, {"day": day, "times_ms": [], "scenes": []})
        entry["times_ms"].append(int(t))
        entry["scenes"].append(sid)
    return sorted(days.values(), key=lambda d: d["day"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "metaponto.yaml")
    parser.add_argument("--sensors", nargs="*", default=None)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--limit", type=int, help="process at most this many new dates (for tests)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--index", choices=["ndwi", "mndwi"], help="overrides engine.index in the config")
    parser.add_argument("--tag", default="", help="suffix for the output file, e.g. for a method test")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg, crs, stem = config["engine"], config["study"]["crs"], args.config.stem
    if args.index:
        cfg["index"] = args.index
    sensors = args.sensors or (cfg["landsat"]["collections"] + ["sentinel_2"])
    start, end = args.start or cfg["start"], args.end or cfg["end"]

    import ee
    ee.Initialize(project=config["earth_engine"]["project"])
    study = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    coast = gpd.read_file(study, layer="reference_coastline").geometry.union_all()
    zone_geom = coast.buffer(cfg["zone_buffer_m"])
    # Open-sea seed: zone pixels at least sea_seed_m from any land (all Italian municipalities nearby).
    boundary_file = next((ROOT / "data" / "raw" / "boundaries" / "istat_2026").rglob("Com*.shp"))
    italy = gpd.read_file(boundary_file).to_crs(crs)
    land = italy[italy.intersects(zone_geom.envelope)].geometry.union_all()
    seed_geom = zone_geom.difference(land.buffer(cfg["sea_seed_m"]))
    land_seed_geom = zone_geom.intersection(land.buffer(-cfg["sea_seed_m"]))
    minx, miny, maxx, maxy = zone_geom.bounds
    region_bounds = [float(minx), float(miny), float(maxx), float(maxy)]
    region = ee.Geometry.Rectangle(region_bounds, crs, False)

    out_dir = ROOT / "outputs" / "engine" / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"shorelines{args.tag}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done.add((rec["sensor"], rec["day"]))

    jobs = []
    for sensor in sensors:
        pixel = float(cfg["sentinel2"]["pixel_m"] if sensor == "sentinel_2" else cfg["landsat"]["pixel_m"])
        west, north = np.floor(minx / pixel) * pixel, np.ceil(maxy / pixel) * pixel
        width, height = int(np.ceil((maxx - west) / pixel)), int(np.ceil((north - miny) / pixel))
        windows = zone_windows(width, height, west, north, pixel, zone_geom)
        dates = list_dates(ee, sensor, region, start, end, cfg)
        new = [d for d in dates if (sensor, d["day"]) not in done]
        print(f"{sensor}: {len(dates)} dates, {len(new)} new, grid {width} x {height} at {pixel:.0f} m, "
              f"{len(windows)} blocks", flush=True)
        for d in new:
            jobs.append({**d, "sensor": sensor, "cfg": cfg, "crs": crs, "region": region_bounds, "pixel": pixel,
                         "west": float(west), "north": float(north), "width": width, "height": height,
                         "windows": windows, "zone_wkt": zone_geom.wkt, "seed_wkt": seed_geom.wkt,
                         "land_seed_wkt": land_seed_geom.wkt})
    if args.limit:
        jobs = jobs[:args.limit]
    started, counts = time.time(), {}
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(config["earth_engine"]["project"],)) as pool, \
            out.open("a", encoding="utf-8") as sink:
        futures = {pool.submit(process_date, job): job for job in jobs}
        for n, fut in enumerate(as_completed(futures), start=1):
            job = futures[fut]
            try:
                rec = fut.result()
            except Exception as error:  # keep going; the date can be retried on the next run
                print(f"{job['sensor']} {job['day']}: error {str(error)[:120]}", flush=True)
                continue
            sink.write(json.dumps(rec) + "\n")
            sink.flush()
            counts[rec["status"].split(":")[0]] = counts.get(rec["status"].split(":")[0], 0) + 1
            if n % 25 == 0 or n == len(jobs):
                rate = (time.time() - started) / n
                print(f"{n}/{len(jobs)} dates, {counts}, {rate:.1f} s per date, "
                      f"about {(len(jobs) - n) * rate / 60:.0f} min left", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
