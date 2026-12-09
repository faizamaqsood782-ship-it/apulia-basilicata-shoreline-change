"""Place evenly spaced checkpoints along the coast and download an orthophoto chip for each.

Checkpoints follow the ISTAT reference coastline, which is independent of the satellite labels.
Each checkpoint has a short transect at right angles to the coast, pointing from land to sea.
The person digitising clicks where that transect meets the waterline on the photo.

Usage:
    python scripts/prepare_shoreline_checkpoints.py --config config/bari.yaml

Outputs:
    data/raw/orthophotos/{service}/{stem}_cp_{nnn}.jpg
    data/processed/checkpoints/{stem}_checkpoints.json and .gpkg
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import requests
import yaml
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.ops import linemerge

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {"User-Agent": "coastal-erosion-research-script/1.0"}


def coast_parts(gpkg: Path) -> list[LineString]:
    coast = gpd.read_file(gpkg, layer="reference_coastline")
    merged = linemerge(coast.geometry.union_all())
    return sorted(getattr(merged, "geoms", [merged]), key=lambda p: p.length, reverse=True)


def place_points(parts: list[LineString], count: int, min_part_m: float) -> list[tuple[int, float]]:
    """(part index, distance along part) for `count` evenly spaced points, skipping tiny parts."""
    usable = [(i, p) for i, p in enumerate(parts) if p.length >= min_part_m]
    total = sum(p.length for _, p in usable)
    spacing = total / count
    out, offset = [], 0.0
    for i, part in usable:
        s = (spacing / 2 - offset) % spacing
        while s < part.length:
            out.append((i, s))
            s += spacing
        offset = (offset + part.length) % spacing
    return out[:count]


def seaward_normal(part: LineString, s: float, land, step_m: float, test_m: float) -> np.ndarray:
    a = part.interpolate(max(s - step_m, 0))
    b = part.interpolate(min(s + step_m, part.length))
    tangent = np.array([b.x - a.x, b.y - a.y])
    tangent /= np.linalg.norm(tangent)
    normal = np.array([tangent[1], -tangent[0]])
    p = part.interpolate(s)
    for distance in (test_m, 2 * test_m, 4 * test_m):
        plus = land.contains(Point(p.x + normal[0] * distance, p.y + normal[1] * distance))
        minus = land.contains(Point(p.x - normal[0] * distance, p.y - normal[1] * distance))
        if plus != minus:
            return -normal if plus else normal
    return normal


def download_chip(url: str, bbox: tuple[float, float, float, float], size_px: int, crs_epsg: int,
                  out: Path, attempts: int = 3) -> int:
    params = {"bbox": ",".join(f"{v:.2f}" for v in bbox), "bboxSR": crs_epsg, "imageSR": crs_epsg,
              "size": f"{size_px},{size_px}", "format": "jpg", "compressionQuality": 85, "f": "image"}
    for attempt in range(attempts):
        try:
            response = requests.get(f"{url}/exportImage", params=params, headers=HEADERS, timeout=60)
            if response.ok and response.headers.get("Content-Type", "").startswith("image/jpeg"):
                out.write_bytes(response.content)
                return len(response.content)
            raise RuntimeError(f"HTTP {response.status_code}, {response.headers.get('Content-Type')}")
        except (requests.RequestException, RuntimeError) as error:
            if attempt == attempts - 1:
                raise RuntimeError(f"{out.name}: {error}") from error
            time.sleep(3 * (attempt + 1))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg, stem = config["checkpoints"], args.config.stem
    epsg = int(config["study"]["crs"].split(":")[1])
    gpkg = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    land = gpd.read_file(gpkg, layer="municipalities")
    land_union = land.geometry.union_all()
    parts = coast_parts(gpkg)
    to_wgs84 = Transformer.from_crs(epsg, 4326, always_xy=True)

    service = cfg["orthophoto_service"].rstrip("/")
    service_name = service.split("/")[-2]
    chip_dir = ROOT / "data" / "raw" / "orthophotos" / service_name
    chip_dir.mkdir(parents=True, exist_ok=True)
    half = cfg["chip_size_m"] / 2
    items, total_bytes = [], 0
    for n, (part_i, s) in enumerate(place_points(parts, cfg["count"], cfg["min_coast_part_m"]), start=1):
        part = parts[part_i]
        p = part.interpolate(s)
        normal = seaward_normal(part, s, land_union, cfg["tangent_half_window_m"], cfg["side_test_m"])
        municipality = land.iloc[land.distance(p).argmin()]["COMUNE"]
        bbox = (p.x - half, p.y - half, p.x + half, p.y + half)
        name = f"{stem}_cp_{n:03d}.jpg"
        if not (chip_dir / name).exists():
            total_bytes += download_chip(service, bbox, cfg["chip_size_px"], epsg, chip_dir / name)
            time.sleep(cfg["pause_s"])
        lon, lat = to_wgs84.transform(p.x, p.y)
        items.append({"id": f"cp_{n:03d}", "number": n, "municipality": municipality,
                      "x": round(p.x, 2), "y": round(p.y, 2), "seaward": [round(float(v), 6) for v in normal],
                      "bbox": [round(v, 2) for v in bbox], "chip_px": cfg["chip_size_px"],
                      "image": name, "lat": round(lat, 6), "lon": round(lon, 6)})
        print(f"{n:3d}/{cfg['count']} {municipality}", flush=True)

    out_dir = ROOT / "data" / "processed" / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"service": service, "photo_year": cfg["photo_year"], "chip_size_m": cfg["chip_size_m"],
            "transect_half_length_m": cfg["transect_half_length_m"], "image_dir": str(chip_dir.relative_to(ROOT)),
            "items": items}
    (out_dir / f"{stem}_checkpoints.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    lines = [LineString([(i["x"] - i["seaward"][0] * cfg["transect_half_length_m"],
                          i["y"] - i["seaward"][1] * cfg["transect_half_length_m"]),
                         (i["x"] + i["seaward"][0] * cfg["transect_half_length_m"],
                          i["y"] + i["seaward"][1] * cfg["transect_half_length_m"])]) for i in items]
    gpd.GeoDataFrame([{k: v for k, v in i.items() if k not in ("seaward", "bbox")} for i in items],
                     geometry=lines, crs=config["study"]["crs"]).to_file(
        out_dir / f"{stem}_checkpoints.gpkg", layer="transects", driver="GPKG")
    print(f"{len(items)} checkpoints; downloaded {total_bytes / 1e6:.1f} MB into {chip_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
