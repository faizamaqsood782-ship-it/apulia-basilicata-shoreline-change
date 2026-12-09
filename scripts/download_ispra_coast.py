"""Download ISPRA 'Assetto costiero 2006' layers for Apulia and Basilicata from the ISPRA map service.

Layers: lithology of the coastline (Sabbiosa / Ciottolosa / Rocciosa), coastline description and
beach polygons. Features are fetched by object id in batches (the service returns at most 1000 per
request) and saved in UTM 33N. The 2020 layers are not exposed by this service.

Usage:
    python -I scripts/download_ispra_coast.py
Output:
    data/raw/ispra_coast/ispra_assetto_costiero_2006.gpkg and manifest.json
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import requests

ROOT = Path(__file__).resolve().parents[1]
SERVICE = "https://sinacloud.isprambiente.it/arcgisina/rest/services/coste/coste/MapServer"
LAYERS = {13: "litologia_2006", 12: "descrizione_linea_costa_2006", 19: "spiagge_2006"}
BBOX_WGS84 = (15.0, 39.8, 18.6, 42.3)  # Apulia and Basilicata
HEADERS = {"User-Agent": "coastal-erosion-research-script/1.0"}
BATCH = 300


def get(url: str, params: dict) -> dict:
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=120)
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                raise RuntimeError(data["error"])
            return data
        except (requests.RequestException, RuntimeError, ValueError):
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    return {}


def main() -> None:
    out_dir = ROOT / "data" / "raw" / "ispra_coast"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "ispra_assetto_costiero_2006.gpkg"
    target.unlink(missing_ok=True)
    geometry = ",".join(str(v) for v in BBOX_WGS84)
    manifest = {"service": SERVICE, "bbox_wgs84": BBOX_WGS84,
                "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "layers": {}}
    for layer_id, name in LAYERS.items():
        url = f"{SERVICE}/{layer_id}/query"
        ids = get(url, {"where": "1=1", "geometry": geometry, "geometryType": "esriGeometryEnvelope", "inSR": 4326,
                        "spatialRel": "esriSpatialRelIntersects", "returnIdsOnly": "true", "f": "json"})
        object_ids = sorted(ids.get("objectIds") or [])
        frames = []
        for i in range(0, len(object_ids), BATCH):
            chunk = object_ids[i:i + BATCH]
            data = get(url, {"objectIds": ",".join(map(str, chunk)), "outFields": "*", "outSR": 32633,
                             "returnGeometry": "true", "f": "geojson"})
            frames.append(gpd.GeoDataFrame.from_features(data["features"], crs="EPSG:32633"))
            time.sleep(0.3)
        gdf = gpd.GeoDataFrame(__import__("pandas").concat(frames, ignore_index=True), crs="EPSG:32633") if frames \
            else gpd.GeoDataFrame(geometry=[], crs="EPSG:32633")
        gdf.to_file(target, layer=name, driver="GPKG")
        manifest["layers"][name] = {"layer_id": layer_id, "features": len(gdf)}
        print(f"{name}: {len(gdf)} features", flush=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"Saved {target.relative_to(ROOT)} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
