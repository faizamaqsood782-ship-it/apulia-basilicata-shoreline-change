"""Count Landsat Collection 2 Level 2 scenes for each study year and sensor.

Usage:
    python scripts/check_landsat_availability.py --config config/bari.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import ee
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
COLLECTIONS = {
    "landsat_5": "LANDSAT/LT05/C02/T1_L2",
    "landsat_7": "LANDSAT/LE07/C02/T1_L2",
    "landsat_8": "LANDSAT/LC08/C02/T1_L2",
    "landsat_9": "LANDSAT/LC09/C02/T1_L2",
}
MAX_SCENE_CLOUD = 20


def year_summary(collection_id: str, year: int, region: ee.Geometry) -> ee.Dictionary:
    scenes = (ee.ImageCollection(collection_id)
              .filterBounds(region)
              .filterDate(f"{year}-01-01", f"{year + 1}-01-01"))
    low_cloud = scenes.filter(ee.Filter.lt("CLOUD_COVER", MAX_SCENE_CLOUD))
    summer = low_cloud.filter(ee.Filter.calendarRange(5, 9, "month"))
    footprints = scenes.map(lambda image: image.set(
        "wrs", ee.Number(image.get("WRS_PATH")).multiply(1000).add(image.get("WRS_ROW"))))
    return ee.Dictionary({
        "scenes": scenes.size(),
        "low_cloud": low_cloud.size(),
        "low_cloud_may_sep": summer.size(),
        "wrs": footprints.aggregate_array("wrs").distinct().sort(),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ee.Initialize(project=config["earth_engine"]["project"])
    bbox = config["study"].get("screening_bbox")
    if bbox is None:  # take it from the study area's processing extent
        import geopandas as gpd
        extent = gpd.read_file(ROOT / "data" / "processed" / "study_area" / f"{args.config.stem}_study_area.gpkg",
                               layer="processing_extent").to_crs(4326)
        bbox = [float(v) for v in extent.total_bounds]
    region = ee.Geometry.Rectangle(bbox)

    years = [item["year"] for item in config["shorelines"]]
    planned = {item["year"]: item["sensor"] for item in config["shorelines"]}
    requests = ee.Dictionary({
        f"{year}|{sensor}": year_summary(collection, year, region)
        for year in years for sensor, collection in COLLECTIONS.items()
    }).getInfo()

    rows = []
    for key, values in requests.items():
        year, sensor = key.split("|")
        if values["scenes"] == 0:
            continue
        rows.append({
            "year": int(year), "sensor": sensor,
            "planned": planned[int(year)] == sensor,
            "scenes": values["scenes"], "low_cloud_lt20": values["low_cloud"],
            "low_cloud_may_sep": values["low_cloud_may_sep"],
            "wrs_path_row": " ".join(f"{int(w) // 1000:03d}/{int(w) % 1000:03d}" for w in values["wrs"]),
        })
    table = pd.DataFrame(rows).sort_values(["year", "sensor"])
    out = ROOT / "data" / "processed" / "imagery" / f"{args.config.stem}_landsat_availability.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
