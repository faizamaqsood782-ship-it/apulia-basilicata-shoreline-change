"""Small helpers shared by several scripts."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.ops import linemerge

ROOT = Path(__file__).resolve().parents[1]


def municipality_order(stem: str, config: dict) -> list[str]:
    """Municipalities in the order given in the config, or, for `municipalities: all`,
    in the order they occur along the study coastline."""
    listed = config["study"]["municipalities"]
    if listed != "all":
        return list(listed)
    study = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    coast = gpd.read_file(study, layer="reference_coastline")
    merged = linemerge(coast.geometry.union_all())
    main = max(getattr(merged, "geoms", [merged]), key=lambda g: g.length)
    position = {row["COMUNE"]: main.project(row.geometry.representative_point()) for _, row in coast.iterrows()}
    return sorted(position, key=position.get)
