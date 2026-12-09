"""Rivers, reservoirs and dams for the study-area map, from an OpenStreetMap Overpass export.

Input:  data/raw/osm_hydro/overpass_rivers_dams.json and overpass_cavone.json (Overpass "out tags geom";
        data (c) OpenStreetMap contributors, ODbL)
Output: data/processed/osm_hydro/hydro.gpkg, layers rivers (one line per river), reservoirs, dams

Usage:
    python scripts/osm_hydro.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import geopandas as gpd
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge, polygonize, unary_union

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "osm_hydro" / "overpass_rivers_dams.json"
SRC_CAVONE = ROOT / "data" / "raw" / "osm_hydro" / "overpass_cavone.json"
SRC_RELATIONS = ROOT / "data" / "raw" / "osm_hydro" / "overpass_reservoir_relations.json"
OUT = ROOT / "data" / "processed" / "osm_hydro" / "hydro.gpkg"
RIVERS = ["Fortore", "Ofanto", "Bradano", "Basento", "Cavone", "Agri", "Sinni"]
RESERVOIRS = {"Occhito": "Occhito", "Cotugno": "Monte Cotugno", "Pertusillo": "Pertusillo",
              "San Giuliano": "San Giuliano"}


def line(geom: list[dict]) -> LineString:
    return LineString([(p["lon"], p["lat"]) for p in geom])


def main() -> None:
    elements = json.loads(SRC.read_text(encoding="utf-8"))["elements"]
    # the Cavone is tagged as a stream in OSM; its upper course is the Torrente Salandrella
    elements += json.loads(SRC_CAVONE.read_text(encoding="utf-8"))["elements"]
    # the first export has the Occhito and Monte Cotugno relations without members; use their full export
    full = json.loads(SRC_RELATIONS.read_text(encoding="utf-8"))["elements"]
    full_ids = {e["id"] for e in full}
    elements = [e for e in elements if not (e["type"] == "relation" and e["id"] in full_ids)] + full
    rivers, reservoirs, dams = {}, [], []
    for e in elements:
        tags = e.get("tags", {})
        name = tags.get("name", "")
        if re.search(r"\b(Cavone|Salandrella)\b", name, re.I) and "geometry" in e:
            rivers.setdefault("Cavone", []).append(line(e["geometry"]))
        elif tags.get("waterway") == "river":
            # whole-word match on the river's own name ("Fiume Agri"), not tributaries such as "Torrente Sauro"
            hit = [r for r in RIVERS if re.search(rf"\b{r}\b", name, re.I)]
            if hit and "geometry" in e:
                rivers.setdefault(hit[0], []).append(line(e["geometry"]))
        elif tags.get("waterway") == "dam" and "geometry" in e:
            dams.append({"name": name, "geometry": line(e["geometry"])})
        elif tags.get("natural") == "water":
            key = next((v for k, v in RESERVOIRS.items() if k.lower() in name.lower()), None)
            if key is None:
                continue
            if e["type"] == "way" and "geometry" in e:
                g = Polygon([(p["lon"], p["lat"]) for p in e["geometry"]])
            else:  # multipolygon relation: polygonise its outer rings
                outer = [line(m["geometry"]) for m in e.get("members", [])
                         if m.get("role") == "outer" and "geometry" in m]
                g = unary_union(list(polygonize(unary_union(outer))))
            reservoirs.append({"name": key, "osm_name": name, "geometry": g.buffer(0)})
    riv = gpd.GeoDataFrame([{"name": k, "geometry": linemerge(v)} for k, v in rivers.items()], crs="EPSG:4326")
    res = gpd.GeoDataFrame(reservoirs, crs="EPSG:4326").dissolve("name", as_index=False)
    dam = gpd.GeoDataFrame(dams, crs="EPSG:4326")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    riv.to_file(OUT, layer="rivers", driver="GPKG")
    res[["name", "geometry"]].to_file(OUT, layer="reservoirs", driver="GPKG")
    dam.to_file(OUT, layer="dams", driver="GPKG")
    km = riv.to_crs("EPSG:32633").length / 1000
    for n, k in zip(riv["name"], km):
        print(f"river {n}: {k:.0f} km")
    print("reservoirs (km2):", dict(zip(res["name"], (res.to_crs("EPSG:32633").area / 1e6).round(1))))
    print("dams:", dam["name"].tolist())


if __name__ == "__main__":
    main()
