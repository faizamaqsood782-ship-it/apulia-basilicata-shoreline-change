"""Compute per-shoreline positional uncertainty (Khurram et al. 2025, Eq. 7).

Usage:
    python scripts/shoreline_uncertainty.py --config config/bari.yaml
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def budget(config: dict) -> pd.DataFrame:
    settings = config["uncertainty"]
    e_tide = settings["tidal_range_m"] / settings["foreshore_slope"]
    e_pixel = settings["pixel_error_m"]
    rows = []
    for shoreline in config["shorelines"]:
        e_geo = settings["georeferencing_error_m"][shoreline["sensor"]]
        rows.append({
            "year": shoreline["year"], "sensor": shoreline["sensor"],
            "E_georef_m": e_geo, "E_pixel_m": e_pixel, "E_tide_m": round(e_tide, 2),
            "uncertainty_m": round(math.sqrt(e_geo**2 + e_pixel**2 + e_tide**2), 2),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    table = budget(config)
    out = ROOT / "data" / "processed" / "uncertainty" / f"{args.config.stem}_shoreline_uncertainty.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    first, last = table.iloc[0], table.iloc[-1]
    combined = math.hypot(first["uncertainty_m"], last["uncertainty_m"])
    years = int(last["year"] - first["year"])
    print(f"{first['year']}-{last['year']} combined: {combined:.2f} m ({combined / years:.2f} m/yr)")
    print(f"Saved {out.name}")


if __name__ == "__main__":
    main()
