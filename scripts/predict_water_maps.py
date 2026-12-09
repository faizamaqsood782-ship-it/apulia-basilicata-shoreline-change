"""Apply a trained segmentation model to every shoreline year of a study area.

Usage:
    python scripts/predict_water_maps.py --config config/foggia.yaml --model-stem apulia --arch unet
Output:
    outputs/shorelines/water_maps/{stem}_{arch}_{year}.tif   0 land, 1 water, 255 nodata
"""
from __future__ import annotations

import argparse
from pathlib import Path

import rasterio
import yaml

from check_training_device import pick_device
from evaluate_segmentation import predict_scene
from segmentation_eval import NODATA

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-stem", default="apulia")
    parser.add_argument("--arch", default="unet", choices=["unet", "deeplabv3plus"])
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, t = args.config.stem, config["training"]
    device = pick_device()
    out_dir = ROOT / "outputs" / "shorelines" / "water_maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ROOT / "outputs" / "models" / f"{args.model_stem}_{args.arch}.pt"
    for entry in config["shorelines"]:
        year = int(entry["year"])
        composite = ROOT / "data" / "processed" / "composites" / f"{stem}_landsat_{year}.tif"
        with rasterio.open(composite) as src:
            profile = src.profile
            names = list(src.descriptions)
            raw = src.read([names.index(b) + 1 for b in t["bands"]])
        missing = (raw == -32768).any(axis=0)
        image = raw.astype("float32") / 10000.0
        image[:, missing] = 0.0
        water = predict_scene(checkpoint, image, missing, t["tile_size"], t["tile_size"] // 2, device)
        with rasterio.open(out_dir / f"{stem}_{args.arch}_{year}.tif", "w",
                           **{**profile, "count": 1, "dtype": "uint8", "nodata": NODATA}) as dst:
            dst.write(water, 1)
            dst.update_tags(values="0=land,1=water,255=nodata", method=f"{args.model_stem}_{args.arch}", year=str(year))
        print(f"{stem} {year}: water {100 * (water == 1).mean():.1f}%", flush=True)


if __name__ == "__main__":
    main()
