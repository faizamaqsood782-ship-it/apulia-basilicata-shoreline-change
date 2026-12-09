"""Independent test of the trained models and the two baselines on the test year (2018 for Bari).

Methods: U-Net, DeepLabV3+, NDWI-Otsu, Canny-Otsu. The reference is the final test-year label;
pixels marked unsure in the review are left out. Scores are given for the whole scene and for a
strip around the reference sea shoreline, where the methods actually differ.

Usage:
    python scripts/evaluate_segmentation.py --config config/bari.yaml

Outputs:
    outputs/predictions/{stem}_{method}_{year}.tif   0 land, 1 water, 255 not evaluated
    outputs/evaluation/{stem}_test_{year}_metrics.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import segmentation_models_pytorch as smp
import torch
import yaml
from check_training_device import pick_device
from segmentation_eval import (NODATA, boundary_distances, canny_otsu, coastal_strip, ndwi, ndwi_otsu,
                               per_class_metrics, sea_only)
from tiling import tile_origins
from train_segmentation import load_scene

ROOT = Path(__file__).resolve().parents[1]
STRIP_PX = 10         # 300 m either side of the reference shoreline at 30 m pixels
BOUNDARY_PX = 33      # about 1 km, the zone where shoreline position errors are measured


@torch.no_grad()
def predict_scene(checkpoint: Path, image: np.ndarray, missing: np.ndarray, size: int, stride: int,
                  device: torch.device) -> np.ndarray:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = smp.create_model(ckpt["arch"], encoder_name=ckpt["encoder"], encoder_weights=None,
                             in_channels=len(ckpt["bands"]), classes=1)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    mean = np.asarray(ckpt["band_mean"], np.float32)[:, None, None]
    std = np.asarray(ckpt["band_std"], np.float32)[:, None, None]
    x = (image - mean) / std
    x[:, missing] = 0.0
    prob_sum = np.zeros(image.shape[1:], np.float32)
    count = np.zeros(image.shape[1:], np.float32)
    for r, c in tile_origins(*image.shape[1:], size, stride):
        tile = torch.from_numpy(x[None, :, r:r + size, c:c + size].copy()).to(device)
        prob_sum[r:r + size, c:c + size] += torch.sigmoid(model(tile))[0, 0].cpu().numpy()
        count[r:r + size, c:c + size] += 1
    prob = prob_sum / count
    out = (prob > 0.5).astype(np.uint8)
    out[missing] = NODATA
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    parser.add_argument("--model-stem", help="use models trained on another study area (cross-site test)")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    t, stem, year = config["training"], args.config.stem, config["labels"]["test_year"]
    model_stem = args.model_stem or stem
    tag = "" if model_stem == stem else f"_models_{model_stem}"
    labels = ROOT / "data" / "processed" / "labels"
    composite = ROOT / "data" / "processed" / "composites" / f"{stem}_landsat_{year}.tif"

    image, reference = load_scene(composite, labels / f"{stem}_label_final_{year}.tif", t["bands"])
    missing = reference == NODATA
    unsure_path = labels / f"{stem}_label_unsure_{year}.tif"
    if unsure_path.exists():
        with rasterio.open(unsure_path) as src:
            reference[src.read(1) == 1] = NODATA
    with rasterio.open(composite) as src:
        profile, pixel_m = src.profile, abs(src.transform.a)

    valid = ~missing
    index = ndwi(image[t["bands"].index("green")], image[t["bands"].index("nir")])
    predictions, thresholds = {}, {}
    predictions["ndwi_otsu"], thresholds["ndwi_otsu"] = ndwi_otsu(index, valid)
    predictions["canny_otsu"], thresholds["canny_otsu"] = canny_otsu(index, valid)
    device = pick_device()
    for arch in t["architectures"]:
        predictions[arch] = predict_scene(ROOT / "outputs" / "models" / f"{model_stem}_{arch}.pt", image, missing,
                                          t["tile_size"], t["tile_size"] // 2, device)

    sea_reference = sea_only(reference)
    regions = {"whole_scene": np.ones(reference.shape, bool),
               f"coastal_strip_{STRIP_PX * int(pixel_m)}m": coastal_strip(sea_reference, STRIP_PX)}
    boundary_zone = coastal_strip(sea_reference, BOUNDARY_PX)

    out_dir = ROOT / "outputs" / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    tif_profile = {**profile, "count": 1, "dtype": "uint8", "nodata": NODATA}
    rows = []
    for method, pred in predictions.items():
        with rasterio.open(out_dir / f"{stem}_{method}_{year}{tag}.tif", "w", **tif_profile) as dst:
            dst.write(pred, 1)
            dst.update_tags(values="0=land,1=water,255=not evaluated", method=method, year=str(year))
        distances = boundary_distances(sea_only(pred), sea_reference, boundary_zone, pixel_m)
        for region, mask in regions.items():
            rows.append({"method": method, "region": region, "threshold": thresholds.get(method),
                         **per_class_metrics(pred, reference, mask), **distances})
    table = pd.DataFrame(rows)
    eval_dir = ROOT / "outputs" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(eval_dir / f"{stem}_test_{year}{tag}_metrics.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
