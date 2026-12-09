"""Train U-Net or DeepLabV3+ (ResNet-34) to separate water from land, following Khurram et al. (2025).

Settings come from the `training` section of the study config. Pixels labelled 255 (nodata)
are ignored by the loss and the metrics.

Usage:
    python scripts/train_segmentation.py --config config/bari.yaml --arch unet
    python scripts/train_segmentation.py --config config/bari.yaml --arch deeplabv3plus --max-epochs 1 --tag timing

Outputs:
    outputs/models/{stem}_{arch}[_{tag}].pt            best weights plus band statistics and settings
    outputs/models/{stem}_{arch}[_{tag}]_history.csv   one row per epoch
    data/processed/training/{stem}_tiles.csv           every tile and the set it belongs to
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as TF

from check_training_device import pick_device, sync
from tiling import along_coast_position, spatial_split, tile_fractions, tile_origins

ROOT = Path(__file__).resolve().parents[1]
NODATA_IMAGE = -32768
NODATA_LABEL = 255


def load_scene(composite: Path, label_path: Path, bands: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Reflectance (bands, H, W) as float32 and label (H, W) with 255 wherever the image is missing."""
    with rasterio.open(composite) as src:
        names = list(src.descriptions)
        if all(name in names for name in bands):
            indexes = [names.index(name) + 1 for name in bands]
        else:
            indexes = list(range(1, len(bands) + 1))
        raw = src.read(indexes)
    with rasterio.open(label_path) as src:
        label = src.read(1)
    if label.shape != raw.shape[1:]:
        raise ValueError(f"Label {label.shape} and image {raw.shape[1:]} differ in size")
    missing = (raw == NODATA_IMAGE).any(axis=0)
    image = raw.astype(np.float32) / 10000.0
    image[:, missing] = 0.0
    label = label.copy()
    label[missing] = NODATA_LABEL
    return image, label


class TileDataset(Dataset):
    def __init__(self, image: torch.Tensor, label: torch.Tensor, origins: np.ndarray, size: int,
                 mean: torch.Tensor, std: torch.Tensor, augment: dict | None, seed: int):
        self.image, self.label, self.origins, self.size = image, label, origins, size
        self.mean, self.std = mean.view(-1, 1, 1), std.view(-1, 1, 1)
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        r, c = (int(v) for v in self.origins[i])
        x = self.image[:, r:r + self.size, c:c + self.size].clone()
        y = self.label[r:r + self.size, c:c + self.size].clone().unsqueeze(0)
        if self.augment:
            a, rng = self.augment, self.rng
            x = x * rng.uniform(*a["brightness"])
            if rng.random() < a["hflip"]:
                x, y = TF.horizontal_flip(x), TF.horizontal_flip(y)
            if rng.random() < a["vflip"]:
                x, y = TF.vertical_flip(x), TF.vertical_flip(y)
            angle = rng.uniform(-a["rotation_deg"], a["rotation_deg"])
            x = TF.rotate(x, angle, interpolation=InterpolationMode.BILINEAR, fill=0.0)
            y = TF.rotate(y, angle, interpolation=InterpolationMode.NEAREST, fill=NODATA_LABEL)
        x = (x - self.mean) / self.std
        x[:, y[0] == NODATA_LABEL] = 0.0
        return x, y[0]


def masked_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    valid = target != NODATA_LABEL
    if not valid.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[:, 0][valid], target[valid].float())


def confusion(logits: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """[TP, FP, FN, TN] for the water class."""
    valid = target != NODATA_LABEL
    pred = (logits[:, 0] > 0)[valid]
    truth = (target == 1)[valid]
    return np.array([(pred & truth).sum().item(), (pred & ~truth).sum().item(),
                     (~pred & truth).sum().item(), (~pred & ~truth).sum().item()], dtype=np.int64)


def metrics(cm: np.ndarray) -> dict[str, float]:
    tp, fp, fn, tn = (float(v) for v in cm)
    iou_water = tp / max(tp + fp + fn, 1)
    iou_land = tn / max(tn + fn + fp, 1)
    return {"accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "f1_water": 2 * tp / max(2 * tp + fp + fn, 1),
            "iou_water": iou_water, "iou_land": iou_land, "miou": (iou_water + iou_land) / 2}


def run_epoch(model, loader, device, optimizer=None) -> tuple[float, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    total, count, cm = 0.0, 0, np.zeros(4, dtype=np.int64)
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = masked_bce(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(x)
            count += len(x)
            cm += confusion(logits.detach(), y)
    return total / max(count, 1), cm


def build_tiles(label: np.ndarray, t: dict) -> pd.DataFrame:
    size = t["tile_size"]
    origins = tile_origins(*label.shape, size, t["tile_stride"])
    valid_frac, water_frac = tile_fractions(label, origins, size, NODATA_LABEL)
    usable = valid_frac >= t["min_valid_fraction"]
    origins, valid_frac, water_frac = origins[usable], valid_frac[usable], water_frac[usable]
    coastal = (water_frac > 0.02) & (water_frac < 0.98)
    positions = along_coast_position(origins, size, coastal)
    train, validation, dropped = spatial_split(origins, size, positions,
                                               t["split_groups"], t["validation_groups"])
    split = np.empty(len(origins), dtype=object)
    split[train], split[validation], split[dropped] = "train", "validation", "dropped_overlap"
    return pd.DataFrame({"row": origins[:, 0], "col": origins[:, 1], "valid_fraction": valid_frac.round(4),
                         "water_fraction": water_frac.round(4), "coastal": coastal,
                         "position": positions.round(1), "set": split})


def band_statistics(image: np.ndarray, label: np.ndarray, origins: np.ndarray, size: int):
    footprint = np.zeros(label.shape, dtype=bool)
    for r, c in origins:
        footprint[r:r + size, c:c + size] = True
    footprint &= label != NODATA_LABEL
    pixels = image[:, footprint]
    return pixels.mean(axis=1), np.maximum(pixels.std(axis=1), 1e-6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    parser.add_argument("--arch", required=True, choices=["unet", "deeplabv3plus"])
    parser.add_argument("--max-epochs", type=int, help="override the config, e.g. 1 for a timing test")
    parser.add_argument("--tag", default="", help="suffix for output names, e.g. timing")
    parser.add_argument("--configs", type=Path, nargs="*",
                        help="pool several study areas into one model (training settings from the first)")
    parser.add_argument("--name", help="model name prefix when pooling, e.g. apulia")
    args = parser.parse_args()
    configs = args.configs or [args.config]
    config = yaml.safe_load(configs[0].read_text(encoding="utf-8"))
    t = config["training"]
    max_epochs = args.max_epochs or t["max_epochs"]
    prefix = args.name or configs[0].stem
    name = f"{prefix}_{args.arch}" + (f"_{args.tag}" if args.tag else "")

    random.seed(t["seed"])
    np.random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    device = pick_device()
    size = t["tile_size"]
    tile_dir = ROOT / "data" / "processed" / "training"
    tile_dir.mkdir(parents=True, exist_ok=True)

    # Each area is tiled and split along its own coast; the sets are then pooled.
    scenes, footprint_pixels = [], []
    for path in configs:
        c = yaml.safe_load(path.read_text(encoding="utf-8"))
        stem, year = path.stem, c["labels"]["train_year"]
        image, label = load_scene(ROOT / "data" / "processed" / "composites" / f"{stem}_landsat_{year}.tif",
                                  ROOT / "data" / "processed" / "labels" / f"{stem}_label_final_{year}.tif",
                                  t["bands"])
        tiles = build_tiles(label, t)
        tiles.to_csv(tile_dir / f"{stem}_tiles.csv", index_label="tile")
        train_o = tiles.loc[tiles["set"] == "train", ["row", "col"]].to_numpy()
        val_o = tiles.loc[tiles["set"] == "validation", ["row", "col"]].to_numpy()
        footprint = np.zeros(label.shape, dtype=bool)
        for r, c0 in train_o:
            footprint[r:r + size, c0:c0 + size] = True
        footprint_pixels.append(image[:, footprint & (label != NODATA_LABEL)])
        scenes.append((stem, image, label, train_o, val_o))
        print(f"{stem}: tiles train {len(train_o)}, validation {len(val_o)}, "
              f"dropped for overlap {(tiles['set'] == 'dropped_overlap').sum()}", flush=True)
    pixels = np.concatenate(footprint_pixels, axis=1)
    mean, std = pixels.mean(axis=1), np.maximum(pixels.std(axis=1), 1e-6)
    del pixels, footprint_pixels

    mean_t, std_t = torch.from_numpy(mean.astype(np.float32)), torch.from_numpy(std.astype(np.float32))
    train_parts, val_parts = [], []
    for stem, image, label, train_o, val_o in scenes:
        image_t, label_t = torch.from_numpy(image), torch.from_numpy(label)
        train_parts.append(TileDataset(image_t, label_t, train_o, size, mean_t, std_t, t["augmentation"], t["seed"]))
        val_parts.append(TileDataset(image_t, label_t, val_o, size, mean_t, std_t, None, t["seed"]))
    train_set, val_set = ConcatDataset(train_parts), ConcatDataset(val_parts)
    year = config["labels"]["train_year"]
    print(f"{name}: device {device}, {len(scenes)} area(s), tiles train {len(train_set)}, validation {len(val_set)}",
          flush=True)
    generator = torch.Generator().manual_seed(t["seed"])
    # drop_last avoids a final batch of one tile, which batch normalisation cannot train on.
    train_loader = DataLoader(train_set, batch_size=t["batch_size"], shuffle=True,
                              drop_last=len(train_set) > t["batch_size"], generator=generator)
    val_loader = DataLoader(val_set, batch_size=t["batch_size"])

    model = smp.create_model(args.arch, encoder_name=t["encoder"], encoder_weights=t["encoder_weights"],
                             in_channels=len(t["bands"]), classes=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["learning_rate"])
    r = t["reduce_lr"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=r["factor"],
                                                           patience=r["patience"], min_lr=r["min_lr"])

    model_dir = ROOT / "outputs" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    history, best_loss, since_best = [], float("inf"), 0
    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        train_loss, train_cm = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_cm = run_epoch(model, val_loader, device)
        sync(device)
        seconds = time.perf_counter() - start
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        row = {"epoch": epoch, "learning_rate": lr, "train_loss": train_loss, "val_loss": val_loss,
               **{f"train_{k}": v for k, v in metrics(train_cm).items()},
               **{f"val_{k}": v for k, v in metrics(val_cm).items()}, "seconds": round(seconds, 1)}
        history.append(row)
        improved = val_loss < best_loss
        if improved:
            best_loss, since_best = val_loss, 0
            torch.save({"arch": args.arch, "encoder": t["encoder"], "bands": t["bands"],
                        "band_mean": mean.tolist(), "band_std": std.tolist(), "epoch": epoch,
                        "val_loss": val_loss, "val_metrics": metrics(val_cm), "training": t,
                        "train_year": year, "areas": [s[0] for s in scenes],
                        "state_dict": model.state_dict()}, model_dir / f"{name}.pt")
        else:
            since_best += 1
        print(f"epoch {epoch:2d}  lr {lr:.1e}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"val mIoU {row['val_miou']:.4f}  {seconds:.1f}s" + ("  saved" if improved else ""), flush=True)
        pd.DataFrame(history).to_csv(model_dir / f"{name}_history.csv", index=False)
        if since_best >= t["early_stopping_patience"]:
            print(f"early stop: no improvement for {since_best} epochs")
            break


if __name__ == "__main__":
    main()
