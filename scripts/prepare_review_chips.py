"""Create image cards and a manifest for the manual label review.

Usage:
    python scripts/prepare_review_chips.py --config config/bari.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform as warp_transform
from scipy import ndimage
import yaml

ROOT = Path(__file__).resolve().parents[1]
MIN_AREA_HA = 2.0
MIN_HALF_PX = 35
MARGIN_PX = 15
READABLE = {
    "inland_water": "water separated from the sea",
    "land_in_sea": "land separated from the mainland",
    "index_disagreement": "water indices disagree",
    "reference_mismatch": "differs from ISTAT coastline",
    "low_views": "few clear images",
}
LABEL_COLOURS = ListedColormap(["#c9b27c", "#2f6fb0"])


def crop_bounds(slices: tuple[slice, slice], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    rows, cols = slices
    half = max(MIN_HALF_PX, max(rows.stop - rows.start, cols.stop - cols.start) // 2 + MARGIN_PX)
    centre_row, centre_col = (rows.start + rows.stop) // 2, (cols.start + cols.stop) // 2
    r0 = min(max(centre_row - half, 0), max(shape[0] - 2 * half, 0))
    c0 = min(max(centre_col - half, 0), max(shape[1] - 2 * half, 0))
    return r0, min(r0 + 2 * half, shape[0]), c0, min(c0 + 2 * half, shape[1])


def draw_card(path: Path, data: np.ndarray, labels: np.ndarray, member: np.ndarray) -> None:
    true_colour = np.clip(np.stack([data[2], data[1], data[0]], -1) / 2200, 0, 1) ** 0.75
    false_colour = np.clip(np.stack([data[4], data[3], data[2]], -1) / 3500, 0, 1)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5), dpi=100)
    axes[0].imshow(true_colour, interpolation="nearest")
    axes[1].imshow(false_colour, interpolation="nearest")
    axes[2].imshow(np.where(labels == 1, 1, 0), cmap=LABEL_COLOURS, vmin=0, vmax=1, interpolation="nearest")
    titles = ("True colour", "False colour (SWIR1 / NIR / Red)", "Draft label (tan = land, blue = water)")
    for ax, title in zip(axes, titles):
        ax.contour(member, levels=[0.5], colors="#ff00ff", linewidths=1.4)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem = args.config.stem
    label_dir = ROOT / "data" / "processed" / "labels"
    chip_dir = label_dir / "review_chips" / stem  # one folder per study area: card names repeat across areas
    chip_dir.mkdir(parents=True, exist_ok=True)

    items = []
    for role, year in (("training", config["labels"]["train_year"]), ("test", config["labels"]["test_year"])):
        with rasterio.open(ROOT / "data" / "processed" / "composites" / f"{stem}_landsat_{year}.tif") as src:
            composite = src.read()
            transform, crs = src.transform, src.crs
        with rasterio.open(label_dir / f"{stem}_label_draft_{year}.tif") as src:
            labels = src.read(1)
        regions = gpd.read_file(label_dir / f"{stem}_label_review_{year}.gpkg", layer="flagged_regions")
        chosen = regions[(regions["priority"] == "coast") & (regions["area_ha"] >= MIN_AREA_HA)] \
            .sort_values("area_ha", ascending=False)
        ids = rasterize(((g, int(i)) for g, i in zip(chosen.geometry, chosen["region_id"])),
                        out_shape=labels.shape, transform=transform, fill=0, dtype="int32")
        objects = ndimage.find_objects(ids)
        for _, region in chosen.iterrows():
            region_id = int(region["region_id"])
            slices = objects[region_id - 1]
            r0, r1, c0, c1 = crop_bounds(slices, labels.shape)
            member = ids[r0:r1, c0:c1] == region_id
            name = f"{year}_{region_id}.png"
            draw_card(chip_dir / name, composite[:, r0:r1, c0:c1], labels[r0:r1, c0:c1], member)
            values = labels[ids == region_id]
            centre_row = (slices[0].start + slices[0].stop) / 2
            centre_col = (slices[1].start + slices[1].stop) / 2
            x, y = rasterio.transform.xy(transform, centre_row, centre_col)
            lon, lat = warp_transform(crs, "EPSG:4326", [x], [y])
            items.append({
                "id": f"{year}-{region_id}", "year": year, "region_id": region_id, "role": role,
                "area_ha": round(float(region["area_ha"]), 1),
                "municipality": region["nearest_municipality"],
                "reasons": [READABLE[c] for c in region["categories"].split(",")],
                "draft_water_pct": round(100 * float((values == 1).mean())),
                "draft_land_pct": round(100 * float((values == 0).mean())),
                "lat": round(lat[0], 5), "lon": round(lon[0], 5), "image": name,
            })
    manifest = label_dir / f"{stem}_review_items.json"
    manifest.write_text(json.dumps({"items": items}, indent=1), encoding="utf-8")
    counts = {year: sum(item["year"] == year for item in items) for year in {i["year"] for i in items}}
    print(f"Created {len(items)} review cards: {counts}")


if __name__ == "__main__":
    main()
