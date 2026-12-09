"""Baselines and accuracy measures for water/land maps. Needs numpy, scipy and scikit-image only.

Label convention everywhere: 0 = land, 1 = water, 255 = not evaluated.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.feature import canny
from skimage.filters import threshold_otsu

NODATA = 255


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """NDWI clipped to [-1, 1]. Landsat surface reflectance can be slightly negative over dark
    water, which pushes the raw ratio far outside that range (to about -16 and +5 at Bari)."""
    green, nir = green.astype(np.float32), nir.astype(np.float32)
    total = green + nir
    out = np.zeros_like(total)
    np.divide(green - nir, total, out=out, where=total != 0)
    return np.clip(out, -1.0, 1.0)


def ndwi_otsu(index: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float]:
    """Global Otsu threshold on NDWI; water where NDWI is above it."""
    threshold = float(threshold_otsu(index[valid]))
    return _classify(index, valid, threshold), threshold


def canny_otsu(index: np.ndarray, valid: np.ndarray, sigma: float = 1.0, edge_buffer_px: int = 1,
               low_quantile: float = 0.90, high_quantile: float = 0.95,
               region: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Canny edges on NDWI pick the pixels near water edges; Otsu on those pixels sets the threshold
    (Donchyts et al. 2016, the usual Earth Engine form of Canny-Otsu). Canny's hysteresis
    thresholds are gradient quantiles, so only the strongest edges are used; scikit-image's
    absolute defaults marked a quarter of the Bari scene as edges.

    `region` limits which edges set the threshold (e.g. a strip along the coast). Without it,
    inland field edges dominated the Landsat 5 scenes and gave thresholds inside the land range."""
    edges = canny(index, sigma=sigma, low_threshold=low_quantile, high_threshold=high_quantile,
                  use_quantiles=True, mask=valid)
    near_edge = ndimage.binary_dilation(edges, iterations=edge_buffer_px) & valid
    if region is not None:
        near_edge &= region
    if near_edge.sum() < 100:
        raise ValueError("Too few edge pixels for Canny-Otsu")
    threshold = float(threshold_otsu(index[near_edge]))
    return _classify(index, valid, threshold), threshold


def _classify(index: np.ndarray, valid: np.ndarray, threshold: float) -> np.ndarray:
    out = np.full(index.shape, NODATA, dtype=np.uint8)
    out[valid] = (index[valid] > threshold).astype(np.uint8)
    return out


def per_class_metrics(prediction: np.ndarray, reference: np.ndarray, region: np.ndarray) -> dict[str, float]:
    """Accuracy, then precision, recall, F1 (= Dice) and IoU for land and water, and mIoU."""
    use = region & (reference != NODATA) & (prediction != NODATA)
    p, r = prediction[use] == 1, reference[use] == 1
    counts = {"water": ((p & r).sum(), (p & ~r).sum(), (~p & r).sum()),
              "land": ((~p & ~r).sum(), (~p & r).sum(), (p & ~r).sum())}
    out = {"pixels": int(use.sum()), "accuracy": float((p == r).mean()) if use.any() else float("nan")}
    for name, (tp, fp, fn) in counts.items():
        tp, fp, fn = float(tp), float(fp), float(fn)
        out[f"precision_{name}"] = tp / (tp + fp) if tp + fp else float("nan")
        out[f"recall_{name}"] = tp / (tp + fn) if tp + fn else float("nan")
        out[f"f1_{name}"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
        out[f"iou_{name}"] = tp / (tp + fp + fn) if tp + fp + fn else float("nan")
    out["miou"] = (out["iou_water"] + out["iou_land"]) / 2
    return out


def sea_only(label: np.ndarray) -> np.ndarray:
    """Copy of the label where only the largest water body (the sea) stays water."""
    components, n = ndimage.label(label == 1)
    out = label.copy()
    if n:
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        out[(label == 1) & (components != sizes.argmax())] = 0
    return out


def boundary(label: np.ndarray) -> np.ndarray:
    """Water pixels that touch a land pixel (4-neighbourhood)."""
    water, land = label == 1, label == 0
    touches_land = np.zeros_like(water)
    touches_land[1:, :] |= land[:-1, :]
    touches_land[:-1, :] |= land[1:, :]
    touches_land[:, 1:] |= land[:, :-1]
    touches_land[:, :-1] |= land[:, 1:]
    return water & touches_land


def coastal_strip(reference: np.ndarray, width_px: int) -> np.ndarray:
    """Pixels within width_px of the reference water/land boundary."""
    return ndimage.distance_transform_edt(~boundary(reference)) <= width_px


def boundary_distances(prediction: np.ndarray, reference: np.ndarray, region: np.ndarray,
                       pixel_size_m: float) -> dict[str, float]:
    """Distance from each predicted boundary pixel to the nearest reference boundary pixel, and back."""
    ref_b, pred_b = boundary(reference), boundary(prediction)
    to_ref = ndimage.distance_transform_edt(~ref_b) * pixel_size_m
    to_pred = ndimage.distance_transform_edt(~pred_b) * pixel_size_m
    forward, backward = to_ref[pred_b & region], to_pred[ref_b & region]
    both = np.concatenate([forward, backward])
    if both.size == 0:
        return {"boundary_mean_m": float("nan"), "boundary_median_m": float("nan"),
                "boundary_p90_m": float("nan"), "boundary_within_1px": float("nan")}
    return {"boundary_mean_m": float(both.mean()), "boundary_median_m": float(np.median(both)),
            "boundary_p90_m": float(np.percentile(both, 90)),
            "boundary_within_1px": float((both <= pixel_size_m * 1.5).mean())}
