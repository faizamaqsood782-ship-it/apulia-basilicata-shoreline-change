import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from segmentation_eval import (boundary, boundary_distances, canny_otsu, coastal_strip, ndwi, ndwi_otsu,
                               per_class_metrics)


def scene():
    """Left half land (NDWI -0.4), right half water (NDWI 0.5), with noise."""
    rng = np.random.default_rng(0)
    index = np.where(np.arange(60)[None, :] < 30, -0.4, 0.5) + rng.normal(0, 0.02, (60, 60))
    reference = (np.arange(60)[None, :] >= 30).repeat(60, axis=0).astype(np.uint8)
    return index.astype(np.float32), reference


def test_ndwi_handles_zero_sum():
    out = ndwi(np.array([[0, 3]]), np.array([[0, 1]]))
    assert out.tolist() == [[0.0, 0.5]]


def test_baselines_recover_clean_scene():
    index, reference = scene()
    valid = np.ones_like(reference, bool)
    for method in (ndwi_otsu, canny_otsu):
        pred, threshold = method(index, valid)
        assert -0.4 < threshold < 0.5
        # Otsu bins the histogram, so a pixel or two at the edge of a mode may flip.
        assert (pred == reference).mean() > 0.998


def test_metrics_perfect_and_one_error():
    _, reference = scene()
    region = np.ones_like(reference, bool)
    perfect = per_class_metrics(reference, reference, region)
    assert perfect["miou"] == 1.0 and perfect["f1_land"] == 1.0
    pred = reference.copy()
    pred[0, 0] = 1  # one land pixel called water
    m = per_class_metrics(pred, reference, region)
    assert m["recall_land"] == pytest.approx(1 - 1 / 1800)
    assert m["precision_water"] == pytest.approx(1800 / 1801)


def test_nodata_is_ignored():
    _, reference = scene()
    pred = reference.copy()
    pred[:, :5] = 255
    m = per_class_metrics(pred, reference, np.ones_like(reference, bool))
    assert m["pixels"] == 60 * 55 and m["accuracy"] == 1.0


def test_boundary_shift_is_measured():
    _, reference = scene()
    shifted = np.roll(reference, 2, axis=1)
    shifted[:, :2] = 0
    region = coastal_strip(reference, 10)
    assert boundary(reference)[:, 30].all()
    d = boundary_distances(shifted, reference, region, 30.0)
    assert d["boundary_median_m"] == pytest.approx(60.0)
