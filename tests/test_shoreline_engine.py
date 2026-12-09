import sys
from pathlib import Path

import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from shoreline_engine import extract_shoreline, zone_windows


def ramp_scene(edge_col: float = 30.4):
    """NDWI rising from land (west, -0.5) to sea (east, +0.5) through a smooth edge at a fractional column."""
    cols = np.arange(60)[None, :].repeat(60, axis=0).astype(np.float32)
    index = np.tanh(cols - edge_col) * 0.5
    return index


def test_shoreline_is_sub_pixel():
    index = ramp_scene(30.4)
    transform = from_origin(0, 600, 10, 10)      # 10 m pixels, x = 10 * (col + 0.5)
    valid = np.ones_like(index, bool)
    zone = box(0, 0, 600, 600)
    lines, threshold, clear = extract_shoreline(index, valid, valid, transform, zone, 100, min_body_m2=10_000)
    assert clear == 1.0
    xs = np.array([x for line in lines.geoms for x, _ in line.coords])
    expected = 10 * (30.4 + np.arctanh(threshold / 0.5) + 0.5)
    assert np.allclose(xs, expected, atol=0.5)      # within 0.5 m: sub-pixel, not a pixel edge


def test_clear_fraction_and_cloud_gap():
    index = ramp_scene(30.0)
    transform = from_origin(0, 600, 10, 10)
    valid = np.ones_like(index, bool)
    valid[20:30, :] = False                      # a cloud band across the shore
    lines, _, clear = extract_shoreline(index, valid, np.ones_like(valid), transform, box(0, 0, 600, 600), 50,
                                        min_body_m2=10_000)
    assert clear == pytest.approx(50 / 60)
    assert len(lines.geoms) == 2                 # the shoreline breaks at the cloud, both halves kept


def test_inland_water_not_reaching_the_sea_is_ignored():
    index = ramp_scene(40.0)                     # sea east of column 40
    index[10:50, 5:20] = 0.5                     # a large flooded field well inland
    transform = from_origin(0, 600, 10, 10)
    valid = np.ones_like(index, bool)
    seed = np.zeros_like(valid)
    seed[:, 55:] = True                          # open sea far offshore
    lines, _, _ = extract_shoreline(index, valid, valid, transform, box(0, 0, 600, 600), 50,
                                    min_body_m2=10_000, sea_seed=seed)
    xs = np.array([x for line in lines.geoms for x, _ in line.coords])
    assert xs.min() > 350                         # only the real shoreline near x = 405 m


def test_offshore_dark_patch_is_not_land():
    index = ramp_scene(20.0)                     # sea east of column 20
    index[5:55, 40:55] = -0.5                    # a large patch of open water below the threshold
    transform = from_origin(0, 600, 10, 10)
    valid = np.ones_like(index, bool)
    land_seed = np.zeros_like(valid)
    land_seed[:, :5] = True                      # well inland
    lines, _, _ = extract_shoreline(index, valid, valid, transform, box(0, 0, 600, 600), 50,
                                    min_body_m2=10_000, land_seed=land_seed)
    xs = np.array([x for line in lines.geoms for x, _ in line.coords])
    assert xs.max() < 300                         # only the real shoreline near x = 205 m


def test_small_islet_makes_no_shoreline():
    index = ramp_scene(30.0)
    index[10:13, 45:48] = -0.5                   # a 3 x 3 pixel breakwater out at sea
    transform = from_origin(0, 600, 10, 10)
    valid = np.ones_like(index, bool)
    lines, _, _ = extract_shoreline(index, valid, valid, transform, box(0, 0, 600, 600), 50, min_body_m2=10_000)
    xs = np.array([x for line in lines.geoms for x, _ in line.coords])
    assert xs.max() < 400                         # nothing traced round the islet at x of about 460


def test_only_blocks_touching_the_zone():
    windows = zone_windows(2048, 1024, 0.0, 1024 * 10.0, 10.0, box(0, 0, 3000, 3000))
    assert windows == [(0, 512, 512, 512)]
