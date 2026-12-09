import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_checkpoints import crossings, nearest_crossing, sample_transect, summarise


def test_crossings_found_between_samples_and_not_across_nodata():
    positions = np.arange(0.0, 8.0)
    classes = np.array([0, 0, 1, 1, 255, 255, 0, 1], dtype=np.uint8)
    assert crossings(classes, positions).tolist() == [1.5, 6.5]


def test_nearest_crossing():
    assert nearest_crossing(np.array([-40.0, 10.0, 90.0]), 20.0) == 10.0
    assert np.isnan(nearest_crossing(np.array([]), 0.0))


def test_transect_on_a_north_facing_coast():
    # 30 m pixels; land in rows 0-9 would be north... build land south (rows 10-19), sea north (rows 0-9).
    raster = np.zeros((20, 20), np.uint8)
    raster[:10, :] = 1
    transform = from_origin(0, 600, 30, 30)  # top edge y = 600, shoreline at y = 300
    classes, positions = sample_transect(raster, transform, 300.0, 280.0, (0.0, 1.0), 100.0)
    found = crossings(classes, positions)
    assert nearest_crossing(found, 0.0) == pytest.approx(20.0, abs=1.0)


def test_summary_signs_and_counts():
    errors = pd.DataFrame({"method": ["a"] * 4, "error_m": [10.0, -10.0, 30.0, np.nan]})
    s = summarise(errors).iloc[0]
    assert s["checkpoints"] == 4 and s["no_crossing"] == 1
    assert s["bias_m"] == pytest.approx(10.0)
    assert s["mae_m"] == pytest.approx(50 / 3)
    assert s["within_15m_pct"] == pytest.approx(200 / 3)
