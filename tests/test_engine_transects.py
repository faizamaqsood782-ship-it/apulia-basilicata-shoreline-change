import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from engine_transects import chain_offsets, flag_outliers, pair_offset


def test_outlier_flagged_in_input_order():
    times = pd.date_range("2019-01-01", periods=30, freq="10D", tz="UTC")
    positions = np.full(30, -1000.0) + np.random.default_rng(0).normal(0, 3, 30)
    positions[12] = -1150.0                       # a 150 m spike
    shuffled = np.random.default_rng(1).permutation(30)
    flags = flag_outliers(times[shuffled], positions[shuffled])
    assert flags.sum() == 1
    assert shuffled[np.flatnonzero(flags)[0]] == 12


def test_offsets_chain_back_to_sentinel2():
    rows = []
    months = pd.date_range("2016-01-15", periods=40, freq="MS", tz="UTC")
    for transect in range(1, 6):
        for m in months:
            truth = -1000.0 - 0.1 * transect
            rows.append({"transect": transect, "time": m, "sensor": "sentinel_2", "position": truth, "outlier": False})
            rows.append({"transect": transect, "time": m, "sensor": "landsat_8", "position": truth + 20, "outlier": False})
            rows.append({"transect": transect, "time": m, "sensor": "landsat_7", "position": truth + 35, "outlier": False})
    df = pd.DataFrame(rows)
    assert pair_offset(df, "landsat_8", "sentinel_2") == (pytest.approx(20.0), 200)
    table = chain_offsets(df).set_index("sensor")
    assert table.loc["landsat_8", "offset_vs_s2_m"] == pytest.approx(20.0)
    assert table.loc["landsat_7", "offset_vs_s2_m"] == pytest.approx(35.0)   # 15 vs L8, plus L8's 20


def test_too_few_shared_months_gives_no_offset():
    df = pd.DataFrame({"transect": [1, 1], "time": pd.to_datetime(["2016-01-01", "2016-01-02"], utc=True),
                       "sensor": ["landsat_8", "sentinel_2"], "position": [-990.0, -1000.0], "outlier": [False, False]})
    offset, pairs = pair_offset(df, "landsat_8", "sentinel_2")
    assert np.isnan(offset) and pairs == 1
