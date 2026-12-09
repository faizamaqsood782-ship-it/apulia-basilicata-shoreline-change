import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from shoreline_checkpoint_app import Store, snap_click

# Chip of 500 m at 1000 px (0.5 m per pixel), sea to the north.
ITEM = {"id": "cp_001", "number": 1, "x": 1000.0, "y": 2000.0, "seaward": [0.0, 1.0],
        "bbox": [750.0, 1750.0, 1250.0, 2250.0], "chip_px": 1000, "image": "bari_cp_001.jpg"}


def test_click_snaps_onto_transect():
    out = snap_click(ITEM, 250, 510, 400)  # 5 m east of the line, 50 m north of centre
    assert out["along_m"] == pytest.approx(50.0)
    assert out["off_line_m"] == pytest.approx(5.0)
    assert (out["x"], out["y"]) == (1000.0, 2050.0)
    assert (out["px"], out["py"]) == (500.0, 400.0)


def test_click_far_from_line_is_rejected():
    with pytest.raises(ValueError):
        snap_click(ITEM, 250, 600, 500)  # 50 m off the line
    with pytest.raises(ValueError):
        snap_click(ITEM, 250, -1, 500)


def test_store_saves_clears_and_rejects(tmp_path):
    meta = {"transect_half_length_m": 250, "image_dir": "data", "items": [ITEM]}
    checkpoints = tmp_path / "cp.json"
    checkpoints.write_text(json.dumps(meta), encoding="utf-8")
    answers = tmp_path / "answers.json"
    store = Store(checkpoints, answers)
    store.save("cp_001", {"status": "point", "px": 500, "py": 600})
    saved = json.loads(answers.read_text(encoding="utf-8"))["answers"]["cp_001"]
    assert saved["along_m"] == pytest.approx(-50.0)
    store.save("cp_001", {"status": "cant_tell"})
    assert Store(checkpoints, answers).state()["answers"]["cp_001"]["status"] == "cant_tell"
    store.save("cp_001", {"status": "clear"})
    assert Store(checkpoints, answers).state()["answers"] == {}
    with pytest.raises(ValueError):
        store.save("cp_999", {"status": "cant_tell"})
    with pytest.raises(ValueError):
        store.save("cp_001", {"status": "delete"})
