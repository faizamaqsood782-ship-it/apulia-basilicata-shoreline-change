import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from label_review_app import IMAGE_NAME, Store


def make_store(tmp_path):
    items = tmp_path / "items.json"
    items.write_text(json.dumps({"items": [{"id": "2024-1"}, {"id": "2018-2"}]}), encoding="utf-8")
    return Store(items, tmp_path / "decisions.json"), items


def test_decisions_persist_and_can_change(tmp_path):
    store, items = make_store(tmp_path)
    store.save("2024-1", "water")
    store.save("2024-1", "keep")
    reloaded = Store(items, tmp_path / "decisions.json")
    assert reloaded.state()["decisions"] == {"2024-1": "keep"}


@pytest.mark.parametrize("item_id, decision", [("9999-1", "keep"), ("2024-1", "delete")])
def test_invalid_decisions_are_rejected(tmp_path, item_id, decision):
    store, _ = make_store(tmp_path)
    with pytest.raises(ValueError):
        store.save(item_id, decision)
    assert not (tmp_path / "decisions.json").exists()


def test_store_accepts_a_list_of_items(tmp_path):
    store = Store([{"id": "foggia/2024-1"}], tmp_path / "d.json")
    store.save("foggia/2024-1", "keep")
    assert store.state()["decisions"] == {"foggia/2024-1": "keep"}


@pytest.mark.parametrize("name, allowed", [("2024_14.png", True), ("foggia/2024_14.png", True),
                                           ("../secret.png", False), ("foggia/../secret.png", False),
                                           ("2024_14.png.exe", False)])
def test_only_review_images_can_be_served(name, allowed):
    assert bool(IMAGE_NAME.fullmatch(name)) is allowed
