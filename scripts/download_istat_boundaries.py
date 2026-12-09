"""Download and safely extract ISTAT generalized administrative boundaries."""
from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

YEAR = 2026
NAME = f"Limiti0101{YEAR}_g"
URL = f"https://www.istat.it/storage/cartografia/confini_amministrativi/generalizzati/{YEAR}/{NAME}.zip"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "boundaries" / f"istat_{YEAR}"
MAX_EXTRACTED_BYTES = 1_000_000_000


def safe_extract(archive: Path, target: Path) -> int:
    root = target.resolve()
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if sum(item.file_size for item in members) > MAX_EXTRACTED_BYTES:
            raise RuntimeError("Archive expands beyond the allowed size.")
        for item in members:
            destination = (root / item.filename).resolve()
            if root != destination and root not in destination.parents:
                raise RuntimeError(f"Unsafe path in archive: {item.filename}")
        bundle.extractall(root)
        return len(members)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    archive = OUT_DIR / f"{NAME}.zip"
    digest = hashlib.sha256()
    with requests.get(URL, stream=True, timeout=120,
                      headers={"User-Agent": "coastal-research-client/1.0"}) as response:
        response.raise_for_status()
        with archive.open("wb") as handle:
            for chunk in response.iter_content(1024 * 1024):
                handle.write(chunk)
                digest.update(chunk)
    count = safe_extract(archive, OUT_DIR)
    manifest = {
        "source": URL, "file": archive.name, "bytes": archive.stat().st_size,
        "sha256": digest.hexdigest(), "extracted_entries": count,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
