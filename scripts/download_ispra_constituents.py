"""Download ISPRA yearly tide-constituent PDFs and write a provenance manifest.

Source: https://www.mareografico.it/en/data-archive.html (CC-BY 4.0).
"""
from __future__ import annotations

import csv
import hashlib
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE = "https://www.mareografico.it"
ARCHIVE_PAGE = f"{BASE}/en/data-archive.html"
FILE_IDS = {
    2001: 17, 2002: 18, 2003: 683, 2004: 684, 2005: 685, 2006: 686, 2007: 687,
    2008: 692, 2009: 693, 2010: 694, 2011: 695, 2012: 696, 2013: 697, 2014: 698,
}
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "tide" / "ispra_constituents"
HEADERS = {"User-Agent": "coastal-research-client/1.0"}


def session_key(session: requests.Session) -> str:
    response = session.get(ARCHIVE_PAGE, timeout=60)
    response.raise_for_status()
    match = re.search(r"\bmyK\s*=\s*['\"]?([^'\";\s]+)", response.text)
    if not match:
        raise RuntimeError("Could not find the archive session key on the page.")
    return match.group(1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    with requests.Session() as session:
        session.headers.update(HEADERS)
        key = session_key(session)
        for year, file_id in FILE_IDS.items():
            response = session.get(
                f"{BASE}/APPS/mareo_data.php",
                params={"k": key, "l": "en", "mode": "ARCH", "id": file_id},
                timeout=120,
            )
            response.raise_for_status()
            if not response.content.startswith(b"%PDF"):
                raise RuntimeError(f"{year}: response is not a PDF "
                                   f"({response.headers.get('content-type')}).")
            path = OUT_DIR / f"ispra_tide_constituents_{year}.pdf"
            path.write_bytes(response.content)
            rows.append({
                "year": year,
                "archive_file_id": file_id,
                "file": path.name,
                "bytes": len(response.content),
                "sha256": hashlib.sha256(response.content).hexdigest(),
                "source_page": ARCHIVE_PAGE,
                "license": "CC-BY-4.0",
                "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
            print(f"{year}: {len(response.content) / 1024:.0f} KB")
            time.sleep(1)

    with (OUT_DIR / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} PDFs and manifest.csv")


if __name__ == "__main__":
    main()
