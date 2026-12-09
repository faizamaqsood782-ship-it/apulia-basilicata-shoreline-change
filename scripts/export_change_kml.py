"""Export the erosion/accretion lines of plot_change_map.py as KML for Google Earth or Google My Maps.

Same rules as the PNG map: consecutive transects with the same class and rate band form one line along
the ISTAT coastline; red = erosion, green = accretion, width = rate band; grey = no significant change;
dark grey = ports, structures and river mouths (excluded). One folder per class.

Usage:
    python scripts/export_change_kml.py --series landsat_1990_2009 \
        --sectors foggia bat bari brindisi lecce taranto metaponto
Output:
    outputs/maps/change_{series}.kml
"""
from __future__ import annotations

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from pyproj import Transformer

from plot_change_map import BANDS, LABELS, runs, segments

ROOT = Path(__file__).resolve().parents[1]
BAND_TEXT = ["under 1 m/yr", "1-2 m/yr", "2-3 m/yr", "over 3 m/yr"]
KML_COLOUR = {"erosion": "ff2828c6", "accretion": "ff3a8a1b", "stable": "b3c8c8c8", "flagged": "ff7a7a7a"}  # aabbggrr
FOLDERS = [("erosion", "Erosion (significant)"), ("accretion", "Accretion (significant)"),
           ("stable", "No significant change"), ("flagged", "Ports, structures, river mouths (excluded)")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", default="landsat_1990_2009")
    parser.add_argument("--sectors", nargs="+", required=True)
    parser.add_argument("--robust", action="store_true", help="colour only trends robust to the threshold choice")
    args = parser.parse_args()
    df = pd.concat([segments(s, args.series, args.robust) for s in args.sectors], ignore_index=True)
    lines = runs(df)
    to_wgs84 = Transformer.from_crs("EPSG:32633", "EPSG:4326", always_xy=True)

    styles = []
    for cls in ("erosion", "accretion"):
        for b, (_, _, w) in enumerate(BANDS):
            styles.append(f'<Style id="{cls}{b}"><LineStyle><color>{KML_COLOUR[cls]}</color>'
                          f"<width>{1.5 * w + 1:.1f}</width></LineStyle></Style>")
    styles.append(f'<Style id="stable"><LineStyle><color>{KML_COLOUR["stable"]}</color><width>1</width></LineStyle></Style>')
    styles.append(f'<Style id="flagged"><LineStyle><color>{KML_COLOUR["flagged"]}</color><width>1</width></LineStyle></Style>')

    folders = []
    for cls, title in FOLDERS:
        marks = []
        for kind, b, pts in lines:
            if kind != cls:
                continue
            coords = " ".join(f"{lon:.6f},{lat:.6f}" for lon, lat in (to_wgs84.transform(x, y) for x, y in pts))
            length_m = sum(((pts[i + 1][0] - pts[i][0]) ** 2 + (pts[i + 1][1] - pts[i][1]) ** 2) ** 0.5
                           for i in range(len(pts) - 1))
            if cls in ("erosion", "accretion"):
                name, style = f"{cls.capitalize()} {BAND_TEXT[b]}", f"{cls}{b}"
            else:
                name, style = title, cls
            desc = f"{name}; about {length_m:.0f} m of coast; {LABELS.get(args.series, args.series)}"
            marks.append(f"<Placemark><name>{escape(name)}</name><description>{escape(desc)}</description>"
                         f"<styleUrl>#{style}</styleUrl><LineString><tessellate>1</tessellate>"
                         f"<coordinates>{coords}</coordinates></LineString></Placemark>")
        visible = "1" if cls in ("erosion", "accretion") else "0"
        folders.append(f"<Folder><name>{escape(title)} ({len(marks)} stretches)</name><visibility>{visible}</visibility>"
                       + "".join(marks) + "</Folder>")

    title = f"Shoreline change {LABELS.get(args.series, args.series)} - Apulia and Ionian Basilicata"
    kml = ('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
           f"<name>{escape(title)}</name><description>Canny-Otsu shorelines, 100 m transects, linear regression rate "
           "significant at 95%. Red erosion, green accretion; line width = rate band.</description>"
           + "".join(styles) + "".join(folders) + "</Document></kml>")
    out = ROOT / "outputs" / "maps" / f"change_{args.series}{'_robust' if args.robust else ''}.kml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(kml, encoding="utf-8")
    counts = {cls: sum(1 for l in lines if l[0] == cls) for cls, _ in FOLDERS}
    print(out, f"{out.stat().st_size / 1e6:.1f} MB", counts)


if __name__ == "__main__":
    main()
