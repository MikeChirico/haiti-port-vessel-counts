#!/usr/bin/env python3
"""
Sentinel-1 stage R3: count detections per pass and test them against Sentinel-2.

Counted: detections with score >= --thr (AI2's default 0.7) inside the same count area as the
optical series, outside the static-object mask. Split into open water and dock zone with the
optical pipeline's dock polygons. A pass counts only if the image covers >= 98% of the count area.

Test: same port, same UTC date. Sentinel-1 passes ~10:45 or ~23:00 UTC, Sentinel-2 ~15:30 UTC, so
ships can move in the 5-8 hours between; agreement can't be perfect even for a perfect detector.
  reference A  the optical estimate (exports daily CSV)
  reference B  human counts: the reviewed passes and the labelled images

Output: s1/pass_counts.csv, s1/validation.csv. Run in the `spatial` env.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
OML = HERE.parent
sys.path.insert(0, str(OML))
import combined_detector as cd  # noqa: E402
from export_counts import load_mask  # noqa: E402
from haiti_labels import load_labeled_images  # noqa: E402
from ts_catalog import site_extents  # noqa: E402

THRS = [0.3, 0.5, 0.7, 0.9]


def stats(t, p):
    t, p = np.asarray(t, float), np.asarray(p, float)
    if len(t) < 3:
        return f"n={len(t)}"
    r = np.corrcoef(t, p)[0, 1] if t.std() and p.std() else float("nan")
    return f"n={len(t):3d} ratio={p.sum() / max(t.sum(), 1e-9):4.2f} r={r:5.2f} MAE={np.abs(t - p).mean():4.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thr", type=float, default=0.7)
    ap.add_argument("--no-static", action="store_true")
    args = ap.parse_args()
    ext, mask = site_extents(), load_mask()
    cat = {(r["site"], r["date"], r["sat"], r["absorbit"]): r for r in csv.DictReader(open(HERE / "catalog.csv"))}
    fixed = [(r["site"], float(r["x"]), float(r["y"])) for r in csv.DictReader(open(HERE / "static_s1.csv"))] \
        if (HERE / "static_s1.csv").exists() and not args.no_static else []
    rows, all_det = [], []
    for f in sorted((HERE / "pred").glob("*/*.geojson")):
        site = f.parent.name; e = ext[site]
        date, sat, orb = f.stem.replace(site + "_", "").split("_")
        pred = json.loads(f.read_text())
        a, _, c, _, d, top = tuple(e["transform"])[:6]
        x0, x1, y0, y1 = c, c + a * e["width"], top + d * e["height"], top
        with rasterio.open(HERE / "chips" / site / f"{f.stem}.tif") as r:
            valid = float((r.read(1, window=r.window(x0, y0, x1, y1), boundless=True, fill_value=0) > 0).mean())
        poly = cd.dock_polygon(site, pred["crs_map"])
        row = {"site": site, "date": date, "datetime": cat[(site, date, sat, orb)]["datetime"], "sat": sat,
               "absorbit": orb, "relorbit": cat[(site, date, sat, orb)]["relorbit"],
               "direction": cat[(site, date, sat, orb)]["direction"], "coverage": round(valid, 3)}
        det = []
        for ft in pred["features"]:
            q = ft["properties"]; x, y = q["map_x"], q["map_y"]
            if x0 <= x <= x1 and y0 <= y <= y1 and not any(
                    s == site and math.hypot(x - mx, y - my) <= rad for s, mx, my, rad in mask) and not any(
                    s == site and math.hypot(x - mx, y - my) <= 60 for s, mx, my in fixed):
                all_det.append((site, date, f.stem, x, y, q["score"]))
                det.append((q["score"], poly.contains(Point(x, y))))
        row["n_open"] = sum(s >= args.thr and not k for s, k in det)
        row["n_dock"] = sum(s >= args.thr and k for s, k in det)
        for t in THRS:
            row[f"open_{t}"] = sum(s >= t and not k for s, k in det)
            row[f"all_{t}"] = sum(s >= t for s, _ in det)
        rows.append(row)
    pd.DataFrame(all_det, columns=["site", "date", "stem", "x", "y", "score"]).to_csv(HERE / "detections.csv", index=False)
    s1 = pd.DataFrame(rows); s1.to_csv(HERE / "pass_counts.csv", index=False)
    ok = s1[s1.coverage >= 0.98]
    print(f"{len(s1)} passes, {len(ok)} cover the whole count area")
    print(ok.groupby("site")[["n_open", "n_dock"]].mean().round(2))

    s1d = ok.groupby(["site", "date"])[[f"{k}_{t}" for k in ("open", "all") for t in THRS]].mean().reset_index()
    s2 = pd.read_csv(OML / "exports" / "haiti_ports_vessel_counts_daily.csv")
    s2 = s2[s2.vessels.notna()][["site_id", "date", "vessels", "vessels_open_water"]].rename(columns={"site_id": "site"})
    m = s1d.merge(s2, on=["site", "date"])
    print("\nReference A: optical estimate, same day")
    for site in ["ALL", *ext]:
        x = m if site == "ALL" else m[m.site == site]
        for t in THRS:
            print(f"  {site:20s} score>={t}  open water: {stats(x.vessels_open_water, x[f'open_{t}'])}   all: {stats(x.vessels, x[f'all_{t}'])}")

    human = {}
    for im in load_labeled_images():
        human[(im["site"], im["date"])] = len(im["boxes"])
    for p in json.loads((OML / "timeseries/review_sample/score.json").read_text())["per_pass"]:
        if p["scene"] == "valid":
            human[(p["site"], p["date"])] = p["truth"]
    h = s1d.copy(); h["human"] = [human.get(k) for k in zip(h.site, h.date)]
    h = h[h.human.notna()]; h.to_csv(HERE / "validation.csv", index=False)
    print("\nReference B: human counts on the optical image, same day")
    for site in ["ALL", *ext]:
        x = h if site == "ALL" else h[h.site == site]
        for t in THRS:
            print(f"  {site:20s} score>={t}  {stats(x.human, x[f'all_{t}'])}")
    b = h.merge(s2, on=["site", "date"])
    print("  for scale, the optical estimate on those dates:", stats(b.human, b.vessels))


if __name__ == "__main__":
    main()
