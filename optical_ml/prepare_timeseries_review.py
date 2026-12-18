#!/usr/bin/env python3
"""
Time-series stage T7: draw a stratified sample of time-series passes and stage it for
review in sar_pipeline/review_tool.py, to get independent ground truth for the 3-year
monthly estimate.

Sample (per site, seeded, excluding acquisitions already human-labeled in
SAR_validation / SAR_validation_pairs):
  high    the --n-extreme highest-count passes (pipeline total), at most one per month
  low     the --n-extreme lowest-count passes, at most one per month (random tie-break)
  random  --n-random passes drawn evenly across the six half-year periods

Review-tool inputs, under timeseries/review_sample/:
  detections/<site>/<item_id>_docked.geojson
      every detection the time series COUNTED for that pass (timeseries/pass_detections,
      source ai2 | water_flip), followed by one kind="scene" item covering the whole
      count area. Mark each detection Valid/Invalid, then on the scene check flag every
      missed ship (a) and mark it Valid once the pass is fully checked. Together that
      gives per-pass precision AND recall, including on zero-detection days.
  bands/<site>/<item_id>.tif
      L2A blue, green, red (Earth Search COGs, windowed) over the count area + MARGIN_M,
      so crops near the edge and zoomed-out views aren't blank. (The tool's default
      imagery, validation/s2_bands, only covers the dock zones.)
  review_data/
      review_state.json / manual_additions.geojson for THIS campaign only, kept out of
      the production sar_pipeline/review_data/ set.
  manifest.csv
      stratum and pipeline counts per pass, for scoring afterwards.

Not blind: the reviewer sees the detections, which is the tool's design (confirm/reject
plus add misses). Anchoring bias is mainly a risk for borderline small boats.

Usage (rslearn env):  python prepare_timeseries_review.py
Then (spatial env), from sar_pipeline/: the command printed at the end.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.windows import Window, from_bounds

from haiti_labels import acquisition_key, load_labeled_images

HERE = Path(__file__).parent
TS = HERE / "timeseries"
OUT = TS / "review_sample"
ITEM_URL = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/"
MARGIN_M = 1500  # >= review_tool's max zoom-out radius, so edge crops stay filled
PERIODS = [("2023-10", "2024-03"), ("2024-04", "2024-09"), ("2024-10", "2025-03"),
           ("2025-04", "2025-09"), ("2025-10", "2026-03"), ("2026-04", "2026-09")]


def pick_extreme(rows, n, highest, rng):
    rows = rows[:]
    rng.shuffle(rows)  # random tie-break among equal counts
    rows.sort(key=lambda r: r["total"], reverse=highest)
    out, months = [], set()
    for r in rows:
        if r["date"][:7] not in months:
            out.append(r); months.add(r["date"][:7])
        if len(out) == n:
            break
    return out


def pick_random(rows, n, rng):
    per = [[r for r in rows if a <= r["date"][:7] <= b] for a, b in PERIODS]
    quota = [n // len(PERIODS)] * len(PERIODS)
    for i in rng.sample(range(len(PERIODS)), n % len(PERIODS)):
        quota[i] += 1
    return [r for rs, q in zip(per, quota) for r in rng.sample(rs, min(q, len(rs)))]


def fetch_rgb(item_id, ext, out_path):
    item = requests.get(ITEM_URL + item_id, timeout=60).json()
    a, _, c, _, e, f = ext["transform"]
    bounds = (c - MARGIN_M, f + e * ext["height"] - MARGIN_M, c + a * ext["width"] + MARGIN_M, f + MARGIN_M)
    bands, profile = [], None
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for key in ("blue", "green", "red"):
            with rasterio.open(item["assets"][key]["href"]) as src:
                if str(src.crs) != ext["crs"]:
                    raise ValueError(f"{item_id}: CRS {src.crs} != {ext['crs']}")
                w = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
                bands.append(src.read(1, window=w, boundless=True, fill_value=0))
                profile = dict(driver="GTiff", width=int(w.width), height=int(w.height), count=3, dtype=bands[-1].dtype,
                               crs=src.crs, transform=src.window_transform(w), compress="deflate", nodata=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(np.stack(bands))
        dst.descriptions = ("blue", "green", "red")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-extreme", type=int, default=5)
    ap.add_argument("--n-random", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261008)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    labeled = load_labeled_images(dedupe=False)
    done = {(i["site"], acquisition_key(i["item_id"])) for i in labeled}
    ext = {i["site"]: i for i in labeled}
    passes = [dict(r, total=int(r["n_open"]) + int(r["n_docked"] or 0))
              for r in csv.DictReader(open(TS / "pass_counts.csv"))]

    sample = []
    for site in ["port_au_prince_main", "port_lafito", "cap_haitien_port"]:
        pool = [r for r in passes if r["site"] == site and (site, acquisition_key(r["item_id"])) not in done]
        hi = pick_extreme(pool, args.n_extreme, True, rng)
        rest = [r for r in pool if r not in hi]
        lo = pick_extreme(rest, args.n_extreme, False, rng)
        rest = [r for r in rest if r not in lo]
        rd = pick_random(rest, args.n_random, rng)
        sample += [dict(r, stratum=s) for s, rs in (("high", hi), ("low", lo), ("random", rd)) for r in rs]
    sample.sort(key=lambda r: (r["site"], r["date"]))

    rows = []
    for n, r in enumerate(sample, 1):
        site, item_id = r["site"], r["item_id"]
        tif = OUT / "bands" / site / f"{item_id}.tif"
        try:
            if not tif.exists():
                fetch_rgb(item_id, ext[site], tif)
        except Exception as ex:  # isolate per pass
            print(f"[{n}/{len(sample)}] FAILED {site} {item_id}: {ex}")
            continue
        acq = acquisition_key(item_id)
        det = json.loads((TS / "pass_detections" / site / f"{site}_{r['date']}_{acq}.geojson").read_text())
        im = ext[site]
        a, _, c, _, e, f = im["transform"]
        cx, cy = c + a * im["width"] / 2, f + e * im["height"] / 2
        lon, lat = Transformer.from_crs(im["crs"], "EPSG:4326", always_xy=True).transform(cx, cy)
        feats = []
        for ft in det["features"]:
            q = ft["properties"]
            feats.append({"type": "Feature", "geometry": ft["geometry"],
                          "properties": {"site": site, "item_id": item_id, "date": r["date"],
                                         "area_px": q.get("area_px"), "bbox_w_px": q.get("bbox_w_px"),
                                         "bbox_h_px": q.get("bbox_h_px"), "source": q["source"]}})
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                      "properties": {"site": site, "item_id": item_id, "date": r["date"], "kind": "scene",
                                     "view_radius_m": max(im["width"], im["height"]) * a / 2 + 50}})
        out = OUT / "detections" / site / f"{item_id}_docked.geojson"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
        rows.append({"site": site, "date": r["date"], "item_id": item_id, "stratum": r["stratum"],
                     "pipeline_open": r["n_open"], "pipeline_docked": r["n_docked"], "pipeline_total": r["total"],
                     "dock_usable": r["dock_usable"]})
        print(f"[{n}/{len(sample)}] {site} {r['date']} {r['stratum']:6s} pipeline={r['total']}")

    (OUT / "review_data").mkdir(parents=True, exist_ok=True)
    with open(OUT / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    by = defaultdict(lambda: defaultdict(int))
    for r in rows:
        by[r["site"]][r["stratum"]] += 1
    n_det = sum(r["pipeline_total"] for r in rows)
    print(f"\n{len(rows)} passes staged ({n_det} detections + {len(rows)} scene checks = {n_det + len(rows)} queue items)")
    for s, d in by.items():
        print(f"  {s:20s} {dict(d)}")
    print("\nLaunch (from sar_pipeline/, `conda activate spatial`):\n  python review_tool.py "
          f"--detections-dir {OUT / 'detections'} --bands-dir {OUT / 'bands'} "
          f"--review-data-dir {OUT / 'review_data'} --canvas-size 900")


if __name__ == "__main__":
    main()
