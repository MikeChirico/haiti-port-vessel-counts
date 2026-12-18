#!/usr/bin/env python3
"""
Time-series stage T1: catalog every Sentinel-2 pass over each port and pick the
clearest ones per month.

Time-series pipeline (optical_ml/):
  T1. ts_catalog.py        -- candidate passes + AOI cloud screening -> selection (this script)
  T2. fetch_l1c.py --scenes timeseries/selected.csv   -- L1C chips for the AI2 detector
  T3. ts_fetch_bands.py    -- L2A dock-zone bands for the water-flip detector
  T4. predict_ai2_s2.py --chips-dir timeseries/chips --out-dir timeseries/pred_ai2
  T5. ts_count.py          -- combined detector counts per pass, monthly aggregation

Count area = the exact crop the detector was validated on (the labeled-image extent per
site, from haiti_labels.py), so the time series measures the same thing as the scores.

Screening: tile-level eo:cloud_cover < --max-tile-cloud as a cheap prefilter, then the
L2A Scene Classification Layer is read over the count area itself, and a pass is usable
if >= --min-clear of the area is valid and not cloud, shadow or cirrus (SCL classes
0,1,3,8,9,10 excluded). The same acquisition can appear under several tiles or processing
versions; each (site, date, platform) is kept once, using the clearest copy. Up to
--per-month passes are selected per site-month, clearest first.

Caveats:
  - Months with no usable pass get no estimate; they are not treated as zero ships.
  - Thin haze can pass SCL as clear.

Output: timeseries/catalog.csv (every screened candidate), timeseries/selected.csv.
Resumable: SCL results are cached in timeseries/scl_cache.json.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds

from haiti_labels import acquisition_key, load_labeled_images

HERE = Path(__file__).parent
TS = HERE / "timeseries"
SEARCH = "https://earth-search.aws.element84.com/v1/search"
BAD_SCL = [0, 1, 3, 8, 9, 10]


def site_extents():
    ext = {}
    for im in load_labeled_images(dedupe=False):
        ext[im["site"]] = {"crs": im["crs"], "transform": im["transform"], "width": im["width"], "height": im["height"]}
    return ext


def search(bbox, start, end, max_cloud):
    """One request per calendar quarter, each a single page: Earth Search's second results page started
    returning "Internal server error" (2026-12-10), so the search never pages."""
    import time
    import pandas as pd
    items = []
    edges = [pd.Timestamp(start[:10])] + list(pd.date_range(start[:10], end[:10], freq="QS")[1:]) + [pd.Timestamp(end[:10]) + pd.Timedelta(days=1)]
    for a, b in zip(edges[:-1], edges[1:]):
        body = {"collections": ["sentinel-2-l2a"], "bbox": bbox, "limit": 500,
                "datetime": f"{a:%Y-%m-%d}T00:00:00Z/{b - pd.Timedelta(seconds=1):%Y-%m-%dT%H:%M:%S}Z",
                "query": {"eo:cloud_cover": {"lt": max_cloud}}}
        for k in range(5):
            r = requests.post(SEARCH, json=body, timeout=120)
            if r.ok:
                break
            time.sleep(10 * (k + 1))
        r.raise_for_status(); r = r.json()
        if r.get("numberMatched", 0) > len(r["features"]):
            raise RuntimeError(f"{a:%Y-%m-%d}: {r['numberMatched']} matches but only {len(r['features'])} returned")
        items += r["features"]
    return items


def aoi_clear_frac(scl_href, ext):
    a, _, c, _, e, f = ext["transform"]
    dst = np.zeros((ext["height"] // 2, ext["width"] // 2), dtype=np.uint8)  # 20 m grid, like SCL
    dst_t = rasterio.Affine(a * 2, 0, c, 0, e * 2, f)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(scl_href) as src:
            # read only the AOI window (+margin); reproject() on the whole band would pull the full tile
            l, b, r, t = transform_bounds(ext["crs"], src.crs, c, f + e * ext["height"], c + a * ext["width"], f)
            win = rasterio.windows.from_bounds(l - 100, b - 100, r + 100, t + 100, src.transform).round_offsets().round_lengths()
            arr = src.read(1, window=win, boundless=True, fill_value=0)
            reproject(arr, dst, src_transform=src.window_transform(win), src_crs=src.crs, dst_transform=dst_t,
                      dst_crs=ext["crs"], resampling=Resampling.nearest, src_nodata=None, dst_nodata=0)
    return float((~np.isin(dst, BAD_SCL)).mean()), float((dst == 0).mean())


def main():
    global TS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2023-10-01")
    ap.add_argument("--end", default="2026-09-30")
    ap.add_argument("--max-tile-cloud", type=float, default=70)
    ap.add_argument("--min-clear", type=float, default=0.85)
    ap.add_argument("--per-month", type=int, default=4, help="max passes per site-month; 0 = every clear pass")
    ap.add_argument("--out-dir", type=Path, default=TS, help="where catalog.csv / selected.csv / scl_cache.json go")
    args = ap.parse_args()
    TS = args.out_dir
    TS.mkdir(exist_ok=True)
    cache_path = TS / "scl_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    rows, failed = [], []
    for site, ext in site_extents().items():
        a, _, c, _, e, f = ext["transform"]
        bounds = (c, f + e * ext["height"], c + a * ext["width"], f)
        bbox = list(transform_bounds(ext["crs"], "EPSG:4326", *bounds))
        items = search(bbox, f"{args.start}T00:00:00Z", f"{args.end}T23:59:59Z", args.max_tile_cloud)
        print(f"{site}: {len(items)} candidate items (tile cloud < {args.max_tile_cloud}%)")
        for n, it in enumerate(items, 1):
            key = f"{site}|{it['id']}"
            base = {"site": site, "date": it["properties"]["datetime"][:10], "item_id": it["id"],
                    "acq": acquisition_key(it["id"]), "tile_cloud": it["properties"].get("eo:cloud_cover")}
            if cache.get(key) is None:  # not yet screened, or a failed read from an older run: (re)try
                try:
                    cache[key] = aoi_clear_frac(it["assets"]["scl"]["href"], ext)
                except Exception as ex:
                    # Don't cache failures (fixed 2026-11-06: a transient HTTP error used to be cached
                    # as None forever and the pass silently dropped). Record it as unscreened instead.
                    print(f"  SCL read failed {it['id']}: {ex}")
                    failed.append({**base, "aoi_clear": "", "aoi_nodata": ""})
                    cache.pop(key, None)
                    continue
                if n % 25 == 0:
                    cache_path.write_text(json.dumps(cache))
                    print(f"  {n}/{len(items)}")
            clear, nodata = cache[key]
            rows.append({**base, "aoi_clear": round(clear, 4), "aoi_nodata": round(nodata, 4)})
        cache_path.write_text(json.dumps(cache))

    # one row per acquisition (site, date, platform): keep the clearest copy
    best = {}
    for r in rows:
        k = (r["site"], r["date"], r["acq"].split("_")[0])
        if k not in best or r["aoi_clear"] > best[k]["aoi_clear"]:
            best[k] = r
    uniq = sorted(best.values(), key=lambda r: (r["site"], r["date"]))
    # passes whose cloud check failed this run (and have no screened copy) are listed unscreened
    screened = {(r["site"], r["date"], r["acq"].split("_")[0]) for r in uniq}
    unscreened = [r for r in failed if (r["site"], r["date"], r["acq"].split("_")[0]) not in screened]
    with open(TS / "catalog.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(uniq[0]))
        w.writeheader(); w.writerows(sorted(uniq + unscreened, key=lambda r: (r["site"], r["date"])))
    (TS / "catalog_meta.json").write_text(json.dumps({
        "start": args.start, "end": args.end, "min_clear": args.min_clear, "max_nodata": 0.01,
        "per_month": args.per_month, "max_tile_cloud": args.max_tile_cloud,
        "unscreened": len(unscreened)}, indent=1))
    if unscreened:
        print(f"WARNING: {len(unscreened)} pass(es) could not be cloud-screened (listed with blank aoi_clear); "
              "re-run to retry them")

    by_month = defaultdict(list)
    for r in uniq:
        if r["aoi_clear"] >= args.min_clear and r["aoi_nodata"] < 0.01:
            by_month[(r["site"], r["date"][:7])].append(r)
    selected = []
    for k, rs in sorted(by_month.items()):
        rs = sorted(rs, key=lambda r: -r["aoi_clear"])
        selected += rs[: args.per_month] if args.per_month > 0 else rs
    selected.sort(key=lambda r: (r["site"], r["date"]))
    with open(TS / "selected.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(selected[0]))
        w.writeheader(); w.writerows(selected)

    y0, y1 = int(args.start[:4]), int(args.end[:4])
    months = [f"{y}-{m:02d}" for y in range(y0, y1 + 1) for m in range(1, 13)
              if args.start[:7] <= f"{y}-{m:02d}" <= args.end[:7]]
    print(f"\n{len(uniq)} unique acquisitions screened, {len(selected)} selected")
    for site in sorted({r["site"] for r in uniq}):
        n = [len([r for r in selected if r["site"] == site and r["date"].startswith(m)]) for m in months]
        print(f"  {site:20s} selected={sum(n):3d}  months with 0 usable passes: {sum(x == 0 for x in n)}/{len(months)}")


if __name__ == "__main__":
    main()
