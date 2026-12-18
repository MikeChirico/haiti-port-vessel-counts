#!/usr/bin/env python3
"""
Sentinel-1 stage R1: fetch a port-sized crop of EVERY Sentinel-1 acquisition.

Sentinel-1 pipeline (optical_ml/s1/):
  R1. fetch_s1.py     -- catalogue + port crops (this script)
  R2. predict_s1.py   -- AI2 Sentinel-1 vessel detector

Source: Microsoft Planetary Computer `sentinel-1-grd` (IW GRDH, VV+VH), no login. Only the
port window is read from each scene, so nothing is downloaded whole. Crops are raw GRD
amplitude DN (what AI2's detector was trained on), warped with the scene's ground control
points to the same 10 m UTM grid as the optical count areas, plus a margin.

One crop per site, satellite and absolute orbit. Where a port sits on the seam between two
consecutive slices, the slices are merged.

Completeness: Planetary Computer does not hold every acquisition. catalog.csv also lists the
acquisitions that ASF has and Planetary Computer lacks (source = "asf_only"); they have no crop.

Fetch starts before the first count date because the detector also needs an image of the same
place from 30-90 days earlier.

Output: s1/catalog.csv, s1/chips/<site>/<site>_<date>_<sat>_<absorbit>.tif (bands vv, vh).
Resumable. Run in the `spatial` env.
"""
import argparse
import csv
import math
import re
import threading
import time
from collections import defaultdict
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

import numpy as np
import rasterio
import requests
from rasterio.control import GroundControlPoint
from rasterio.enums import Resampling
from rasterio.transform import GCPTransformer
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ts_catalog import site_extents  # noqa: E402

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-grd"
ASF = "https://api.daac.asf.alaska.edu/services/search/param"
PAD = 64       # px of context around the count area
SEA_ELLIPSOID_M = -25.0  # sea surface relative to the WGS84 ellipsoid around Haiti (approx.)
MIN_SIZE = 512  # the detector's patch size
_tok = {"t": 0, "v": None}
_lock = threading.Lock()


def token():
    with _lock:
        # tokens come from a shared cache, so a new one may be about to expire: use its stated expiry
        if time.time() > _tok["t"] - 90:
            r = requests.get(TOKEN, timeout=60).json()
            _tok["v"] = r["token"]
            _tok["t"] = datetime.fromisoformat(r["msft:expiry"].replace("Z", "+00:00")).timestamp()
        return _tok["v"]


def grid(ext):
    a, _, c, _, e, f = tuple(ext["transform"])[:6]
    w, h = (max(MIN_SIZE, n + 2 * PAD) for n in (ext["width"], ext["height"]))
    ox, oy = (w - ext["width"]) // 2, (h - ext["height"]) // 2
    return rasterio.Affine(a, 0, c - ox * a, 0, e, f - oy * e), w, h


def key_of(name):
    """S1A_IW_GRDH_1SDV_<start>_<stop>_<absorbit>_... -> (satellite, absolute orbit, start)"""
    m = re.match(r"(S1[A-D])_IW_GRDH_1SDV_(\d{8}T\d{6})_\d{8}T\d{6}_(\d{6})", name)
    return (m[1], m[3], m[2]) if m else None


def pc_search(bbox, start, end):
    items, url = [], STAC
    body = {"collections": ["sentinel-1-grd"], "bbox": bbox, "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z", "limit": 250}
    while url:
        r = requests.post(url, json=body, timeout=180); r.raise_for_status(); r = r.json()
        items += r["features"]
        n = [l for l in r.get("links", []) if l["rel"] == "next"]
        url, body = (n[0]["href"], n[0].get("body", body)) if n else (None, None)
    return items


def asf_search(bbox, start, end):
    a, b, c, d = bbox
    r = requests.get(ASF, timeout=300, params=dict(
        dataset="SENTINEL-1", processingLevel="GRD_HD", beamMode="IW", start=f"{start}T00:00:00Z", end=f"{end}T23:59:59Z",
        intersectsWith=f"POLYGON(({a} {b},{c} {b},{c} {d},{a} {d},{a} {b}))", output="geojson", maxResults=5000))
    r.raise_for_status()
    return [f["properties"] for f in r.json()["features"]]


def to_sea_level(gcps, width):
    """Move ground control points from their terrain height to sea level. GRD control points give the
    ground position at the terrain's height; a ship in the same pixel sits nearer the satellite by
    height / tan(incidence). Left uncorrected, ships near mountains land up to ~400 m off, in opposite
    directions on ascending and descending passes (found 2026-12-03 by coastline matching)."""
    by_row = defaultdict(list)
    for g in gcps:
        by_row[g.row].append(g)
    out = []
    for row in by_row.values():
        row.sort(key=lambda g: g.col)  # column 0 is nearest the satellite
        a, b = row[0], row[-1]
        kx = 111320 * math.cos(math.radians(a.y)); ky = 110574
        vx, vy = (b.x - a.x) * kx, (b.y - a.y) * ky
        n = math.hypot(vx, vy)
        for g in row:
            inc = math.radians(30.0 + 16.0 * g.col / width)  # IW swath: ~30 deg near range to ~46 deg far range
            d = (g.z - SEA_ELLIPSOID_M) / math.tan(inc)
            out.append(GroundControlPoint(row=g.row, col=g.col, x=g.x - d * vx / n / kx, y=g.y - d * vy / n / ky, z=0))
    return out


def read_crop(href, T, w, h, crs):
    with rasterio.open(f"{href}?{token()}" if href.startswith("http") else href) as src:
        gcps, gcrs = src.gcps
        gcps = to_sea_level(gcps, src.width)
        l, b, r, t = transform_bounds(crs, gcrs, T.c, T.f + T.e * h, T.c + T.a * w, T.f)
        with GCPTransformer(gcps, tps=True) as tr:
            rc = np.array([tr.rowcol(x, y) for x in (l, (l + r) / 2, r) for y in (b, (b + t) / 2, t)], float)
        r0, c0 = np.floor(rc.min(0)).astype(int) - 40
        r1, c1 = np.ceil(rc.max(0)).astype(int) + 40
        r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, src.height), min(c1, src.width)
        if r1 - r0 < 10 or c1 - c0 < 10:
            return np.zeros((h, w), np.float32)
        arr = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)
    shifted = [GroundControlPoint(row=g.row - r0, col=g.col - c0, x=g.x, y=g.y, z=g.z) for g in gcps]
    dst = np.zeros((h, w), np.float32)
    reproject(arr, dst, gcps=shifted, src_crs=gcrs, dst_transform=T, dst_crs=crs, src_nodata=0, dst_nodata=0,
              resampling=Resampling.cubic, SRC_METHOD="GCP_TPS")
    return np.clip(dst, 0, None)


def fetch(site, ext, row):
    out = HERE / "chips" / site / f"{site}_{row['date']}_{row['sat']}_{row['absorbit']}.tif"
    if out.exists():
        return "exists"
    T, w, h = grid(ext)
    acc = np.zeros((2, h, w), np.float32)
    for hv, hh in row["hrefs"]:
        for i, href in enumerate((hv, hh)):
            for attempt in range(4):
                try:
                    c = read_crop(href, T, w, h, ext["crs"]); break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(10 * (attempt + 1))
            acc[i] = np.where(acc[i] > 0, acc[i], c)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    with rasterio.open(tmp, "w", driver="GTiff", width=w, height=h, count=2, dtype="float32", crs=ext["crs"], transform=T,
                       compress="deflate", predictor=3, tiled=True) as dst:
        dst.write(acc); dst.descriptions = ("vv", "vh")
        dst.update_tags(orbit=row["direction"], rel_orbit=row["relorbit"], datetime=row["datetime"], items=row["items"])
    tmp.rename(out)
    return "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2021-07-01")
    ap.add_argument("--end", default="2026-12-10")
    ap.add_argument("--limit", type=int, help="only N crops per site, newest first (smoke test)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    rows, jobs = [], []
    for site, ext in site_extents().items():
        T, w, h = grid(ext)
        bbox = list(transform_bounds(ext["crs"], "EPSG:4326", T.c, T.f + T.e * h, T.c + T.a * w, T.f))
        groups = defaultdict(dict)
        for it in pc_search(bbox, args.start, args.end):
            k = key_of(it["id"])
            if k and "vv" in it["assets"] and "vh" in it["assets"]:
                groups[k[:2]][k[2]] = it  # one item per slice start (drops reprocessed duplicates)
        for (sat, orb), slices in groups.items():
            its = [slices[s] for s in sorted(slices)]
            p = its[0]["properties"]
            row = {"site": site, "date": p["datetime"][:10], "datetime": p["datetime"], "sat": sat, "absorbit": orb,
                   "relorbit": p.get("sat:relative_orbit"), "direction": p.get("sat:orbit_state"), "source": "pc",
                   "items": ";".join(i["id"] for i in its), "hrefs": [(i["assets"]["vv"]["href"], i["assets"]["vh"]["href"]) for i in its]}
            rows.append(row); jobs.append((site, ext, row))
        seen = set()
        for p in asf_search(bbox, args.start, args.end):
            k = key_of(p["sceneName"])
            if k and k[:2] not in groups and k[:2] not in seen:
                seen.add(k[:2])
                rows.append({"site": site, "date": p["startTime"][:10], "datetime": p["startTime"], "sat": k[0], "absorbit": k[1],
                             "relorbit": p["pathNumber"], "direction": p["flightDirection"].lower(), "source": "asf_only", "items": p["sceneName"]})
        print(f"{site}: {len(groups)} passes on Planetary Computer, {len(seen)} more only at ASF", flush=True)
    rows.sort(key=lambda r: (r["site"], r["datetime"]))
    cols = ["site", "date", "datetime", "sat", "absorbit", "relorbit", "direction", "source", "items"]
    with open(HERE / "catalog.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); wr.writeheader(); wr.writerows(rows)
    if args.limit:
        by = defaultdict(list)
        for j in sorted(jobs, key=lambda j: j[2]["datetime"], reverse=True):
            by[j[0]].append(j)
        jobs = [j for js in by.values() for j in js[:args.limit]]
    done = defaultdict(int); t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        fut = {ex.submit(fetch, *j): j for j in jobs}
        for n, f in enumerate(as_completed(fut), 1):
            j = fut[f]
            try:
                done[f.result()] += 1
            except Exception as e:
                done["failed"] += 1; print("FAILED", j[0], j[2]["date"], j[2]["sat"], str(e)[:150], flush=True)
            if n % 50 == 0:
                print(f"{n}/{len(jobs)} {dict(done)} {time.time() - t0:.0f}s", flush=True)
    print("done", dict(done), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
