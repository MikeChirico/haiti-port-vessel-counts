#!/usr/bin/env python3
"""
Stage 1 of optical_ml: fetch Sentinel-2 L1C chips for every human-labeled S2 image.

Pipeline (optical_ml/):
  1. fetch_l1c.py            -- L1C chips matching each labeled crop (this script)
  2. predict_ai2_s2.py       -- AI2 rslearn Sentinel-2 vessel detector, zero-shot
  3. score_predictions.py    -- compare predictions to the human labels

Why L1C and not the L2A this project already caches: AI2's detector was trained on
L1C top-of-atmosphere DNs (see third_party/rslearn_projects/data/sentinel2_vessels/
config.yaml), and the cached L2A crops are dock-zone-only and lack red-edge bands.

Source: Google's public Sentinel-2 bucket (gcp-public-data-sentinel-2), no auth.
Each band is a whole-tile JPEG2000, but GDAL's JP2OpenJPEG driver over /vsicurl/
only fetches the byte ranges it needs for a window. Requires a GDAL build with
JP2OpenJPEG (the `rslearn` conda env's pip rasterio has it; `spatial` does NOT).

Each labeled image's crop (from its data/transforms sidecar) is padded by PAD_PX
on every side so the detector sees context at the crop edges; scoring later
clips predictions back to the labeled extent.

Output: chips/<site>/<site>_<date>_<acq>.tif -- 9 bands, uint16 raw L1C DN, in
the detector's input order B04,B03,B02,B05,B06,B07,B08,B11,B12, all on the 10 m
grid (20 m bands resampled bilinearly). Raw DN is kept (no offset removal);
the processing baseline is written to the tags so inference can apply the right
offset. Idempotent: existing chips are skipped.

Caveats:
  - L1C comes from the same tile/date/platform as the labeled L2A item. If GCS holds
    several SAFEs for it (split datastrips, or reprocessings), they are mosaicked
    newest-first, each filling only pixels still empty. Labels were drawn on L2A RGB, which comes from
    the same acquisition, so ships are in identical positions.
  - Processing baselines >= 04.00 (Jan 2022+) carry a +1000 DN radiometric offset.
    All labeled dates are 2025-2026, but the baseline is recorded per chip anyway.
"""
import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from haiti_labels import acquisition_key, load_labeled_images

BUCKET = "gcp-public-data-sentinel-2"
BANDS = ["B04", "B03", "B02", "B05", "B06", "B07", "B08", "B11", "B12"]
PAD_PX = 32
OUT_DIR = Path(__file__).parent / "chips"
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".jp2",
                GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2")
SAFE_RE = re.compile(r"(S2[A-D])_MSIL1C_(\d{8})T\d{6}_N(\d{4})_R\d{3}_T(\w{5})_(\d{8}T\d{6})\.SAFE/$")


def gcs_list(prefix, delimiter=None):
    out, token = {"prefixes": [], "items": []}, None
    while True:
        q = {"prefix": prefix, "fields": "prefixes,items(name),nextPageToken"}
        if delimiter:
            q["delimiter"] = delimiter
        if token:
            q["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?" + urllib.parse.urlencode(q)
        page = json.load(urllib.request.urlopen(url, timeout=60))
        out["prefixes"] += page.get("prefixes", [])
        out["items"] += [i["name"] for i in page.get("items", [])]
        token = page.get("nextPageToken")
        if not token:
            return out


def find_l1c_products(acq):
    """'S2A_18QYG_20251220' -> [(safe_name, baseline, {band: gcs object name}), ...],
    newest processing first. One acquisition can be split across several SAFEs
    (e.g. two datastrips of the same datatake, each covering part of the tile)."""
    platform, tile, date = acq.split("_")
    prefix = f"tiles/{tile[:2]}/{tile[2]}/{tile[3:]}/{platform}_MSIL1C_{date}"
    safes = []
    for p in gcs_list(prefix, delimiter="/")["prefixes"]:
        m = SAFE_RE.search(p)
        if m:
            safes.append((m[5], int(m[3]), p))  # (generation time, baseline, prefix)
    if not safes:
        raise FileNotFoundError(f"no L1C SAFE on GCS for {acq} (prefix {prefix})")
    products = []
    for _, baseline, safe in sorted(safes, reverse=True):
        names = gcs_list(safe + "GRANULE/")["items"]
        bands = {}
        for b in BANDS:
            hits = [n for n in names if n.endswith(f"_{b}.jp2") and "/IMG_DATA/" in n]
            if len(hits) != 1:
                raise FileNotFoundError(f"{acq}: expected one {b}.jp2 in {safe}, found {len(hits)}")
            bands[b] = hits[0]
        products.append((safe.rstrip("/").split("/")[-1], baseline, bands))
    return products


def fetch_chip(im, out_path):
    a, _, c, _, e, f = im["transform"]
    res = a
    x0, y1 = c - PAD_PX * res, f + PAD_PX * res
    width, height = im["width"] + 2 * PAD_PX, im["height"] + 2 * PAD_PX
    dst_transform = rasterio.Affine(res, 0, x0, 0, e, y1)

    acq = acquisition_key(im["item_id"])
    stack = np.zeros((len(BANDS), height, width), dtype=np.uint16)
    used = []
    with rasterio.Env(**GDAL_ENV):
        for safe, baseline, bands in find_l1c_products(acq):
            if (stack[0] > 0).mean() >= 0.999:
                break
            part = np.zeros_like(stack)
            for i, b in enumerate(BANDS):
                url = f"/vsicurl/https://storage.googleapis.com/{BUCKET}/{bands[b]}"
                with rasterio.open(url) as src:
                    if str(src.crs) != im["crs"]:
                        raise ValueError(f"{acq}: L1C CRS {src.crs} != label CRS {im['crs']}")
                    # reproject() with matching CRS = windowed resample; it only reads the
                    # overlapping blocks, and handles the 20 m -> 10 m bands in the same call.
                    # Windowed read (+4 source px margin for bilinear), then resample. Reading
                    # the whole band via rasterio.band() pulled the full 110 km tile each time.
                    l, b_, r, t = (dst_transform.c, dst_transform.f + dst_transform.e * height,
                                   dst_transform.c + dst_transform.a * width, dst_transform.f)
                    m = 4 * src.res[0]
                    win = rasterio.windows.from_bounds(l - m, b_ - m, r + m, t + m, src.transform)
                    win = win.round_offsets().round_lengths()
                    arr = src.read(1, window=win, boundless=True, fill_value=0)
                    reproject(arr, part[i], src_transform=src.window_transform(win), src_crs=src.crs,
                              dst_transform=dst_transform, dst_crs=im["crs"],
                              resampling=Resampling.bilinear, src_nodata=0, dst_nodata=0)
            fill = (stack[0] == 0) & (part[0] > 0)
            if fill.any():
                stack[:, fill] = part[:, fill]
                used.append((safe, baseline))
    if not used:
        raise ValueError(f"{acq}: no L1C product has data over this chip")
    if len({b for _, b in used}) > 1:
        raise ValueError(f"{acq}: mosaic would mix processing baselines {used}")
    safe, baseline = "+".join(s for s, _ in used), used[0][1]
    valid = (stack[0] > 0).mean()
    if valid < 0.9:
        raise ValueError(f"{acq}: only {valid:.0%} of chip has data (tile edge?)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", width=width, height=height, count=len(BANDS), dtype="uint16",
                   crs=im["crs"], transform=dst_transform, compress="deflate", nodata=0)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(stack)
        dst.descriptions = tuple(BANDS)
        dst.update_tags(l1c_safe=safe, processing_baseline=baseline, pad_px=PAD_PX,
                        label_stem=im["stem"], label_project=im["project"], item_id=im["item_id"])
    return safe, baseline


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", help="only this site")
    ap.add_argument("--limit", type=int, help="only the first N images (smoke test)")
    ap.add_argument("--scenes", type=Path, help="CSV (site,date,item_id) of passes to fetch instead of the "
                    "labeled images, e.g. timeseries/selected.csv; each uses its site's labeled-crop extent")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    if args.scenes:
        import csv
        ext = {}
        for im in load_labeled_images(dedupe=False):
            ext[im["site"]] = {k: im[k] for k in ("crs", "transform", "width", "height")}
        with open(args.scenes) as fh:
            images = [{**ext[r["site"]], "site": r["site"], "date": r["date"], "item_id": r["item_id"],
                       "stem": f"{r['site']}_{r['date']}", "project": "timeseries"} for r in csv.DictReader(fh)]
    else:
        images = load_labeled_images()
    if args.site:
        images = [i for i in images if i["site"] == args.site]
    images = images[: args.limit] if args.limit else images
    print(f"{len(images)} S2 image(s) to fetch -> {args.out_dir}")
    failed = []
    for n, im in enumerate(images, 1):
        acq = acquisition_key(im["item_id"])
        out_path = args.out_dir / im["site"] / f"{im['site']}_{im['date']}_{acq}.tif"
        if out_path.exists():
            print(f"[{n}/{len(images)}] exists {out_path.name}")
            continue
        t0 = time.time()
        try:
            safe, baseline = fetch_chip(im, out_path)
            print(f"[{n}/{len(images)}] {out_path.name}  N{baseline:04d}  {time.time() - t0:.0f}s")
        except Exception as ex:  # one bad scene shouldn't kill the batch
            print(f"[{n}/{len(images)}] FAILED {acq}: {ex}")
            failed.append((acq, str(ex)))
    if failed:
        print(f"\n{len(failed)} failed:")
        for acq, msg in failed:
            print(f"  {acq}: {msg}")


if __name__ == "__main__":
    main()
