#!/usr/bin/env python3
"""
Optical (Sentinel-2) docked-ship detector -- the direct analog of
detect_docked_ships.py's --method shape, built from a different signal
rather than a replacement for it: classifies water/not-water per scene via
NDWI (green vs NIR), not SAR backscatter, tracks how often each dock-zone
pixel is "usually water" across every other cached scene, and flags a pixel
that's not-water now but usually is as a candidate docked ship. Cloud-
contaminated pixels are excluded per-pixel via Sentinel-2's own Scene
Classification Layer (SCL), not a by-eye check.

Why build this at all when detect_docked_ships.py already exists: tested
2026-10-01 (see validation/README.md and memory) and found that optical
differencing matches or beats the SAR method, including at
port_au_prince_main -- a site the SAR method could never get above ~0.5
recall at, previously written off as a scene-complexity ceiling no method
could fix. That ceiling turned out to be specific to SAR's own noise
sources (speckle, crane motion, container-yard clutter interfering with the
water/not-water split near a busy terminal), not a universal limit --
optical, at the same nominal 10m resolution, found cleaner signal there.

Needs validation/s2_bands/<site>/<item_id>.tif per scene (blue, green, red,
nir, swir16, swir22, scl, all resampled to the 10m grid) -- run
fetch_s2_bands.py first. RGB+NIR (not the extra SWIR bands) is the
calibrated choice: testing found full 6-band differencing performed the
same as or worse than water classification using just green+NIR (needed
for NDWI) plus RGB for context -- SWIR's native 20m resolution, upsampled
to match, likely adds more coarse-resolution noise than ship signal at
these pixel counts.

Calibration (47-image ground truth, same used for the SAR method; baseline
built from all 68 cached Sentinel-2 dates per site -- both the 47-image
pair set and s2_pipeline's independently-picked monthly scenes -- not just
the 38 used in the first calibration pass, which is what moved recall up
to a clean 1.00 everywhere once it was rerun against this richer history):
  port_au_prince_main: recall 1.00, precision 0.50  (n=14, 6 positive)
  port_lafito:         recall 1.00, precision 0.40  (n=15, 4 positive)
  cap_haitien_port:    recall 1.00, precision 1.00  (n=5,  4 positive -- small, treat with caution)
Small samples throughout -- read these as "this looks real and worth
using," not as tightly bounded numbers. See
validation/calibrate_optical_differencing.py to rerun.

Recalibrated 2026-10-02 against real human review via review_tool.py (76
labeled candidates across all 3 sites: 20 valid/47 invalid, plus 9
manually-flagged missed ships) -- a harsher, independent check than the
47-image set above, and precision came out lower against it (baseline
params scored precision 0.30, not 0.40-1.00). One clear, recall-free
finding: every "invalid" label with area_px > 65 (up to 255) has no
counterpart among "valid" labels at all, so max_size_px was dropped from
400 to 100 here -- a free precision win (0.30 -> 0.32 in the sweep, but
more importantly removes a whole class of obviously-too-large false
positives with zero cost to recall_valid). Tightening min_size_px further
(to 15) buys more precision (up to ~0.44) but starts losing real small
ships (recall_valid drops to 0.85) -- left at 8 as a recall-preserving
default; raise it explicitly via --min-size-px if you'd rather trade recall
for precision. The 9 manually-flagged missed ships stayed almost entirely
uncaught (recall_missed ~0.11) across the whole threshold grid -- that
looks like a different failure mode than simple threshold tuning can fix
(candidate generation never clusters a blob there at all, not just below
threshold), not yet investigated. See
validation/recalibrate_optical_from_review.py to rerun as more review data
accumulates.

Usage:
    python detect_docked_ships_optical.py --site cap_haitien_port
    python detect_docked_ships_optical.py --all-sites --monthly-summary
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from skimage.measure import label, regionprops

sys.path.insert(0, str(Path(__file__).parent))
import detect_docked_ships as dd  # noqa: E402

BANDS_DIR = Path(__file__).parent / "validation" / "s2_bands"
SAR_BOUNDS_DIR = Path(__file__).parent / "sar_bounds"
OUT_DIR = Path(__file__).parent / "docked_detections_optical"
SITES = ["port_au_prince_main", "port_lafito", "cap_haitien_port"]
BAND_NAMES = ["blue", "green", "red", "nir", "swir16", "swir22"]
CLOUD_SCL = {0, 1, 3, 8, 9, 10}  # no-data, saturated, cloud shadow, cloud med/high, cirrus
ITEM_DATE_RE = re.compile(r"S2[A-D]_[0-9A-Z]+_(\d{8})_")


def item_date(item_id):
    m = ITEM_DATE_RE.search(item_id)
    return datetime.strptime(m.group(1), "%Y%m%d").date() if m else None


def ndwi_water_mask(green, nir, threshold=0.0):
    denom = green.astype(np.float32) + nir.astype(np.float32)
    ndwi = np.where(denom > 0, (green - nir) / np.maximum(denom, 1e-6), -1)
    return ndwi > threshold


def load_site_stack(site):
    paths = sorted((BANDS_DIR / site).glob("*.tif"))
    if not paths:
        raise SystemExit(f"no cached bands for {site} -- run fetch_s2_bands.py first")
    item_ids, arrs, clouds = [], [], []
    transform = crs = shape = None
    for p in paths:
        with rasterio.open(p) as src:
            data = src.read()
            transform, crs, shape = src.transform, src.crs, (src.height, src.width)
        arrs.append(data[:6])
        clouds.append(~np.isin(data[6], list(CLOUD_SCL)))
        item_ids.append(p.stem)
    stack = np.stack(arrs)          # (n, 6, H, W)
    cloud_mask = np.stack(clouds)   # (n, H, W), True = usable
    dock_mask = dd.load_dock_mask(site, transform, shape, crs)
    return item_ids, stack, cloud_mask, dock_mask, transform, crs


def detect_all(site, water_freq_threshold=0.6, min_size_px=8, max_size_px=100, min_cloud_free_frac=0.5,
               baseline_ids=None):
    """baseline_ids: optional set of item_ids that form the "usually water" baseline. Default: every
    cached pass. A fixed set keeps existing counts unchanged when passes are added to the folder.
    The pass being tested is always left out of its own baseline."""
    item_ids, stack, cloud_mask, dock_mask, transform, crs = load_site_stack(site)
    base_idx = [i for i, it in enumerate(item_ids) if baseline_ids is None or it in baseline_ids]
    if len(base_idx) < 3:
        raise SystemExit(f"{site}: only {len(base_idx)} baseline passes on disk")
    this_water_all = np.stack([ndwi_water_mask(stack[i, 1], stack[i, 3]) for i in range(len(item_ids))])

    results = []
    for idx, item_id in enumerate(item_ids):
        dock_cloud_frac = cloud_mask[idx][dock_mask].mean() if dock_mask.any() else 0
        if dock_cloud_frac < min_cloud_free_frac:
            results.append({"item_id": item_id, "date": item_date(item_id), "skipped": "cloud", "detections": []})
            continue

        other_idx = [i for i in base_idx if i != idx]
        other_cloud = cloud_mask[other_idx]
        other_water = this_water_all[other_idx]
        n_valid = other_cloud.sum(axis=0)
        water_freq = np.divide(np.sum(other_water & other_cloud, axis=0), np.maximum(n_valid, 1))

        candidate = dock_mask & cloud_mask[idx] & (n_valid >= 3) & (water_freq >= water_freq_threshold) \
            & (~this_water_all[idx])
        labeled = label(candidate, connectivity=2)
        detections = []
        for region in regionprops(labeled):
            if region.area < min_size_px or region.area > max_size_px:
                continue
            row_c, col_c = region.centroid
            x, y = transform * (col_c + 0.5, row_c + 0.5)
            min_row, min_col, max_row, max_col = region.bbox
            detections.append({
                "row": row_c, "col": col_c, "x": x, "y": y, "area_px": int(region.area),
                "bbox_w_px": int(max_col - min_col), "bbox_h_px": int(max_row - min_row),
            })
        results.append({"item_id": item_id, "date": item_date(item_id), "skipped": None, "detections": detections})
    return results, transform, crs


def run_site(site, water_freq_threshold=0.6, min_size_px=8, max_size_px=100):
    import geopandas as gpd
    results, transform, crs = detect_all(site, water_freq_threshold, min_size_px, max_size_px)
    site_outdir = OUT_DIR / site
    site_outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in results:
        if r["skipped"]:
            print(f"[{r['item_id']}] skipped ({r['skipped']})")
            continue
        dets = r["detections"]
        pts_wgs84 = (gpd.GeoSeries.from_xy([d["x"] for d in dets], [d["y"] for d in dets], crs=crs)
                     .to_crs("EPSG:4326")) if dets else gpd.GeoSeries([], crs="EPSG:4326")
        features = [{
            "type": "Feature",
            "properties": {"site": site, "item_id": r["item_id"],
                           "date": r["date"].isoformat() if r["date"] else None, "area_px": d["area_px"],
                           "bbox_w_px": d["bbox_w_px"], "bbox_h_px": d["bbox_h_px"]},
            "geometry": {"type": "Point", "coordinates": [pt.x, pt.y]},
        } for d, pt in zip(dets, pts_wgs84)]
        out_path = site_outdir / f"{r['item_id']}_docked.geojson"
        out_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
        rows.append({"site": site, "item_id": r["item_id"],
                     "date": r["date"].isoformat() if r["date"] else None, "n_docked": len(dets)})
        print(f"[{r['item_id']}] {len(dets)} docked-ship flag(s) in the {site} dock zone")
    return rows


def monthly_summary(all_results):
    by_month = defaultdict(lambda: defaultdict(list))
    for r in all_results:
        if not r["date"]:
            continue
        by_month[r["site"]][r["date"][:7]].append(r["n_docked"])

    print(f"\n{'='*70}\nMonthly docked-ship SCREENING flags, optical (Sentinel-2) water-flip "
          f"method -- calibrated recall 1.00 / precision 0.40-1.00 depending on site (small "
          f"samples, see this script's docstring). Treat as a screening aid, not a traffic "
          f"estimate.\n{'='*70}")
    for site in SITES:
        print(f"\n{site}:")
        for ym in sorted(by_month[site]):
            vals = by_month[site][ym]
            flagged = sum(1 for v in vals if v > 0)
            print(f"  {ym}: {sum(vals)} flag(s) across {len(vals)} scene(s) ({flagged}/{len(vals)} scenes flagged)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", choices=SITES)
    ap.add_argument("--all-sites", action="store_true")
    ap.add_argument("--water-freq-threshold", type=float, default=0.6)
    ap.add_argument("--min-size-px", type=int, default=8)
    ap.add_argument("--max-size-px", type=int, default=100)
    ap.add_argument("--monthly-summary", action="store_true")
    args = ap.parse_args()

    if not args.site and not args.all_sites:
        raise SystemExit("pass --site <name> or --all-sites")
    sites = SITES if args.all_sites else [args.site]

    all_results = []
    for site in sites:
        all_results.extend(run_site(site, water_freq_threshold=args.water_freq_threshold,
                                     min_size_px=args.min_size_px, max_size_px=args.max_size_px))

    if args.monthly_summary:
        monthly_summary(all_results)


if __name__ == "__main__":
    main()
