#!/usr/bin/env python3
"""
Detect ships docked at a port's main pier/quay -- the one place regular
CFAR (detect_ships.py) structurally cannot look. water_mask()'s
shore_buffer_px erosion exists to suppress real near-shore SAR clutter, but
it also strips the water immediately against a pier, which is exactly where
docked ships sit. Confirmed empirically: at port_lafito, every real ship
found in the manual ground truth was pier-docked, and NONE matched any CFAR
detection out to 1km (see validation/README.md, 2026-08-24 section).

Different problem needs a different method: not "is this pixel much
brighter than its neighbors right now" (CFAR), but something that looks
across time at a fixed, complex-clutter location. Two variants, both doing
that, --method shape is the default (validated better, see below):

  - shape (default): classify every scene water/not-water (Otsu, the same
    water_mask() detect_ships.py uses for CFAR, but with shore_buffer_px=0
    so the boundary isn't already eroded away right where ships dock).
    Per dock-zone pixel, track how often it's classified water across all
    other available scenes ("usually water" frequency). A candidate is a
    pixel that's NOT water in this scene but usually IS -- i.e. something
    is physically displacing water that's normally there. Immune by
    construction to clutter that stays entirely on already-always-dry
    pixels (container/stockpile turnover on the paved yard, which never
    touches the water/land boundary).
  - anomaly: continuous dB version of the same idea -- per-pixel low
    percentile across all other scenes as a "usually-empty" backscatter
    baseline, flag pixels well above their own baseline now. Was the
    original approach here; kept for comparison, calibrated worse (see
    below).
  - ensemble: requires BOTH to agree. Much higher precision, much lower
    recall -- a "high confidence" tier, not a general-purpose default.

Method, per site (shared by both variants):
  1. dock_zone (sar_bounds/<site>_dock_zone.geojson, hand-drawn from
     Sentinel-2 imagery around the site's actual cargo quay/pier -- NOT the
     whole shoreline; port_au_prince_main is two narrow strips hugging the
     two water-facing pier edges specifically, redrawn twice after two
     separate coordinate-math bugs put it over open water and then over
     the container yard -- verified by overlay before trusting it, see
     validation/README.md's manual-recheck section) is rasterized onto the
     site's fixed detection grid (every scene for a site shares one
     identical grid/transform -- confirmed directly, calibrate.py's
     geocoding always targets the same template per site).
  2. Scenes are split into groups by acquisition hour (a proxy for
     ascending/descending orbit pass -- confirmed to matter a lot for the
     dB variant, and plausibly for Otsu's threshold too: the same static
     pier/crane structure reads very differently in backscatter depending
     on look geometry). Each group needs >=4 scenes to get its own
     baseline; smaller groups are skipped.

HONEST CALIBRATION RESULT, updated 2026-09-23 (validation/calibrate_docked_ships.py
and calibrate_docked_ships_shape.py, both run with --use-recheck against
validation/dock_zone_manual_recheck.json's cleaned ground truth -- every
one of the 47 dock-zone images manually re-inspected, 7 found cloud-
obscured/self-contradictory and excluded, plus the port_au_prince_main zone
bug above found and fixed during that recheck): the shape method beats the
anomaly method at matched recall -- e.g. recall 0.60: shape gets precision
0.53 vs anomaly's ~0.38. Best anomaly precision found was 0.64 (at only
0.47 recall); best shape precision was similar (~0.64) but with better
recall/precision balance throughout the curve, and per-site it's clearly
ahead: at cap_haitien_port (freq>=0.8, the cleanest-GT site) shape reaches
recall 1.00 / precision 0.67, its best result of the whole investigation.
port_au_prince_main remains the exception -- its busy container terminal
looks nearly identical scene-to-scene regardless of ship presence (14/16
dates were "ambiguous" even on careful manual recheck), a scene-complexity/
resolution ceiling neither method escapes. Ensemble (both methods agree)
pushes precision to 0.75-1.00 but recall down to 0.20-0.47 -- worth using
as an optional stricter pass, not the default. Still not a trustworthy
automated count at any setting -- --monthly-summary's numbers remain a
screening aid, not a traffic estimate.

Usage:
    python detect_docked_ships.py --site port_lafito
    python detect_docked_ships.py --all-sites --monthly-summary
    python detect_docked_ships.py --all-sites --method ensemble  # stricter, higher-precision pass
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from skimage.measure import label as sk_label, regionprops

sys.path.insert(0, str(Path(__file__).parent))
import detect_ships as ds  # noqa: E402

CALIBRATED_DIR = Path(__file__).parent / "calibrated"
SAR_BOUNDS_DIR = Path(__file__).parent / "sar_bounds"
OUT_DIR = Path(__file__).parent / "docked_detections"
SITES = ["port_au_prince_main", "port_lafito", "cap_haitien_port"]
SCENE_DATE_RE = re.compile(r"S1[ABCD]_.*?(\d{8})T\d{6}_")
HOUR_RE = re.compile(r"T(\d{2})\d{4}_")


def scene_date_from_name(name: str):
    m = SCENE_DATE_RE.search(name)
    return datetime.strptime(m.group(1), "%Y%m%d").date() if m else None


def hour_group(tif_path):
    """UTC acquisition-hour bucket -- a cheap proxy for ascending/descending
    orbit pass, since the manifest doesn't carry flight direction directly.
    Confirmed to cluster cleanly (e.g. port_au_prince_main: 20 scenes at
    hour 23, 7 at hour 10 -- two well-separated groups, not noise)."""
    return HOUR_RE.search(Path(tif_path).name).group(1)


def load_dock_mask(site, transform, shape, crs):
    dock_geojson = SAR_BOUNDS_DIR / f"{site}_dock_zone.geojson"
    gdf = gpd.read_file(dock_geojson).to_crs(crs)
    return ~geometry_mask(list(gdf.geometry), out_shape=shape, transform=transform, invert=False)


def to_db(sigma0):
    db = np.full(sigma0.shape, np.nan)
    valid = np.isfinite(sigma0) & (sigma0 > 0)
    db[valid] = 10 * np.log10(sigma0[valid])
    return db


def build_baselines(site, pol="vv", baseline_percentile=20.0, min_group_size=4):
    """Returns {hour_group: ctx} -- one baseline context per acquisition-hour
    group with enough scenes to be worth building (see hour_group()).
    Builds both the dB baseline (anomaly method) and the water-frequency
    baseline (shape method) in one pass over the rasters, since both
    methods need to read every scene anyway."""
    tifs = sorted(CALIBRATED_DIR.joinpath(site).glob(f"*_{pol}_sigma0_geocoded.tif"))
    if not tifs:
        raise SystemExit(f"no calibrated scenes for {site}")
    with rasterio.open(tifs[0]) as src:
        transform, crs, shape = src.transform, src.crs, src.shape
    dock_mask = load_dock_mask(site, transform, shape, crs)
    rows, cols = np.where(dock_mask)

    by_group = defaultdict(list)
    db_cache = {}
    water_cache = {}
    for tif in tifs:
        with rasterio.open(tif) as src:
            sigma0 = src.read(1)
        db_cache[tif] = to_db(sigma0)
        water_cache[tif] = ds.water_mask(sigma0, shore_buffer_px=0)
        by_group[hour_group(tif)].append(tif)

    contexts = {}
    for g, gtifs in by_group.items():
        if len(gtifs) < min_group_size:
            print(f"  {site} hour-group {g}: only {len(gtifs)} scene(s), skipping (need >= {min_group_size})")
            continue
        db_stack = np.array([db_cache[t][rows, cols] for t in gtifs])
        baseline_vals = np.nanpercentile(db_stack, baseline_percentile, axis=0)
        baseline_db = np.full(shape, np.nan)
        baseline_db[rows, cols] = baseline_vals

        water_stack = np.array([water_cache[t][rows, cols] for t in gtifs])  # bool (n_scenes, n_px)
        water_freq_vals = water_stack.mean(axis=0)
        water_freq = np.zeros(shape, dtype=np.float32)
        water_freq[rows, cols] = water_freq_vals

        contexts[g] = {
            "transform": transform, "crs": crs, "shape": shape, "dock_mask": dock_mask,
            "baseline_db": baseline_db, "water_freq": water_freq, "tifs": gtifs,
            "db_cache": db_cache, "water_cache": water_cache,
        }
    return contexts


def detect_scene(tif_path, ctx, method="shape", min_anomaly_db=16.0, water_freq_threshold=0.9,
                  min_size_px=5, max_size_px=400):
    db = ctx["db_cache"][tif_path]
    anomaly = db - ctx["baseline_db"]
    anomaly_mask = ctx["dock_mask"] & np.isfinite(anomaly) & (anomaly >= min_anomaly_db)

    this_water = ctx["water_cache"][tif_path]
    shape_mask = ctx["dock_mask"] & (~this_water) & (ctx["water_freq"] >= water_freq_threshold)

    if method == "anomaly":
        candidate = anomaly_mask
    elif method == "shape":
        candidate = shape_mask
    elif method == "ensemble":
        candidate = anomaly_mask & shape_mask
    else:
        raise ValueError(f"unknown method {method!r}")

    labeled = sk_label(candidate, connectivity=2)
    detections = []
    for region in regionprops(labeled):
        if region.area < min_size_px or region.area > max_size_px:
            continue
        row_c, col_c = region.centroid
        x, y = ctx["transform"] * (col_c + 0.5, row_c + 0.5)
        rows, cols = region.coords[:, 0], region.coords[:, 1]
        peak_anomaly = float(np.nanmax(anomaly[rows, cols])) if np.isfinite(anomaly[rows, cols]).any() else None
        min_water_freq = float(np.min(ctx["water_freq"][rows, cols]))
        detections.append({"row": row_c, "col": col_c, "x": x, "y": y, "area_px": int(region.area),
                            "peak_anomaly_db": peak_anomaly, "min_water_freq": min_water_freq})
    return detections


def run_site(site, pol="vv", baseline_percentile=20.0, method="shape", min_anomaly_db=16.0,
             water_freq_threshold=0.9, min_size_px=5, max_size_px=400):
    contexts = build_baselines(site, pol=pol, baseline_percentile=baseline_percentile)

    site_outdir = OUT_DIR / site
    site_outdir.mkdir(parents=True, exist_ok=True)
    results = []
    for g, ctx in contexts.items():
        for tif in ctx["tifs"]:
            detections = detect_scene(tif, ctx, method=method, min_anomaly_db=min_anomaly_db,
                                       water_freq_threshold=water_freq_threshold,
                                       min_size_px=min_size_px, max_size_px=max_size_px)
            scene_date = scene_date_from_name(tif.stem)

            pts_wgs84 = (gpd.GeoSeries.from_xy([d["x"] for d in detections], [d["y"] for d in detections], crs=ctx["crs"])
                         .to_crs("EPSG:4326")) if detections else gpd.GeoSeries([], crs="EPSG:4326")
            features = [{
                "type": "Feature",
                "properties": {"site": site, "scene": tif.stem, "date": scene_date.isoformat() if scene_date else None,
                               "area_px": d["area_px"],
                               "peak_anomaly_db": round(d["peak_anomaly_db"], 2) if d["peak_anomaly_db"] is not None else None,
                               "min_water_freq": round(d["min_water_freq"], 3)},
                "geometry": {"type": "Point", "coordinates": [pt.x, pt.y]},
            } for d, pt in zip(detections, pts_wgs84)]

            out_path = site_outdir / f"{tif.stem}_docked.geojson"
            out_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
            results.append({"site": site, "scene": tif.stem, "date": scene_date.isoformat() if scene_date else None,
                             "n_docked": len(detections)})
            print(f"[{tif.stem}] {len(detections)} docked-ship flag(s) in the {site} dock zone")
    return results


def monthly_summary(all_results, method):
    by_month = defaultdict(lambda: defaultdict(list))
    for r in all_results:
        if not r["date"]:
            continue
        ym = r["date"][:7]
        by_month[r["site"]][ym].append(r["n_docked"])

    caveats = {
        "shape": "recall 0.67, precision 0.50 (aggregate); recall 1.00, precision 0.67 at cap_haitien_port",
        "anomaly": "recall 0.80, precision 0.43",
        "ensemble": "recall ~0.20-0.47, precision 0.60-1.00 -- high-confidence, low-coverage",
    }
    print(f"\n{'='*70}\nMonthly docked-ship SCREENING flags (--method {method}, NOT a validated "
          f"count -- see this script's docstring. Calibrated at {caveats.get(method, '?')} per the "
          f"2026-09-23 manual recheck. Use this to pick which dates to look at, not as a trusted "
          f"traffic estimate.)\n{'='*70}")
    for site in SITES:
        print(f"\n{site}:")
        for ym in sorted(by_month[site]):
            vals = by_month[site][ym]
            scenes_with_flag = sum(1 for v in vals if v > 0)
            print(f"  {ym}: {sum(vals)} flag(s) across {len(vals)} scene(s) "
                  f"({scenes_with_flag}/{len(vals)} scenes flagged)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", choices=SITES)
    ap.add_argument("--all-sites", action="store_true")
    ap.add_argument("--pol", default="vv")
    ap.add_argument("--method", choices=["shape", "anomaly", "ensemble"], default="shape",
                     help="shape (default, calibrated best) / anomaly (dB-based, kept for comparison) / "
                          "ensemble (both agree -- high precision, low recall)")
    ap.add_argument("--baseline-percentile", type=float, default=20.0, help="anomaly method only")
    ap.add_argument("--min-anomaly-db", type=float, default=16.0, help="anomaly/ensemble methods only")
    ap.add_argument("--water-freq-threshold", type=float, default=0.8, help="shape/ensemble methods only")
    ap.add_argument("--min-size-px", type=int, default=5)
    ap.add_argument("--max-size-px", type=int, default=400)
    ap.add_argument("--monthly-summary", action="store_true")
    args = ap.parse_args()

    if not args.site and not args.all_sites:
        raise SystemExit("pass --site <name> or --all-sites")
    sites = SITES if args.all_sites else [args.site]

    all_results = []
    for site in sites:
        all_results.extend(run_site(site, pol=args.pol, baseline_percentile=args.baseline_percentile,
                                     method=args.method, min_anomaly_db=args.min_anomaly_db,
                                     water_freq_threshold=args.water_freq_threshold,
                                     min_size_px=args.min_size_px, max_size_px=args.max_size_px))

    if args.monthly_summary:
        monthly_summary(all_results, args.method)


if __name__ == "__main__":
    main()
