#!/usr/bin/env python3
"""
Fetches multi-band Sentinel-2 L2A data (not just the RGB "visual" composite
s2_pipeline/download_s2.py pulls) for every S2-sourced image in the 47-image
SAR_validation_pairs dataset, cropped to each site's dock_zone + margin --
same no-auth Earth Search STAC source already used throughout this project,
just more of its assets.

Bands fetched, all at native 10m except where noted:
  blue, green, red, nir -- core 10m bands
  swir16, swir22 -- 20m, resampled to the 10m grid (nearest) for a uniform stack
  scl -- 20m Scene Classification Layer, resampled the same way, used to mask
         cloud/cloud-shadow/cirrus pixels (SCL classes 3, 8, 9, 10) out of any
         per-pixel baseline built from these dates, rather than trusting a
         by-eye cloud check the way the manual recheck did for the SAR work.

Output: validation/s2_bands/<site>/<item_id>.tif, 7 bands in the order
above, float32 holding the RAW L2A digital numbers (no scale/offset applied;
Earth Search COGs already have the +1000 BOA offset removed, so DN are on one
scale before and after the Jan 2022 processing change). 10 m bands are read
exactly on the output grid; 20 m bands are windowed reads resampled onto it
(both fixed 2026-11-06, see fetch_scene_bands).

Usage:
    python fetch_s2_bands.py
"""
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pystac_client import Client as StacClient
from rasterio.enums import Resampling
from rasterio.warp import reproject

S2_STAC_URL = "https://earth-search.aws.element84.com/v1"
VALIDATION_DIR = Path(__file__).parent
SAR_BOUNDS_DIR = Path(__file__).parent.parent / "sar_bounds"
S2_SCENES_DIR = Path(__file__).parent.parent.parent / "s2_pipeline" / "scenes"
OUT_DIR = Path(__file__).parent / "s2_bands"
SITES = ["port_au_prince_main", "port_lafito", "cap_haitien_port"]
BANDS = ["blue", "green", "red", "nir", "swir16", "swir22", "scl"]
PAD_M = 200
ITEM_ID_RE = re.compile(r"(S2[A-D]_[0-9A-Z]+_\d{8}_\d+_L2A)_visual\.tif$")


def fetch_scene_bands(site, item_id, s2_client):
    out_path = OUT_DIR / site / f"{item_id}.tif"
    if out_path.exists():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = list(s2_client.search(collections=["sentinel-2-l2a"], ids=[item_id]).items())
    if not results:
        print(f"  WARNING: STAC lookup failed for {item_id}")
        return None
    item = results[0]

    dock = gpd.read_file(SAR_BOUNDS_DIR / f"{site}_dock_zone.geojson")
    with rasterio.open(item.assets["red"].href) as ref:
        dock_proj = dock.to_crs(ref.crs)
        minx, miny, maxx, maxy = dock_proj.total_bounds
        minx -= PAD_M; miny -= PAD_M; maxx += PAD_M; maxy += PAD_M
        window = rasterio.windows.from_bounds(minx, miny, maxx, maxy, ref.transform)
        window = window.round_offsets().round_lengths()
        ref_transform = ref.window_transform(window)
        ref_grid = ref.transform  # the 10 m source grid the rounded window is defined on
        ref_crs = ref.crs
        ref_shape = (int(window.height), int(window.width))

    stack = np.zeros((len(BANDS), *ref_shape), dtype=np.float32)
    for i, band in enumerate(BANDS):
        href = item.assets[band].href
        with rasterio.open(href) as src:
            if src.crs == ref_crs and src.transform == ref_grid:
                # Same 10 m grid as the reference band: read EXACTLY the rounded window that
                # ref_transform describes. (Fixed 2026-11-06: this used to re-derive an unrounded
                # window and resample it to ref_shape; with a fractional offset >= 0.5 px, GDAL's
                # nearest sampling landed one pixel off ref_transform: verified (+1,+1) px at
                # port_au_prince_main and partly at cap_haitien_port.)
                arr = src.read(1, window=window, boundless=True, fill_value=0)
            else:
                # Other resolutions (20 m swir/scl): read only the window around the crop (+2 px
                # margin), then resample onto ref_transform. Reprojecting rasterio.band(src, 1)
                # used to download the whole 110 km tile for every pass.
                m = 2 * abs(src.transform.a)
                win = rasterio.windows.from_bounds(ref_transform.c - m, ref_transform.f + ref_transform.e * ref_shape[0] - m,
                                                   ref_transform.c + ref_transform.a * ref_shape[1] + m, ref_transform.f + m,
                                                   src.transform).round_offsets().round_lengths()
                sub = src.read(1, window=win, boundless=True, fill_value=0)
                arr = np.zeros(ref_shape, dtype=sub.dtype)
                reproject(sub, arr, src_transform=src.window_transform(win), src_crs=src.crs,
                          dst_transform=ref_transform, dst_crs=ref_crs, resampling=Resampling.nearest)
        stack[i] = arr.astype(np.float32)

    with rasterio.open(out_path, "w", driver="GTiff", height=ref_shape[0], width=ref_shape[1],
                        count=len(BANDS), dtype="float32", crs=ref_crs, transform=ref_transform,
                        compress="deflate") as dst:
        dst.write(stack)
        dst.descriptions = tuple(BANDS)
    return out_path


def monthly_item_ids(site):
    """Item IDs embedded in s2_pipeline's already-downloaded monthly-pick
    filenames -- broader (and independently chosen) coverage than the
    47-image pair dataset, used here to give the water-frequency baseline
    more history and --monthly-summary full monthly coverage, the same way
    detect_docked_ships.py uses all 79 SAR scenes, not just the 47 paired
    with optical."""
    site_dir = S2_SCENES_DIR / site
    if not site_dir.exists():
        return []
    ids = []
    for p in site_dir.glob("*_visual.tif"):
        m = ITEM_ID_RE.search(p.name)
        if m:
            ids.append(m.group(1))
    return sorted(set(ids))


def main():
    s2_client = StacClient.open(S2_STAC_URL)
    pair_manifest = json.loads((VALIDATION_DIR / "pair_comparisons" / "manifest.json").read_text())

    per_site_ids = {site: set() for site in SITES}
    for r in pair_manifest:
        if r["source"] == "S2":
            per_site_ids[r["site"]].add(r["item_id"])
    for site in SITES:
        before = len(per_site_ids[site])
        per_site_ids[site].update(monthly_item_ids(site))
        print(f"{site}: {before} from pair manifest, {len(per_site_ids[site])} total after adding monthly scenes")

    ok, failed = 0, 0
    for site in SITES:
        for item_id in sorted(per_site_ids[site]):
            path = fetch_scene_bands(site, item_id, s2_client)
            if path:
                print(f"[{site}] {item_id}: -> {path.name}")
                ok += 1
            else:
                failed += 1
    print(f"\n{ok} fetched/cached, {failed} failed")


if __name__ == "__main__":
    main()
