#!/usr/bin/env python3
"""
CA-CFAR ship detection on a calibrated, geocoded Sentinel-1 sigma0 GeoTIFF.

Pipeline stage 3, see download_s1.py header for the full stage list.

Method: cell-averaging CFAR. For every pixel, estimate the local sea-clutter
background from a square annulus around it (skipping a guard band so the
ship's own bright pixels don't pollute its own background estimate), then
flag the pixel as a target if it exceeds the background by enough. Mean/std
over the annulus are computed with box-filter sums (big window minus small
window) rather than a per-pixel loop or a true disk kernel -- an approximate
but fast enough not to choke on a full Sentinel-1 scene.

Two threshold modes (--method):
  - k-sigma (default): background_mean + k * background_std. No clutter
    distribution assumed, just "how many local std devs above background."
  - cfar: background_mean * (Pfa^(-1/N) - 1), the textbook CA-CFAR formula
    assuming exponential-distributed sea-clutter intensity (holds reasonably
    well for calibrated sigma0 under fully-developed speckle). More
    principled, but only as good as that assumption -- swell, wind rows, and
    ship wakes all violate it and will push the real false-alarm rate above
    the nominal --pfa either way.

Detections are restricted to the site's search AOI (sar_bounds/<site>_search_aoi.shp,
see bootstrap_search_aoi.py) so shoreline/pier/breakwater clutter outside
the port's water doesn't get flagged as a ship. Blobs touching the AOI
raster's border are dropped (the background window is unreliable right at
the edge -- same reasoning as ../ais_pipeline/density_raster_bounds.py's
border rule).

Not yet validated against a real Haiti scene -- no Earthdata credentials are
configured on this machine, so nothing has actually been downloaded through
this pipeline yet. Before trusting a count:
  - Visually check detections against the scene in QGIS on a handful of
    dates per site.
  - Sweep --k-sigma (or --pfa) and --min-size-px, watch how much the count
    moves -- same "stability across nearby parameter choices raises
    confidence" logic as ../ais_pipeline/README.md.
  - A moored ship and a persistent bright wave crest/wake look similar to
    CA-CFAR at a single pixel; cross-check whether detections cluster where
    ../ais_bounds/ already says ships anchor, and whether the same
    detections persist across a couple of consecutive passes rather than
    appearing once and vanishing.

Usage:
    python detect_ships.py --geotiff ./calibrated/S1A..._vv_sigma0_geocoded.tif \
        --site port_au_prince_main --outdir ./out
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from scipy.ndimage import binary_closing, binary_erosion, binary_opening, uniform_filter
from shapely.geometry import Point
from skimage.filters import threshold_otsu
from skimage.measure import label as sk_label, regionprops

sys.path.insert(0, str(Path(__file__).parent.parent / "ais_pipeline"))
from geo_io import geojson_to_shapefile  # noqa: E402

SCENE_DATE_RE = re.compile(r"S1[ABCD]_.*?(\d{8})T\d{6}_")


def scene_date_from_name(name: str):
    m = SCENE_DATE_RE.search(name)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y%m%d").date()


def annulus_stats(arr, inner_r, outer_r):
    """Mean and std over a square annulus [inner_r, outer_r] around each
    pixel: two uniform_filter box-sums, outer minus inner. NaNs (masked-out
    pixels) are excluded from both the sum and the count so they don't bias
    the background estimate near the AOI edge."""
    outer = 2 * outer_r + 1
    inner = 2 * inner_r + 1
    valid = np.isfinite(arr)
    filled = np.where(valid, arr, 0.0)

    def box_sum(a, size):
        return uniform_filter(a, size=size, mode="constant") * size ** 2

    outer_sum = box_sum(filled, outer)
    outer_n = box_sum(valid.astype(np.float64), outer)
    inner_sum = box_sum(filled, inner)
    inner_n = box_sum(valid.astype(np.float64), inner)

    ring_sum = outer_sum - inner_sum
    ring_n = np.clip(outer_n - inner_n, 1, None)
    mean = ring_sum / ring_n

    outer_sq = box_sum(filled ** 2, outer)
    inner_sq = box_sum(filled ** 2, inner)
    ring_sq = outer_sq - inner_sq
    var = np.clip(ring_sq / ring_n - mean ** 2, 0, None)
    return mean, np.sqrt(var), ring_sum, ring_n


def cfar_detect(sigma0, guard_px=3, bg_px=12, method="k-sigma", k_sigma=6.0, pfa=1e-6, min_valid_frac=0.5):
    mean, std, ring_sum, ring_n = annulus_stats(sigma0, guard_px, guard_px + bg_px)
    n_nominal = (2 * (guard_px + bg_px) + 1) ** 2 - (2 * guard_px + 1) ** 2
    if method == "cfar":
        # Rohling (1983) CA-CFAR for exponential clutter: Pfa = (1 + alpha)^-N,
        # where the test threshold is alpha * SUM(reference cells), not
        # alpha * mean -- for N in the hundreds (typical here), the correctly
        # solved alpha is small (~tens/N) precisely because it's scaling the
        # much larger sum, not the mean; using mean*(1+alpha) here would
        # silently threshold at barely above background and flood the output
        # with false positives.
        alpha = pfa ** (-1.0 / n_nominal) - 1.0
        threshold = alpha * ring_sum
    else:
        threshold = mean + k_sigma * std
    # Pixels near the water_mask()/AOI boundary have most of their annulus
    # excluded (land), so mean/std there are estimated from a handful of
    # samples -- confirmed on a real scene: without this, detections traced
    # the entire coastline in a solid ring instead of clustering at the port,
    # a classic CFAR coastal-edge artifact from unreliable background stats
    # rather than real targets. Requiring most of the nominal reference
    # window to still be valid water rejects those pixels as candidates
    # without shrinking the water mask itself (which would also exclude
    # genuine dockside ships sitting right at the shoreline).
    enough_reference = ring_n >= min_valid_frac * n_nominal
    target_mask = np.isfinite(sigma0) & enough_reference & (sigma0 > threshold)
    return target_mask, mean


def cluster_detections(mask, sigma0, background_mean, transform, min_size_px, max_size_px):
    """One record per connected blob of flagged pixels (4-connected, scipy's
    default -- two blobs touching only at a corner stay separate, see
    module docstring on why that's the right call for close-together ships).
    Beyond position/size, also computes the shape/contrast features
    discriminate_ships() filters on:
      - aspect_ratio: major/minor axis length from an ellipse fit to the
        blob (skimage's region moments) -- real ships are elongated, most
        clutter spikes and speckle blobs are closer to round.
      - solidity: blob area / convex-hull area -- how "filled in" the shape
        is, 1.0 for a solid blob, lower for fragmented/scattered pixels.
      - contrast_db: peak pixel's sigma0 (dB) minus the local background
        mean (dB) AT THAT PIXEL (the same annulus-mean array cfar_detect
        used for thresholding, so this is "how far above the water floor
        is this blob's brightest point," not just "above threshold at
        all" -- a blob that barely cleared the CFAR threshold has low
        contrast; a real corner-reflector return typically has very high
        contrast, often 15-20+ dB.
    Single/double-pixel blobs have no meaningful axis fit -- skimage
    returns minor_axis_length 0 for those, which would divide-by-zero into
    an aspect ratio; treated as aspect_ratio 1.0 (i.e. "not elongated") so
    they read as ship-unlikely by the shape filter rather than crashing or
    silently passing."""
    labeled = sk_label(mask, connectivity=1)  # connectivity=1 = 4-connected in 2D, matches the old scipy.ndimage.label default
    detections = []
    for region in regionprops(labeled):
        size = region.area
        if size < min_size_px or size > max_size_px:
            continue
        row_c, col_c = region.centroid
        x, y = transform * (col_c + 0.5, row_c + 0.5)

        minor = region.axis_minor_length
        major = region.axis_major_length
        aspect_ratio = (major / minor) if minor > 1e-6 else 1.0

        rows, cols = region.coords[:, 0], region.coords[:, 1]
        blob_vals = sigma0[rows, cols]
        peak_i = int(np.argmax(blob_vals))
        peak_row, peak_col = int(rows[peak_i]), int(cols[peak_i])
        peak_sigma0 = float(blob_vals[peak_i])
        bg_at_peak = float(background_mean[peak_row, peak_col])
        peak_db = 10 * np.log10(peak_sigma0) if peak_sigma0 > 0 else float("nan")
        contrast_db = (peak_db - 10 * np.log10(bg_at_peak)) if bg_at_peak > 0 else float("nan")

        detections.append({
            "row": row_c, "col": col_c, "x": x, "y": y, "area_px": int(size),
            "aspect_ratio": float(aspect_ratio), "solidity": float(region.solidity),
            "eccentricity": float(region.eccentricity), "contrast_db": contrast_db,
            "peak_db": peak_db,
        })
    return detections


def discriminate_ships(detections, min_aspect_ratio=1.0, min_contrast_db=0.0, min_solidity=0.0):
    """Post-CFAR shape/contrast filter -- rejects candidates that cleared
    the CFAR brightness threshold but don't look like a ship shape-wise.
    Defaults (1.0 / 0.0 / 0.0) are all no-ops.

    Left as a no-op deliberately, not just "not yet tuned": tested against
    validation/ground_truth_pairs.geojson (58 real human-labeled ships) via
    validation/analyze_discrimination_features.py, and aspect_ratio,
    solidity, eccentricity, and contrast_db all came back statistically
    indistinguishable between candidates near a labeled ship and candidates
    nowhere near one -- checked at four match radii (300/500/1000/2000m),
    same non-result at every one, not just a small-sample artifact at the
    tightest radius. Likely cause: candidate blobs are tiny (median 4-6px
    total area), too few pixels for an ellipse-fit aspect ratio or a
    contrast estimate to be reliable regardless of whether the blob is a
    real ship or a noise/wave spike -- shape/contrast engineering on the
    CFAR *output* doesn't have enough signal to work with here. Setting a
    threshold anyway, without evidence it separates the two populations,
    would cut real detections exactly as easily as clutter (worse: given
    the near-identical distributions, close to *randomly*). If picking this
    back up, the more promising directions surfaced by that analysis are
    upstream of this function: revisit whether CFAR's exponential-clutter
    assumption fits this coastal/speckle environment at all (see
    cfar_detect()'s own caveat on this), or move past hand-engineered
    features entirely to a learned classifier on raw sigma0 patches -- see
    sar_validation_findings memory for the full writeup."""
    return [d for d in detections
            if d["aspect_ratio"] >= min_aspect_ratio
            and d["solidity"] >= min_solidity
            and (np.isnan(d["contrast_db"]) or d["contrast_db"] >= min_contrast_db)]


def load_exclusion_zones(exclusion_geojson: Path, crs):
    """Reads sar_bounds/<site>_exclusion_mask.geojson (built by
    validation/build_exclusion_mask.py from cross-scene detection
    persistence + ground-truth distance -- see that script's docstring and
    validation/README.md's "Detections cluster at fixed locations" section
    for how these points were chosen). Returns (x, y, radius_m) tuples in
    the raster's own CRS so drop_excluded_locations() can compare directly
    against each detection's own x/y without a second reprojection."""
    if not exclusion_geojson.exists():
        return []
    gdf = gpd.read_file(exclusion_geojson).to_crs(crs)
    return [(geom.x, geom.y, props["radius_m"])
            for geom, props in zip(gdf.geometry, gdf.to_dict("records"))]


def drop_excluded_locations(detections, exclusion_zones):
    """Drops any detection centroid falling within radius_m of a known
    fixed non-ship source (pier/jetty/point layover, shallow-reef
    backscatter -- see load_exclusion_zones). A handful of exclusion zones
    against dozens of detections per scene is cheap to check directly,
    no spatial index needed."""
    if not exclusion_zones:
        return detections
    return [d for d in detections
            if not any((d["x"] - ex) ** 2 + (d["y"] - ey) ** 2 <= r ** 2 for ex, ey, r in exclusion_zones)]


def drop_border_touching(detections, shape, margin_px):
    """margin_px must be >= guard_px + bg_px: uniform_filter pads the raster
    edge with zeros (mode="constant"), which biases the background estimate
    low within one window radius of the edge and inflates false alarms right
    there -- confirmed empirically (~4x nominal Pfa) with too small a margin.
    A smaller margin here silently lets that biased band back in."""
    h, w = shape
    return [d for d in detections if margin_px < d["row"] < h - margin_px and margin_px < d["col"] < w - margin_px]


def load_aoi_mask(aoi_shp: Path, transform, shape, crs):
    gdf = gpd.read_file(aoi_shp).to_crs(crs)
    return ~geometry_mask(list(gdf.geometry), out_shape=shape, transform=transform, invert=False)


def water_mask(sigma0, smooth_px=9, shore_buffer_px=4):
    """Otsu-threshold the smoothed dB backscatter to separate water (low,
    near-uniform) from land (higher, textured). Added after running the
    detector on a real scene for the first time: the sar_bounds/*_search_aoi.shp
    polygons (see bootstrap_search_aoi.py) are explicitly a rough starting
    buffer, not a real coastline, and confirmed in practice to include enough
    city/terrain that CA-CFAR flagged 274 "detections" in one scene -- almost
    all of it buildings and mountain terrain, not ships, with the one obvious
    ship-like radar signature in the water lost in the noise. This is not a
    substitute for a hand-refined AOI (this project's established convention,
    see ../ais_pipeline/README.md), just a cheap automatic filter that turns
    out to matter a lot in practice: without it, CFAR's exponential/Gaussian
    clutter assumptions don't even approximately hold since they're being
    applied to a mix of sea clutter, urban clutter, and terrain layover/shadow
    that have wildly different statistics.

    Smoothing before thresholding suppresses speckle so Otsu sees two clean
    modes instead of a smeared one; morphological opening+closing afterward
    drops single-pixel misclassifications on both sides. Known failure mode:
    radar shadow on the far side of steep terrain reads as "water" (dark, like
    calm sea) -- harmless here since detect_ships.py already restricts to the
    AOI, which for these port sites doesn't reach into the mountains, but
    would need a real shadow mask (e.g. from a DEM + incidence angle) if this
    were ever pointed at a mountainous coastline.

    shore_buffer_px erodes the water side of the mask by a few pixels after
    cleanup. Also added after a real-scene test: even with min_valid_frac
    filtering out low-reference-count pixels in cfar_detect, detections still
    traced almost the *entire* coastline in a ring, including stretches with
    no port infrastructure nearby -- and the raw imagery itself shows a
    visibly brighter fringe right at the waterline. That's real near-shore
    SAR clutter (surf/shallow water backscatter, foreshortening from the
    adjacent terrain), not a statistics artifact, so the fix has to be
    keeping the CFAR search away from the immediate shoreline rather than
    just fixing the background estimate. Tradeoff: a ship moored flush
    against a seawall within ~1 buffer-width of the mapped shoreline can be
    missed. sar_pipeline's port AOIs are drawn wider than the anchorages
    themselves for exactly this kind of reason -- real anchorages/berths
    tend to sit off this immediate fringe anyway."""
    valid = np.isfinite(sigma0) & (sigma0 > 0)
    db = np.full(sigma0.shape, np.nan)
    db[valid] = 10 * np.log10(sigma0[valid])
    fill_value = np.nanmedian(db[valid]) if valid.any() else 0.0
    smoothed = uniform_filter(np.where(valid, db, fill_value), size=smooth_px)
    t = threshold_otsu(smoothed[valid])
    water = smoothed < t
    water = binary_opening(water, structure=np.ones((3, 3)))
    water = binary_closing(water, structure=np.ones((3, 3)))
    if shore_buffer_px > 0:
        water = binary_erosion(water, structure=np.ones((3, 3)), iterations=shore_buffer_px)
    return water & valid


def run(geotiff: Path, site_name: str, aoi_shp: Path, outdir: Path,
        method="k-sigma", k_sigma=6.0, pfa=1e-6, guard_px=3, bg_px=12,
        min_size_px=3, max_size_px=3000, mask_land=True,
        min_aspect_ratio=1.0, min_contrast_db=0.0, min_solidity=0.0,
        exclusion_shp: Path = None):
    with rasterio.open(geotiff) as src:
        sigma0 = src.read(1)
        transform = src.transform
        crs = src.crs

    if aoi_shp.exists():
        aoi_mask = load_aoi_mask(aoi_shp, transform, sigma0.shape, crs)
    else:
        print(f"WARNING: no AOI shapefile at {aoi_shp}, searching the whole scene extent -- "
              f"run bootstrap_search_aoi.py first for real use", file=sys.stderr)
        aoi_mask = np.ones_like(sigma0, dtype=bool)

    combined_mask = aoi_mask & water_mask(sigma0) if mask_land else aoi_mask
    # Land pixels are excluded here (not just from candidate detections below) so
    # they can't contaminate a nearby water pixel's CFAR background estimate either --
    # a pixel just offshore from a bright building would otherwise get an inflated
    # threshold and miss a real ship sitting right next to the dock.
    sigma0_masked = np.where(combined_mask, sigma0, np.nan)
    target_mask, background_mean = cfar_detect(sigma0_masked, guard_px=guard_px, bg_px=bg_px,
                                                method=method, k_sigma=k_sigma, pfa=pfa)
    detections = cluster_detections(target_mask, sigma0, background_mean, transform, min_size_px, max_size_px)
    detections = drop_border_touching(detections, sigma0.shape, margin_px=guard_px + bg_px)
    detections = discriminate_ships(detections, min_aspect_ratio=min_aspect_ratio,
                                     min_contrast_db=min_contrast_db, min_solidity=min_solidity)
    if exclusion_shp is False:
        exclusion_zones = []
    else:
        if exclusion_shp is None:
            exclusion_shp = Path(__file__).parent / "sar_bounds" / f"{site_name}_exclusion_mask.geojson"
        exclusion_zones = load_exclusion_zones(exclusion_shp, crs)
    detections = drop_excluded_locations(detections, exclusion_zones)

    scene_stem = geotiff.stem
    scene_date = scene_date_from_name(scene_stem)
    points_wgs84 = (
        gpd.GeoSeries([Point(d["x"], d["y"]) for d in detections], crs=crs).to_crs("EPSG:4326")
        if detections else gpd.GeoSeries([], crs="EPSG:4326")
    )

    def clean(v):
        # NaN isn't valid JSON (Python's json module emits a non-standard "NaN"
        # token by default, which not every downstream consumer accepts) --
        # contrast_db/peak_db can be NaN for a zero/negative peak pixel.
        return None if isinstance(v, float) and np.isnan(v) else v

    features = []
    for d, pt in zip(detections, points_wgs84):
        features.append({
            "type": "Feature",
            "properties": {
                "site": site_name,
                "scene": scene_stem,
                "date": scene_date.isoformat() if scene_date else None,
                "area_px": d["area_px"],
                "sigma0_db": float(10 * np.log10(sigma0[int(round(d["row"])), int(round(d["col"]))])),
                "aspect_ratio": clean(d["aspect_ratio"]),
                "solidity": clean(d["solidity"]),
                "eccentricity": clean(d["eccentricity"]),
                "contrast_db": clean(d["contrast_db"]),
                "peak_db": clean(d["peak_db"]),
            },
            "geometry": {"type": "Point", "coordinates": [pt.x, pt.y]},
        })

    # Written under outdir/<site>/ (not flat) so aggregate_traffic.py can recover
    # site + date for a zero-detection scene from the path/filename alone --
    # there's no feature to read "site"/"date" off when features is empty.
    site_outdir = outdir / site_name
    site_outdir.mkdir(parents=True, exist_ok=True)
    geojson_path = site_outdir / f"{scene_stem}_detections.geojson"
    geojson_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    if features:
        geojson_to_shapefile(geojson_path, site_outdir / f"{scene_stem}_detections.shp")
    print(f"[{scene_stem}] {len(features)} detection(s) within AOI")
    return geojson_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geotiff", required=True, type=Path)
    ap.add_argument("--site", required=True)
    ap.add_argument("--aoi", type=Path, default=None, help="defaults to sar_bounds/<site>_search_aoi.shp")
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--method", choices=["k-sigma", "cfar"], default="k-sigma")
    ap.add_argument("--k-sigma", type=float, default=6.0)
    ap.add_argument("--pfa", type=float, default=1e-6, help="only used with --method cfar")
    ap.add_argument("--guard-px", type=int, default=3)
    ap.add_argument("--bg-px", type=int, default=12)
    ap.add_argument("--min-size-px", type=int, default=3)
    ap.add_argument("--max-size-px", type=int, default=3000)
    ap.add_argument("--no-land-mask", action="store_true",
                     help="disable the Otsu water/land split -- for debugging only, "
                          "re-enables the land-clutter false positives it exists to fix")
    ap.add_argument("--min-aspect-ratio", type=float, default=1.0,
                     help="post-CFAR shape filter: reject blobs rounder than this "
                          "major/minor axis ratio (1.0 = no-op). See discriminate_ships().")
    ap.add_argument("--min-contrast-db", type=float, default=0.0,
                     help="post-CFAR filter: reject blobs whose peak pixel isn't at least "
                          "this many dB above the local background (0.0 = no-op).")
    ap.add_argument("--min-solidity", type=float, default=0.0,
                     help="post-CFAR filter: reject blobs less 'filled in' than this "
                          "(area / convex-hull area) fraction (0.0 = no-op).")
    ap.add_argument("--exclusion-mask", type=Path, default=None,
                     help="defaults to sar_bounds/<site>_exclusion_mask.geojson if present -- "
                          "drops detections at known fixed non-ship locations (see "
                          "validation/build_exclusion_mask.py and README.md).")
    ap.add_argument("--no-exclusion-mask", action="store_true",
                     help="disable the persistent-location exclusion filter entirely")
    args = ap.parse_args()

    aoi_shp = args.aoi or Path(__file__).parent / "sar_bounds" / f"{args.site}_search_aoi.shp"
    exclusion_shp = False if args.no_exclusion_mask else args.exclusion_mask
    run(args.geotiff, args.site, aoi_shp, args.outdir,
        method=args.method, k_sigma=args.k_sigma, pfa=args.pfa,
        guard_px=args.guard_px, bg_px=args.bg_px,
        min_size_px=args.min_size_px, max_size_px=args.max_size_px,
        mask_land=not args.no_land_mask,
        min_aspect_ratio=args.min_aspect_ratio, min_contrast_db=args.min_contrast_db,
        min_solidity=args.min_solidity, exclusion_shp=exclusion_shp)


if __name__ == "__main__":
    main()
