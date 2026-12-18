#!/usr/bin/env python3
"""
Stage 2b of optical_ml: combine the AI2 detector (open water) with the project's
NDWI water-flip docked-ship detector (sar_pipeline/detect_docked_ships_optical.py).

Pipeline (optical_ml/):
  1. fetch_l1c.py            -- L1C chips matching each labeled crop
  2. predict_ai2_s2.py       -- AI2 rslearn Sentinel-2 vessel detector, zero-shot
  2b. combined_detector.py   -- AI2 + docked-ship detector (this script)
  3. score_predictions.py    -- compare predictions to the human labels

Why: zero-shot AI2 found ships at anchor/underway well (count r ~0.8) but had 0
recall on ships tied up at a pier; the water-flip detector was built specifically
for pier-side ships inside hand-drawn dock zones (sar_bounds/<site>_dock_zone.geojson).

Modes (--mode):
  partition  AI2 detections OUTSIDE the dock-zone polygon + water-flip detections
             inside it. Each detector only answers the question it was built for.
  union      All AI2 detections + water-flip detections, dropping a water-flip
             detection that lies within DEDUPE_M of an AI2 detection scoring >= --ai2-thr.

--sea-only drops water-flip detections that aren't on the connected SEA body. Added
2026-10-07 after QC showed most port_lafito false alarms sat inland on the terminal
apron (pond/wet-ground pixels that are "usually water" by NDWI, so a dry day reads as
a flip). Sea = connected components of the site's usually-water mask (cloud-aware
water frequency over all cached dates >= 0.6) with >= SEA_MIN_PX pixels, dilated by SEA_DILATE_PX (30 m); a detection
is kept only if its centroid pixel is in that mask. A ship has to displace sea water,
so this costs nothing for real berthed ships.

Water-flip detections get score 1.0, so score_predictions.py's threshold sweep
only varies the AI2 part. Writes predictions/combined_<mode>/<site>/<chip>.geojson
in predict_ai2_s2.py's format, and prints a dock-zone-only count comparison
(labels inside the dock polygon vs AI2-only / water-flip-only / combined).

Caveats:
  - The water-flip detector only exists for dates cached in
    sar_pipeline/validation/s2_bands/ and skips dates whose dock zone is >50% cloud
    (SCL). Images without a usable water-flip result fall back to AI2 alone and are
    listed.
  - Its defaults (water_freq 0.6, min 8 / max 100 px) were set against review_tool.py
    labels, which partly overlap these test images, so its dock-zone numbers here are
    not fully independent.
  - Run in the `spatial` env (needs sar_pipeline's geopandas imports), with
    LD_LIBRARY_PATH set per project conventions.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import transform as shp_transform, unary_union

from haiti_labels import HAITI_GW, acquisition_key, load_labeled_images

sys.path.insert(0, str(HAITI_GW / "sar_pipeline"))
import detect_docked_ships_optical as ddo  # noqa: E402

HERE = Path(__file__).parent
AI2_DIR = HERE / "predictions" / "ai2_s2"
DOCK_ZONES = HAITI_GW / "sar_pipeline" / "sar_bounds"
DEDUPE_M = 100.0
SEA_MIN_PX = 2000  # 0.2 km^2 at 10 m: harbour water passes, inland ponds/puddles don't
SEA_DILATE_PX = 3  # 30 m, ~one hull width. NOT a priori: added after the undilated mask dropped real ships on the test labels


def sea_mask(site):
    """Connected sea body of the usually-water mask on validation/s2_bands' grid."""
    from scipy import ndimage
    item_ids, stack, cloud_mask, dock_mask, transform, crs = ddo.load_site_stack(site)
    water = np.stack([ddo.ndwi_water_mask(stack[i, 1], stack[i, 3]) for i in range(len(item_ids))])
    freq = (water & cloud_mask).sum(0) / np.maximum(cloud_mask.sum(0), 1)
    lab, n = ndimage.label(freq >= 0.6)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    sea = np.isin(lab, np.flatnonzero(sizes >= SEA_MIN_PX) + 1)
    # A berth that's often occupied isn't "usually water", so it can split off from the
    # sea body; grow the sea by ~one hull width so berth strips along the quay stay in.
    return ndimage.binary_dilation(sea, iterations=SEA_DILATE_PX)


def dock_polygon(site, crs):
    gj = json.loads((DOCK_ZONES / f"{site}_dock_zone.geojson").read_text())
    to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    return unary_union([shp_transform(to_map, shape(f["geometry"])) for f in gj["features"]])


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["partition", "union"], default="partition")
    ap.add_argument("--sea-only", action="store_true", help="keep only water-flip detections on the sea body")
    ap.add_argument("--ai2-thr", type=float, default=0.8,
                    help="AI2 score used for union dedupe and the dock-zone report (default 0.8)")
    args = ap.parse_args()
    out_dir = HERE / "predictions" / f"combined_{args.mode}{'_sea' if args.sea_only else ''}"

    images = load_labeled_images()
    dock_results = {}
    for site in sorted({im["site"] for im in images}):
        results, _, dock_crs = ddo.detect_all(site)  # production defaults
        if args.sea_only:
            sea = sea_mask(site)
            n0 = sum(len(r["detections"]) for r in results)
            for r in results:
                r["detections"] = [d for d in r["detections"] if sea[int(round(d["row"])), int(round(d["col"]))]]
            print(f"{site}: --sea-only kept {sum(len(r['detections']) for r in results)}/{n0} water-flip detections")
        for r in results:
            dock_results.setdefault((site, acquisition_key(r["item_id"])), []).append((r, str(dock_crs)))

    zone_rows = defaultdict(list)
    fallback = []
    for im in images:
        acq = acquisition_key(im["item_id"])
        name = f"{im['site']}_{im['date']}_{acq}"
        ai2_path = AI2_DIR / im["site"] / f"{name}.geojson"
        if not ai2_path.exists():
            continue
        ai2 = json.loads(ai2_path.read_text())
        crs = ai2["crs_map"]
        poly = dock_polygon(im["site"], crs)

        cands = dock_results.get((im["site"], acq), [])
        # prefer the exact processing version the label was drawn on, else any usable one
        cands.sort(key=lambda rc: (rc[0]["item_id"] != im["item_id"], rc[0]["skipped"] is not None))
        dock_dets, dock_ok = [], False
        if cands and not cands[0][0]["skipped"]:
            r, dcrs = cands[0]
            if dcrs != crs:
                raise ValueError(f"{name}: dock detector CRS {dcrs} != chip CRS {crs}")
            dock_dets, dock_ok = r["detections"], True
        else:
            fallback.append((name, "cloud" if cands else "no cached bands"))

        ai2_feats = ai2["features"]
        in_zone = [poly.contains(Point(f["properties"]["map_x"], f["properties"]["map_y"])) for f in ai2_feats]
        strong = [(f["properties"]["map_x"], f["properties"]["map_y"]) for f in ai2_feats
                  if f["properties"]["score"] >= args.ai2_thr]

        feats = []
        for f, z in zip(ai2_feats, in_zone):
            if args.mode == "partition" and z and dock_ok:
                continue  # dock zone belongs to the water-flip detector (when it has a result)
            g = json.loads(json.dumps(f))
            g["properties"]["source"] = "ai2"
            feats.append(g)
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        for d in dock_dets:
            if args.mode == "union" and any(np.hypot(d["x"] - x, d["y"] - y) <= DEDUPE_M for x, y in strong):
                continue
            lon, lat = to_ll.transform(d["x"], d["y"])
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                          "properties": {"score": 1.0, "map_x": float(d["x"]), "map_y": float(d["y"]),
                                         "source": "water_flip", "area_px": d["area_px"]}})
        out = out_dir / im["site"] / f"{name}.geojson"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({**{k: v for k, v in ai2.items() if k != "features"},
                                   "dock_detector_used": dock_ok, "features": feats}, indent=1))

        if dock_ok:  # dock-zone-only count comparison, AI2 at --ai2-thr
            gt_in = sum(poly.contains(Point(b["x"], b["y"])) for b in im["boxes"])
            ai2_in = sum(z and f["properties"]["score"] >= args.ai2_thr for f, z in zip(ai2_feats, in_zone))
            comb_in = sum(poly.contains(Point(f["properties"]["map_x"], f["properties"]["map_y"]))
                          for f in feats if f["properties"]["score"] >= args.ai2_thr)
            zone_rows[im["site"]].append((gt_in, ai2_in, len(dock_dets), comb_in))

    print(f"mode={args.mode}  -> {out_dir}")
    print(f"{len(fallback)} image(s) without a usable water-flip result (AI2 only there):")
    for n, why in fallback:
        print(f"  {n}: {why}")
    print(f"\nDock-zone-only counts (labels inside the dock polygon), AI2 at >= {args.ai2_thr}:")
    print(f"{'site':20s} {'n':>3} {'GT':>4} | {'AI2':>4} MAE    r   | {'flip':>4} MAE    r   | {'comb':>4} MAE    r")
    allr = []
    for site, rows in sorted(zone_rows.items()):
        allr += rows
    for site, rows in sorted(zone_rows.items()) + [("ALL", allr)]:
        a = np.array(rows)
        gt = a[:, 0]
        cells = []
        for j in (1, 2, 3):
            cells.append(f"{a[:, j].sum():4d} {np.abs(a[:, j] - gt).mean():4.2f} {pearson(a[:, j], gt):5.2f}")
        print(f"{site:20s} {len(a):3d} {gt.sum():4d} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
