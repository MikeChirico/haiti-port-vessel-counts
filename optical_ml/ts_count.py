#!/usr/bin/env python3
"""
Time-series stage T5: count ships per selected pass with the validated combined
detector, then aggregate to a monthly estimate per port.

Detector (validated 2026-10-07 on 62 labeled images: recall 0.80, docked recall 0.60,
precision 0.42, count r 0.79; see README "Results — combined detector"):
  - open water: AI2 Sentinel-2 detector, score >= --ai2-thr (0.8), centre inside the
    site's count area and outside the dock-zone polygon
  - dock zones: NDWI water-flip detector (sar_pipeline/detect_docked_ships_optical.py,
    production defaults), keeping only flips on the connected sea body (sea-only filter,
    combined_detector.sea_mask). Its "usually water" baseline is built from the
    3-year timeseries/s2_bands/ set.

Monthly estimate = average number of vessels present per clear pass:
  mean(open-water count over all passes in the month)
  + mean(docked count over passes whose dock zone was usable, i.e. not >50% cloud)
It's a snapshot average ("boats in port at a typical pass time"), not a count of distinct
vessel visits. Months with no usable pass, or no pass with a usable dock zone, have a blank
estimate (mean_open is still given), never zero or a partial total.

Caveats, carried over from validation:
  - Counts run high relative to the human labels (combined/labels = 1.9x at 0.8). Many of
    those extra detections are real small boats the labels skipped, so the absolute level
    is uncertain. Month-to-month changes are better supported than the absolute level
    (count r 0.79 vs labels).
  - Docked recall is 0.60, and port_lafito precision is low (0.19), so treat Lafito's
    docked component as an upper-biased screening number.
  - 1-4 passes per month: a single busy or quiet day moves a month a lot. n_passes is
    reported with every month.

Output: timeseries/pass_counts.csv, timeseries/monthly_counts.csv, and
timeseries/pass_detections/<site>/<site>_<date>_<acq>.geojson (the exact detections counted
for each pass, source ai2 | water_flip; read by prepare_timeseries_review.py)
Run in the `spatial` env (needs the sar_pipeline geopandas imports).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point

import combined_detector as cd
from haiti_labels import acquisition_key, load_labeled_images

HERE = Path(__file__).parent
TS = HERE / "timeseries"


def main():
    global TS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ai2-thr", type=float, default=0.8)
    ap.add_argument("--ts-dir", type=Path, default=TS, help="run folder (selected.csv, s2_bands/, pred_ai2/)")
    ap.add_argument("--baseline", type=Path, default=None,
                    help="passes forming the water-flip 'usually water' baseline (default <ts-dir>/baseline_passes.csv)")
    args = ap.parse_args()
    TS = args.ts_dir
    cd.ddo.BANDS_DIR = TS / "s2_bands"  # 3-year baseline, not the validation cache

    ext = {}
    for im in load_labeled_images(dedupe=False):
        ext[im["site"]] = im
    passes = list(csv.DictReader(open(TS / "selected.csv")))

    # Every band crop in the run folder joins the water-flip "usually water" baseline, so a stale
    # extra file (e.g. another processing version of a selected pass) would silently weight that
    # date twice. Refuse to run unless the crops are exactly the selected passes.
    selected_items = {(p["site"], p["item_id"]) for p in passes}
    on_disk = {(f.parent.name, f.stem) for f in (TS / "s2_bands").glob("*/*.tif")}
    stale = sorted(on_disk - selected_items)
    if stale:
        raise SystemExit(f"{len(stale)} band crop(s) in {TS / 's2_bands'} are not in selected.csv "
                         f"(e.g. {stale[:3]}); remove them so the water-flip baseline uses only selected passes")

    # The water-flip baseline is a FIXED pass list. Built from every pass on disk, it shifted whenever
    # passes were added: extending to 2017 changed pier counts on 290 already-published port-days
    # (found 2026-12-10). baseline_passes.csv = the Oct 2021 - 2 Dec 2026 run's selected.csv. Passes
    # outside it are tested against it; passes inside it are left out of their own baseline as before.
    bfile = args.baseline or TS / "baseline_passes.csv"
    if not bfile.exists():
        raise SystemExit(f"{bfile} missing: copy the selected.csv that defines the baseline there")
    base = defaultdict(set)
    for r in csv.DictReader(open(bfile)):
        base[r["site"]].add(r["item_id"])

    flip = {}  # (site, item_id) -> (detections or None if dock zone cloudy, crs)
    for site in sorted({p["site"] for p in passes}):
        results, _, dcrs = cd.ddo.detect_all(site, baseline_ids=base[site])
        sea = cd.sea_mask(site)
        for r in results:
            # row/col are pixel-index centroids (pixel centres at integers): round() picks the pixel
            dets = [d for d in r["detections"] if sea[int(round(d["row"])), int(round(d["col"]))]]
            flip[(site, r["item_id"])] = (None if r["skipped"] else dets, str(dcrs))
        print(f"{site}: water-flip baseline from {len(base[site])} fixed passes; {len(results)} passes tested")

    rows = []
    for p in passes:
        site, acq = p["site"], acquisition_key(p["item_id"])
        f = TS / "pred_ai2" / site / f"{site}_{p['date']}_{acq}.geojson"
        if not f.exists():
            continue  # L1C chip missing (e.g. not in the GCS archive)
        pred = json.loads(f.read_text())
        im = ext[site]
        a, _, c, _, e, top = im["transform"]
        x0, x1, y0, y1 = c, c + a * im["width"], top + e * im["height"], top
        poly = cd.dock_polygon(site, pred["crs_map"])
        if (site, p["item_id"]) in flip:
            dets, dcrs = flip[(site, p["item_id"])]
            dock_status = "usable" if dets is not None else "cloudy"
            if dcrs != pred["crs_map"]:
                raise ValueError(f"{site} {p['item_id']}: water-flip CRS {dcrs} != AI2 chip CRS {pred['crs_map']}")
        else:
            dets, dock_status = None, "missing"  # no band crop for this pass (fetch failed)
        n_open = 0
        kept = []
        for ft in pred["features"]:
            q = ft["properties"]
            if q["score"] < args.ai2_thr or not (x0 <= q["map_x"] <= x1 and y0 <= q["map_y"] <= y1):
                continue
            if poly.contains(Point(q["map_x"], q["map_y"])):
                # The dock zone belongs to the water-flip detector. When its result is missing
                # (cloudy / no crop) the dock zone is unmeasured: AI2 hits there must not be
                # counted as open water (fixed 2026-11-06: they were, inflating n_open).
                continue
            n_open += 1
            bx = q["box_px"]
            kept.append({"geometry": ft["geometry"], "source": "ai2", "score": q["score"],
                         "bbox_w_px": round(bx[2] - bx[0]), "bbox_h_px": round(bx[3] - bx[1])})
        to_ll = Transformer.from_crs(pred["crs_map"], "EPSG:4326", always_xy=True)
        for d in dets or []:
            lon, lat = to_ll.transform(d["x"], d["y"])
            kept.append({"geometry": {"type": "Point", "coordinates": [lon, lat]}, "source": "water_flip",
                         "score": 1.0, "area_px": d["area_px"], "bbox_w_px": d["bbox_w_px"],
                         "bbox_h_px": d["bbox_h_px"]})
        out = TS / "pass_detections" / site / f"{site}_{p['date']}_{acq}.geojson"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"type": "FeatureCollection", "site": site, "date": p["date"],
                                   "item_id": p["item_id"], "dock_usable": dets is not None,
                                   "dock_status": dock_status,
                                   "features": [{"type": "Feature", "geometry": k.pop("geometry"), "properties": k}
                                                for k in kept]}))
        rows.append({"site": site, "date": p["date"], "item_id": p["item_id"], "aoi_clear": p["aoi_clear"],
                     "n_open": n_open, "n_docked": "" if dets is None else len(dets),
                     "dock_usable": dets is not None, "dock_status": dock_status})
    with open(TS / "pass_counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    by = defaultdict(list)
    for r in rows:
        by[(r["site"], r["date"][:7])].append(r)
    months = sorted({r["date"][:7] for r in passes})
    out = []
    for site in sorted({r["site"] for r in rows}):
        for m in months:
            rs = by.get((site, m), [])
            dock = [int(r["n_docked"]) for r in rs if r["dock_usable"]]
            op = [r["n_open"] for r in rs]
            # no usable dock zone in the month: the total is unknown, not "open water only"
            # (fixed 2026-11-06: it used to fall back to mean(open), a silent partial total)
            est = (np.mean(op) + np.mean(dock)) if rs and dock else None
            out.append({"site": site, "month": m, "n_passes": len(rs), "n_dock_usable": len(dock),
                        "mean_open": round(float(np.mean(op)), 2) if rs else "",
                        "mean_docked": round(float(np.mean(dock)), 2) if dock else "",
                        "estimate": round(float(est), 2) if est is not None else "",
                        "min_pass_total": min(r["n_open"] + int(r["n_docked"] or 0) for r in rs) if rs else "",
                        "max_pass_total": max(r["n_open"] + int(r["n_docked"] or 0) for r in rs) if rs else "",
                        "dates": " ".join(r["date"] for r in rs)})
    with open(TS / "monthly_counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"{len(rows)} passes counted -> {TS}/pass_counts.csv, {TS}/monthly_counts.csv")
    for site in sorted({o["site"] for o in out}):
        so = [o for o in out if o["site"] == site]
        est = [o["estimate"] for o in so if o["estimate"] != ""]
        print(f"  {site:20s} months with estimate {len(est)}/{len(so)}  mean {np.mean(est):.2f}  "
              f"range {min(est):.2f}-{max(est):.2f}")


if __name__ == "__main__":
    main()
