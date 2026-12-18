#!/usr/bin/env python3
"""
Pier-detector filter, stage F4: stage the detections the filter is least sure about for
review in sar_pipeline/review_tool.py (uncertainty sampling, one labelling round).

Pier-detector filter (optical_ml/dock_filter/):
  F1. build_features.py            features + labels (also reads the labels from this round)
  F2. train_eval.py                classifier + grouped cross-validation
  F3. apply_filter.py              filtered columns in the daily table
  F4. prepare_uncertain_review.py  this script; then review, then re-run F1 -> F2 -> F3

Selection, from water-flip detections that have NO label yet:
  - the most uncertain first: |p_vessel - threshold| smallest (dock_filter/detections_scored.csv)
  - per-port quotas (--per-site, default Lafito 15, Cap-Haitien 15, Port-au-Prince 10): the
    filter is weakest at Lafito and in Cap-Haitien's inner basin
  - at most one per pass, and at most two within 60 m of each other (no labelling the same berth
    over and over)
The reviewer never sees p_vessel: the queue shows the detection and its source only.

Review-tool inputs (round folder, default dock_filter/review_round1/):
  detections/<site>/<item_id>_docked.geojson   one queued detection per pass
  review_data/                                  this round's decisions, separate from every other set
  manifest.csv                                  p_vessel per queued detection (for later analysis)
Imagery: the run's dock-zone band crops (<run>/s2_bands; blue, green, red are bands 1-3, as
review_tool expects), so nothing new is downloaded.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OML = HERE.parent
HAITI = OML.parent


def dist_m(a, b):
    return math.hypot((a[0] - b[0]) * 105000, (a[1] - b[1]) * 111000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round-dir", type=Path, default=HERE / "review_round1")
    ap.add_argument("--run-dir", type=Path, default=OML / "daily5y")
    ap.add_argument("--per-site", default="port_lafito=15,cap_haitien_port=15,port_au_prince_main=10")
    args = ap.parse_args()
    quotas = {k: int(v) for k, v in (x.split("=") for x in args.per_site.split(","))}
    import joblib
    thr = joblib.load(HERE / "model.joblib")["thresholds"]["keep90"]

    sc = pd.read_csv(HERE / "detections_scored.csv")
    feats = pd.read_csv(HERE / "features.csv")
    # same rows in the same order (apply_filter.py writes detections_scored from features.csv);
    # join by position, not on float lon/lat, which don't round-trip exactly through CSV
    assert (sc[["site", "date", "item_id"]].values == feats[["site", "date", "item_id"]].values).all()
    for c in ("area_px", "bbox_w", "bbox_h"):
        sc[c] = feats[c].values
    pool = sc[sc["label"].isna()].copy()
    pool["uncertainty"] = (pool["p_vessel"] - thr).abs()
    pool = pool.sort_values("uncertainty")

    picked = []
    for site, q in quotas.items():
        got = []
        for r in pool[pool.site == site].itertuples():
            if any(g.item_id == r.item_id for g in got):
                continue  # one per pass
            if sum(dist_m((g.lon, g.lat), (r.lon, r.lat)) <= 60 for g in got) >= 2:
                continue  # at most two at the same spot
            got.append(r)
            if len(got) == q:
                break
        picked += got
        print(f"{site:20s} {len(got)} queued, p_vessel {min(g.p_vessel for g in got):.2f}-"
              f"{max(g.p_vessel for g in got):.2f} (threshold {thr:.2f})")

    det_dir = args.round_dir / "detections"
    for r in picked:
        out = det_dir / r.site / f"{r.item_id}_docked.geojson"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"type": "FeatureCollection", "features": [{
            "type": "Feature", "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
            "properties": {"site": r.site, "item_id": r.item_id, "date": r.date, "source": "water_flip",
                           "area_px": int(r.area_px), "bbox_w_px": int(r.bbox_w), "bbox_h_px": int(r.bbox_h)}}]}))
    (args.round_dir / "review_data").mkdir(parents=True, exist_ok=True)
    with open(args.round_dir / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["site", "date", "item_id", "lon", "lat", "p_vessel"])
        for r in picked:
            w.writerow([r.site, r.date, r.item_id, r.lon, r.lat, round(r.p_vessel, 4)])
    bands = args.run_dir / "s2_bands"
    print(f"\n{len(picked)} detections staged in {args.round_dir}\n\nLaunch (spatial env):\n"
          f"  cd {HAITI / 'sar_pipeline'}\n  python review_tool.py --detections-dir {det_dir} \\\n"
          f"    --bands-dir {bands} --review-data-dir {args.round_dir / 'review_data'} --canvas-size 700")


if __name__ == "__main__":
    main()
