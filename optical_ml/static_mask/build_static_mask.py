#!/usr/bin/env python3
"""
Static-location mask: find places where counted detections keep appearing at the same spot
across many images and are not vessel traffic, and write a mask that removes them from counts.

Pipeline position (optical_ml/): after vessel_size/predict_size.py, before export_counts.py,
which applies the mask.

Method:
  1. Cluster every COUNTED detection of the run (vessel_size/detections_size.csv,
     counted_filtered = True; AI2 open water + pier detections kept by the filter) per port with
     DBSCAN (40 m, >= 3 detections).
  2. Describe each cluster:
       n_dates / occupancy  clear days with a detection there (share of the port's observed days)
       spread_m             median distance of its detections from the cluster centre: a fixed
                            object stays within a few metres, while anchored ships swing and
                            different ships berth at different points
       span_days            first to last date
       review               Valid / Invalid decisions within 50 m from every human review set
                            (60-pass review, sar_pipeline/review_data, dock_filter review rounds)
  3. Mask a cluster if EITHER
       (a) static object:     spread <= --static-spread-m (15) AND occupancy >= --static-occ (0.40)
                              AND span >= --static-span-days (365)
       (b) often mislabelled: >= --min-reviews (5) review decisions, >= --invalid-share (0.70) Invalid,
                              AND at most --max-valid (1) Valid. A spot with more Valid calls is a real
                              berth where vessels are hard to see: masking it would delete real ships
                              (tested 2026-10-22: masking the Lafito quay removed its only berth and cut
                              reviewed-pass counts from 9 to 3 against a true 6). It's FLAGGED instead.
     Busy berths are NOT masked by design: they recur, but intermittently and at varying
     positions, and reviewers mark them Valid.
  4. Mask radius = 90th-percentile distance of the cluster's detections from its centre + 10 m,
     between 30 and 100 m.

Also listed (not masked): "recurring berth" spots, i.e. spread <= 15 m over >= 1 year that
reviewers mostly marked Valid. For pier (water-flip) detections a small spread does NOT mean a
single object: every ship at a berth is detected at the berth position. One of these
(port_au_prince_main:5) looks like a permanently moored barge in every image checked. Whether
such a vessel counts as traffic is a judgement call; mask it with --also-mask <cluster_id,...>.

Outputs (static_mask/):
  static_mask.geojson   masked locations: centre, radius_m, reason, statistics
  clusters.csv          every recurring cluster with its statistics and decision
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.cluster import DBSCAN

HERE = Path(__file__).resolve().parent
OML = HERE.parent
HAITI = OML.parent


def review_points(to_m):
    files = [OML / "timeseries/review_sample/review_data/review_state.json",
             HAITI / "sar_pipeline/review_data/review_state.json",
             *map(Path, glob.glob(str(OML / "dock_filter/review_round*/review_data/review_state.json")))]
    rows = []
    for f in files:
        for k, v in json.loads(f.read_text()).items():
            if k.endswith("|scene") or v.get("status") not in ("valid", "invalid"):
                continue
            x, y = to_m.transform(v["lon"], v["lat"])
            rows.append((v["site"], x, y, v["status"]))
    return pd.DataFrame(rows, columns=["site", "x", "y", "status"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--static-spread-m", type=float, default=15)
    ap.add_argument("--static-occ", type=float, default=0.40)
    ap.add_argument("--static-span-days", type=int, default=365)
    ap.add_argument("--min-reviews", type=int, default=5)
    ap.add_argument("--invalid-share", type=float, default=0.70)
    ap.add_argument("--max-valid", type=int, default=1,
                    help="an often-mislabelled spot is masked only if reviewers found at most this many real "
                         "vessels there; otherwise it's a hard-to-see berth, flagged but left to the pier filter")
    ap.add_argument("--also-mask", default="", help="extra cluster ids to mask (from clusters.csv), comma-separated")
    args = ap.parse_args()
    extra = {c.strip() for c in args.also_mask.split(",") if c.strip()}

    to_m = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)
    to_ll = Transformer.from_crs("EPSG:32618", "EPSG:4326", always_xy=True)
    D = pd.read_csv(OML / "vessel_size/detections_size.csv")
    D = D[D.counted_filtered]
    D["x"], D["y"] = to_m.transform(D.lon.values, D.lat.values)
    daily = pd.read_csv(OML / "daily5y/daily_vessel_counts_sized.csv")
    n_obs = daily[daily.status == "observed"].groupby("site").size().to_dict()
    rev = review_points(to_m)

    rows = []
    for site, g in D.groupby("site"):
        lab = DBSCAN(eps=40, min_samples=3).fit_predict(g[["x", "y"]].values)
        g = g.assign(c=lab)
        for c, h in g[g.c >= 0].groupby("c"):
            cx, cy = h.x.mean(), h.y.mean()
            d = np.hypot(h.x - cx, h.y - cy)
            dates = sorted(h.date.unique())
            r = rev[(rev.site == site) & (np.hypot(rev.x - cx, rev.y - cy) <= 50)]
            nv, ni = int((r.status == "valid").sum()), int((r.status == "invalid").sum())
            occ = len(dates) / n_obs[site]
            span = (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days
            spread = float(np.median(d))
            static = spread <= args.static_spread_m and occ >= args.static_occ and span >= args.static_span_days
            mislab_spot = (nv + ni) >= args.min_reviews and ni / (nv + ni) >= args.invalid_share
            mislab = mislab_spot and nv <= args.max_valid
            cid = f"{site}:{c}"
            reasons = [n for n, ok in (("static object", static), ("often mislabelled", mislab),
                                       ("added by --also-mask", cid in extra)) if ok]
            static_vessel = (not reasons and spread <= args.static_spread_m and span >= 365 and nv > ni)
            lon, lat = to_ll.transform(cx, cy)
            rows.append({"cluster_id": cid, "site": site, "lon": round(lon, 6), "lat": round(lat, 6),
                         "n_dates": len(dates), "occupancy": round(occ, 3), "first": dates[0], "last": dates[-1],
                         "span_days": span, "spread_m": round(spread, 1),
                         "radius_m": round(float(np.clip(np.percentile(d, 90) + 10, 30, 100)), 0),
                         "source": "ai2" if (h.source == "ai2").mean() >= 0.5 else "water_flip",
                         "median_length_m": round(float(h.length_m.median())),
                         "review_valid": nv, "review_invalid": ni,
                         "decision": "MASK: " + " + ".join(reasons) if reasons else
                                     ("FLAG only: often mislabelled, but reviewers found real vessels here "
                                      "(berth; left to the pier filter)" if mislab_spot else
                                      "keep (recurring berth, reviewers mostly Valid)" if static_vessel else "keep")})
    C = pd.DataFrame(rows).sort_values(["decision", "n_dates"], ascending=[True, False])
    C.to_csv(HERE / "clusters.csv", index=False)
    M = C[C.decision.str.startswith("MASK")]
    fc = {"type": "FeatureCollection", "features": [{
        "type": "Feature", "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
        "properties": {k: (v.item() if hasattr(v, "item") else v) for k, v in r._asdict().items()
                       if k not in ("Index", "lon", "lat")}} for r in M.itertuples()]}
    (HERE / "static_mask.geojson").write_text(json.dumps(fc, indent=1))
    print(f"{len(C)} recurring clusters; {len(M)} masked -> static_mask/static_mask.geojson")
    cols = ["cluster_id", "n_dates", "occupancy", "spread_m", "radius_m", "source", "median_length_m",
            "review_valid", "review_invalid", "decision"]
    print(C[C.decision != "keep"][cols].to_string(index=False))


if __name__ == "__main__":
    main()
