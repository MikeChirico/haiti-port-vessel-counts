#!/usr/bin/env python3
"""
Time-series stage T8: score the 3-year pipeline against the human review of the
60-pass stratified sample (prepare_timeseries_review.py -> sar_pipeline/review_tool.py).

Ground truth per pass = detections judged to be vessels + missed vessels the reviewer added.
  - precision = vessel detections / judged detections
  - recall    = vessel detections / (vessel detections + added misses)
  - count     = pipeline total vs true total per pass: MAE, ratio, Pearson r
Reported overall, by site, by stratum (high / low / random) and by detector source
(ai2 open water, water_flip docked).

Decisions:
  - A detection whose box was EDITED but never marked v/x is treated as a vessel in
    the main result ("implied valid": Edit Box redraws a box onto a hull, and 21 of 24
    explicitly-marked edited boxes were Valid). --strict excludes them instead.
  - Skipped detections are excluded from precision and counts.
  - Passes whose scene check is Invalid (unreadable) or not done are excluded from
    recall and counts (no complete truth for them).
  - Added boxes are kept only if their centre is inside the site's count area (the
    view and panning extend past it), and are dropped as duplicates if within
    DUP_M of a detection that was judged a vessel.

Output: printed tables + timeseries/review_sample/score.json
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyproj import Transformer

from haiti_labels import load_labeled_images

HERE = Path(__file__).parent
RS = HERE / "timeseries" / "review_sample"
DUP_M = 60.0


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true", help="exclude edited-but-unmarked detections")
    args = ap.parse_args()

    state = json.loads((RS / "review_data" / "review_state.json").read_text())
    adds = json.loads((RS / "review_data" / "manual_additions.geojson").read_text())["features"]
    manifest = {(r["site"], r["item_id"]): r for r in csv.DictReader(open(RS / "manifest.csv"))}
    ext = {}
    for im in load_labeled_images(dedupe=False):
        ext[im["site"]] = im

    passes = {}
    for key, m in manifest.items():
        site, item = key
        det = json.loads((RS / "detections" / site / f"{item}_docked.geojson").read_text())["features"]
        passes[key] = {"m": m, "dets": [], "adds": [], "scene": None}
        for f in det:
            p = f["properties"]
            lon, lat = f["geometry"]["coordinates"]
            rid = f"{site}|optical|{item}|{round(lon, 4)}_{round(lat, 4)}"
            if p.get("kind") == "scene":
                passes[key]["scene"] = state.get(rid + "|scene", {}).get("status")
                continue
            rec = state.get(rid, {})
            status = rec.get("status")
            if status is None and rec.get("corrected_box"):
                status = None if args.strict else "valid_implied"
            passes[key]["dets"].append({"source": p["source"], "lon": lon, "lat": lat, "status": status})

    for f in adds:
        p = f["properties"]
        key = (p["site"], p["item_id"])
        if key not in passes:
            continue
        cs = f["geometry"]["coordinates"][0][:4]
        lon, lat = sum(c[0] for c in cs) / 4, sum(c[1] for c in cs) / 4
        passes[key]["adds"].append((lon, lat))

    n_out = n_dup = 0
    rows = []
    for key, P in passes.items():
        site = key[0]
        im = ext[site]
        to_map = Transformer.from_crs("EPSG:4326", im["crs"], always_xy=True)
        a, _, c, _, e, f0 = im["transform"]
        x0, x1, y0, y1 = c, c + a * im["width"], f0 + e * im["height"], f0
        vessel_xy = [to_map.transform(d["lon"], d["lat"]) for d in P["dets"]
                     if d["status"] in ("valid", "valid_implied")]
        kept = []
        for lon, lat in P["adds"]:
            x, y = to_map.transform(lon, lat)
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                n_out += 1; continue
            if any(np.hypot(x - vx, y - vy) <= DUP_M for vx, vy in vessel_xy):
                n_dup += 1; continue
            kept.append((x, y))
        judged = [d for d in P["dets"] if d["status"] in ("valid", "valid_implied", "invalid")]
        tp = sum(d["status"] in ("valid", "valid_implied") for d in judged)
        rows.append({"site": site, "stratum": P["m"]["stratum"], "date": P["m"]["date"],
                     "scene_ok": P["scene"] == "valid", "scene": P["scene"],
                     "judged": judged, "tp": tp, "fp": len(judged) - tp, "fn": len(kept),
                     "pipeline": int(P["m"]["pipeline_total"]), "truth": tp + len(kept),
                     "undecided": sum(d["status"] is None for d in P["dets"])})

    print(f"{'STRICT' if args.strict else 'MAIN'} scoring: {len(rows)} passes; scene checks complete on "
          f"{sum(r['scene_ok'] for r in rows)} (unreadable {sum(r['scene'] == 'invalid' for r in rows)}, "
          f"not done {sum(r['scene'] is None for r in rows)}); added boxes dropped: {n_out} outside count area, "
          f"{n_dup} duplicates of a detection")
    print(f"undecided detections left out: {sum(r['undecided'] for r in rows)}\n")

    def report(name, rs):
        tp = sum(r["tp"] for r in rs); fp = sum(r["fp"] for r in rs)
        ok = [r for r in rs if r["scene_ok"]]
        tp_ok = sum(r["tp"] for r in ok); fn = sum(r["fn"] for r in ok)
        P = tp / (tp + fp) if tp + fp else float("nan")
        R = tp_ok / (tp_ok + fn) if tp_ok + fn else float("nan")
        pipe = np.array([r["pipeline"] for r in ok]); tru = np.array([r["truth"] for r in ok])
        out = {"n_pass": len(ok), "precision": P, "recall": R, "tp": tp, "fp": fp, "fn": fn,
               "pipeline_sum": int(pipe.sum()), "truth_sum": int(tru.sum()),
               "count_mae": float(np.abs(pipe - tru).mean()) if len(ok) else float("nan"),
               "ratio": float(pipe.sum() / max(tru.sum(), 1)), "r": pearson(pipe, tru)}
        print(f"{name:26s} passes {out['n_pass']:2d} | P {P:4.2f} ({tp}/{tp + fp})  R {R:4.2f} ({tp_ok}/{tp_ok + fn}) | "
              f"vessels: pipeline {out['pipeline_sum']:3d} vs truth {out['truth_sum']:3d} "
              f"(ratio {out['ratio']:4.2f})  MAE {out['count_mae']:4.2f}  r {out['r']:5.2f}")
        return out

    res = {"ALL": report("ALL", rows)}
    print()
    for s in ["port_au_prince_main", "cap_haitien_port", "port_lafito"]:
        res[s] = report(s, [r for r in rows if r["site"] == s])
    print()
    for st in ["high", "random", "low"]:
        res[st] = report(f"stratum {st}", [r for r in rows if r["stratum"] == st])
    print("\nprecision by detector:")
    for src in ["ai2", "water_flip"]:
        j = [d for r in rows for d in r["judged"] if d["source"] == src]
        tp = sum(d["status"] in ("valid", "valid_implied") for d in j)
        print(f"  {src:10s} {tp}/{len(j)} = {tp / max(len(j), 1):.2f}")
        res[f"precision_{src}"] = tp / max(len(j), 1)
    res["per_pass"] = [{k: r[k] for k in ("site", "stratum", "date", "scene", "tp", "fp", "fn", "pipeline", "truth")}
                       for r in rows]
    (RS / ("score_strict.json" if args.strict else "score.json")).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
