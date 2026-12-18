#!/usr/bin/env python3
"""
Final export: two CSVs of vessel counts for the three ports, from the 5-year daily run.

Inputs (regenerate them first after any retrain: dock_filter/apply_filter.py, then
vessel_size/predict_size.py):
  daily5y/daily_vessel_counts_sized.csv   daily table with raw, pier-filtered and size columns
  vessel_size/detections_size.csv         per-detection length / type, for length statistics

Outputs (exports/):
  haiti_ports_vessel_counts_daily.csv     one row per port per calendar day
  haiti_ports_vessel_counts_monthly.csv   one row per port per month

"vessels" is the best estimate: AI2 open-water detections (score >= 0.8) plus the pier
detections the trained filter keeps. Checked against the 56-pass human review: 1.00x of the
reviewed total, r 0.96 (Port-au-Prince 0.87x, Cap-Haitien 1.26x, Lafito 1.50x). The unfiltered
counts are kept as *_raw for reference. Counts are vessels present at ~10:30 local time
(Sentinel-2 overpass) on clear days, not port calls. Days without a clear image are listed with
their status and blank counts, never 0.

Daily columns:
  port, site_id, date, status            observed | observed_dock_cloudy | cloudy | no_imagery | no_pass
  satellite                              S2A / S2B / S2C (blank if no pass)
  clear_fraction                         share of the port's count area free of cloud (Sentinel-2 SCL)
  vessels                                best estimate (open water + filtered docked)
  vessels_open_water, vessels_docked     the two parts of `vessels`
  vessels_ge60m, vessels_lt60m           split at an estimated length of 60 m
  vessels_cargo_tanker                   most likely type cargo or tanker (AI2 attribute model)
  median_length_m, max_length_m          over the counted vessels
  vessels_raw, vessels_docked_raw        before the pier filter
  n_passes, item_ids                     Sentinel-2 acquisitions used (two on a day are averaged)
  pair_status                            paired (usable radar pass and optical count that day) | radar_only | visual_only | blank
  radar_only_piers                       full-detail radar pier count (s1/slc/count_slc.py), radar_only days only, Cap-Haitien
                                         and Lafito only. Approximate (exports/README.md section 8). NOT part of `vessels`.
  visual_only_open_water                 vessels_open_water, repeated on visual_only days only
On `observed_dock_cloudy` days only vessels_open_water is filled (a total would undercount).

Monthly columns (means are over `observed` days, i.e. vessels present on a typical clear day):
  port, site_id, month, days_observed, days_dock_cloudy, days_cloudy, days_no_imagery, days_no_pass,
  vessels_mean, vessels_se (standard error of the mean), vessels_min, vessels_max,
  open_water_mean, docked_mean, ge60m_mean, lt60m_mean, cargo_tanker_mean, vessels_raw_mean,
  low_confidence (TRUE when fewer than 2 observed days)
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
RUN = HERE / "daily5y"
OUT = HERE / "exports"
CUTOFF_M = 60.0
PORTS = {"port_au_prince_main": "Port-au-Prince", "cap_haitien_port": "Cap-Haitien", "port_lafito": "Port Lafito"}


def num(x):
    return float(x) if x not in ("", None) else None


def r2(x):
    return "" if x is None else round(x, 2)


def load_mask():
    """Static-location mask (static_mask/build_static_mask.py): list of (site, x, y, radius_m) in UTM 18N."""
    path = HERE / "static_mask" / "static_mask.geojson"
    if not path.exists():
        return []
    tf = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)
    out = []
    for f in json.loads(path.read_text())["features"]:
        x, y = tf.transform(*f["geometry"]["coordinates"])
        out.append((f["properties"]["site"], x, y, f["properties"]["radius_m"]))
    return out


S1_COUNT_START = "2021-10-01"


def load_s1_dock(path):
    """(site, date) -> mean radar pier count over the day's passes; {} if the file doesn't exist."""
    f = HERE / "s1" / path
    if not f.exists():
        return {}
    by = defaultdict(list)
    for r in csv.DictReader(open(f)):
        by[(r["site"], r["date"])].append(float(r["n_dock_s1"]))
    return {k: sum(v) / len(v) for k, v in by.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-static-mask", action="store_true", help="ignore static_mask/static_mask.geojson")
    ap.add_argument("--cutoff-m", type=float, default=CUTOFF_M)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    mask = [] if args.no_static_mask else load_mask()
    tf = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)

    # Per-day counts straight from the counted detections (one source of truth), excluding any
    # detection inside a static-mask circle. Same-day passes are averaged, as in ts_daily.py.
    agg = defaultdict(lambda: defaultdict(float))   # (site, date) -> totals over that day's passes
    lengths = defaultdict(list)                       # (site, date) -> lengths of counted vessels
    for d in csv.DictReader(open(HERE / "vessel_size" / "detections_size.csv")):
        if d["counted_filtered"] != "True":
            continue
        k = (d["site"], d["date"])
        x, y = tf.transform(float(d["lon"]), float(d["lat"]))
        if any(s == d["site"] and math.hypot(x - mx, y - my) <= rad for s, mx, my, rad in mask):
            agg[k]["masked"] += 1
            continue
        L = float(d["length_m"])
        agg[k]["open" if d["source"] == "ai2" else "docked"] += 1
        agg[k]["large"] += L >= args.cutoff_m
        agg[k]["cargo"] += d["type"] in ("cargo", "tanker")
        lengths[k].append(L)

    s1_pass, s1_dock = load_s1_dock("dock_counts.csv"), load_s1_dock("slc/dock_counts_slc.csv")  # the first only says a pass exists
    daily = []
    for r in csv.DictReader(open(RUN / "daily_vessel_counts_sized.csv")):
        obs = r["status"] == "observed"
        k = (r["site"], r["date"])
        n = max(int(r["n_passes"] or 0), 1)
        a = {key: v / n for key, v in agg.get(k, {}).items()}
        op, dk, lg, cg, ms = (a.get(x, 0.0) for x in ("open", "docked", "large", "cargo", "masked"))
        has_open = r["n_open"] != ""
        L = lengths.get(k, [])
        # Jul-Sep 2021 radar passes were fetched only as comparison images (all_passes_sentinel1.csv
        # "before the counted period"), so radar pairing starts with the radar counts, 1 Oct 2021
        radar = k in s1_pass and r["date"] >= S1_COUNT_START
        pair = {(True, True): "paired", (True, False): "radar_only", (False, True): "visual_only"}.get((radar, has_open), "")
        daily.append({
            "port": PORTS[r["site"]], "site_id": r["site"], "date": r["date"], "status": r["status"],
            "satellite": " ".join(sorted({i.split("_")[0] for i in r["item_ids"].split()})) if r["item_ids"] else "",
            "clear_fraction": r["aoi_clear"],
            "vessels": r2(op + dk) if obs else "",
            "vessels_open_water": r2(op) if has_open else "",
            "vessels_docked": r2(dk) if obs else "",
            f"vessels_ge{int(args.cutoff_m)}m": r2(lg) if obs else "",
            f"vessels_lt{int(args.cutoff_m)}m": r2(op + dk - lg) if obs else "",
            "vessels_cargo_tanker": r2(cg) if obs else "",
            "median_length_m": round(float(np.median(L)), 1) if obs and L else "",
            "max_length_m": round(max(L), 1) if obs and L else "",
            "vessels_masked_static": r2(ms) if has_open else "",
            "vessels_raw": r["n_vessels"], "vessels_docked_raw": r["n_docked"],
            "n_passes": r["n_passes"], "item_ids": r["item_ids"],
            "pair_status": pair,
            "radar_only_piers": r2(s1_dock[k]) if pair == "radar_only" and k in s1_dock else "",
            "visual_only_open_water": r2(op) if pair == "visual_only" else "",
        })
    f_daily = OUT / "haiti_ports_vessel_counts_daily.csv"
    with open(f_daily, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(daily[0])); w.writeheader(); w.writerows(daily)

    by = defaultdict(list)
    for r in daily:
        by[(r["site_id"], r["date"][:7])].append(r)
    monthly = []
    for (site, month), rs in sorted(by.items(), key=lambda kv: (list(PORTS).index(kv[0][0]), kv[0][1])):
        o = [r for r in rs if r["status"] == "observed"]
        cnt = lambda s: sum(r["status"] == s for r in rs)
        col = lambda k: np.array([float(r[k]) for r in o if r[k] != ""])
        v = col("vessels")
        mean = lambda a: r2(float(a.mean())) if len(a) else ""
        monthly.append({
            "port": PORTS[site], "site_id": site, "month": month,
            "days_observed": len(o), "days_dock_cloudy": cnt("observed_dock_cloudy"), "days_cloudy": cnt("cloudy"),
            "days_no_imagery": cnt("no_imagery"), "days_no_pass": cnt("no_pass"),
            "vessels_mean": mean(v),
            "vessels_se": r2(float(v.std(ddof=1) / np.sqrt(len(v)))) if len(v) >= 2 else "",
            "vessels_min": r2(float(v.min())) if len(v) else "", "vessels_max": r2(float(v.max())) if len(v) else "",
            "open_water_mean": mean(col("vessels_open_water")), "docked_mean": mean(col("vessels_docked")),
            "ge60m_mean": mean(col(f"vessels_ge{int(args.cutoff_m)}m")), "lt60m_mean": mean(col(f"vessels_lt{int(args.cutoff_m)}m")),
            "masked_static_mean": mean(col("vessels_masked_static")),
            "cargo_tanker_mean": mean(col("vessels_cargo_tanker")), "vessels_raw_mean": mean(col("vessels_raw")),
            "low_confidence": "TRUE" if len(o) < 2 else "FALSE",
        })
    f_month = OUT / "haiti_ports_vessel_counts_monthly.csv"
    with open(f_month, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(monthly[0])); w.writeheader(); w.writerows(monthly)

    print(f"{f_daily}  ({len(daily)} rows, {sum(r['status'] == 'observed' for r in daily)} observed)")
    print(f"{f_month}  ({len(monthly)} rows, {sum(m['low_confidence'] == 'TRUE' for m in monthly)} low-confidence months)")
    return daily, monthly


if __name__ == "__main__":
    main()
