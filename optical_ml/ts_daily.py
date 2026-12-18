#!/usr/bin/env python3
"""
Daily vessel-count table: one row per port per calendar day.

Daily pipeline (optical_ml/, run folder daily/):
  1. ts_catalog.py --out-dir daily --per-month 0 --max-tile-cloud 101   every pass, AOI cloud screen
  2. fetch_l1c.py --scenes daily/selected.csv --out-dir daily/chips      (L1C for the AI2 detector)
  3. ts_fetch_bands.py (TS=daily)                                       (L2A dock-zone bands, water-flip)
  4. predict_ai2_s2.py --chips-dir daily/chips --out-dir daily/pred_ai2
  5. ts_count.py --ts-dir daily                                          counts per pass
  6. ts_daily.py --ts-dir daily                                          this script

Sentinel-2 passes over each port every 2-5 days, so most calendar days have no image.
Those days are listed with a status, never as 0 vessels:
  observed               clear pass (>= 85% of the count area), all columns filled
  observed_dock_cloudy   clear count area but the dock zone was > 50% cloud: open-water count
                         only; n_docked and n_vessels are blank (a total would undercount)
  no_imagery             a clear pass exists but its L1C image is missing from the archive
  observed_dock_missing  as observed_dock_cloudy, but the dock-zone band crop is missing (fetch failed)
  cloudy                 a pass exists but < 85% of the count area is clear
  partial_coverage       clear, but the image covers < 99% of the count area (edge of the satellite swath)
  unscreened             a pass exists but its cloud check failed (re-run ts_catalog.py to retry)
  not_catalogued         outside the catalogue's date range
  no_pass                no Sentinel-2 acquisition over the port that day
If two passes fall on the same day (rare), counts are averaged and n_passes = 2.

Counts are raw detector output. Review of a 60-pass sample (score_timeseries_review.py)
found Port-au-Prince counts close to true (0.90x, r 0.95) but Cap-Haitien and Lafito
inflated (~1.8x, ~2.8x) by the docked (water-flip) detector, so treat their n_docked as
upper-biased. Counts are vessels present at ~10:30 local time, not port calls.

Output: <ts-dir>/daily_vessel_counts.csv
"""
import argparse
import csv
import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SITES = ["port_au_prince_main", "cap_haitien_port", "port_lafito"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ts-dir", type=Path, default=HERE / "daily")
    ap.add_argument("--start", help="default: the catalogue's start (catalog_meta.json)")
    ap.add_argument("--end", help="default: the catalogue's end (catalog_meta.json)")
    args = ap.parse_args()
    T = args.ts_dir
    # The clear threshold and date range come from the catalogue run, so statuses always agree with
    # how passes were actually selected (fixed 2026-11-06: --min-clear was parsed but never used, and
    # the default --end ran past the catalogue, labelling uncatalogued days "no_pass").
    meta_path = T / "catalog_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    min_clear, max_nodata = meta.get("min_clear", 0.85), meta.get("max_nodata", 0.01)
    start, end = args.start or meta.get("start"), args.end or meta.get("end")
    if not (start and end):
        raise SystemExit("no catalog_meta.json in the run folder: pass --start and --end")
    cat0, cat1 = meta.get("start", start), meta.get("end", end)

    catalog = defaultdict(list)   # (site, date) -> screened acquisitions
    for r in csv.DictReader(open(T / "catalog.csv")):
        catalog[(r["site"], r["date"])].append(r)
    selected = defaultdict(list)
    for r in csv.DictReader(open(T / "selected.csv")):
        selected[(r["site"], r["date"])].append(r)
    counted = defaultdict(list)
    for r in csv.DictReader(open(T / "pass_counts.csv")):
        counted[(r["site"], r["date"])].append(r)

    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    rows, tally = [], defaultdict(lambda: defaultdict(int))
    for site in SITES:
        d = d0
        while d <= d1:
            key, ds = (site, d.isoformat()), d.isoformat()
            row = {"site": site, "date": ds, "status": "no_pass", "n_vessels": "", "n_open": "", "n_docked": "",
                   "n_passes": 0, "aoi_clear": "", "item_ids": ""}
            if not (cat0 <= ds <= cat1):
                row.update(status="not_catalogued")
            elif counted[key]:
                ps = counted[key]
                dock_ok = all(p["dock_usable"] == "True" for p in ps)
                op = float(np.mean([int(p["n_open"]) for p in ps]))
                row.update(n_passes=len(ps), n_open=round(op, 2),
                           aoi_clear=round(max(float(p["aoi_clear"]) for p in ps), 3),
                           item_ids=" ".join(p["item_id"] for p in ps))
                if dock_ok:
                    dk = float(np.mean([int(p["n_docked"]) for p in ps]))
                    row.update(status="observed", n_docked=round(dk, 2), n_vessels=round(op + dk, 2))
                elif any(p.get("dock_status") == "missing" for p in ps):
                    row.update(status="observed_dock_missing")  # band crop failed, not cloud
                else:
                    row.update(status="observed_dock_cloudy")
            elif selected[key]:
                row.update(status="no_imagery", aoi_clear=max(float(p["aoi_clear"]) for p in selected[key]),
                           item_ids=" ".join(p["item_id"] for p in selected[key]))
            elif catalog[key]:
                cs = catalog[key]
                screened = [p for p in cs if p["aoi_clear"] != ""]
                if not screened:
                    status = "unscreened"  # cloud check failed: unknown, not cloudy
                elif any(float(p["aoi_clear"]) >= min_clear for p in screened):
                    status = "partial_coverage"  # clear, but the image doesn't cover the whole count area
                else:
                    status = "cloudy"
                row.update(status=status, item_ids=" ".join(p["item_id"] for p in cs),
                           aoi_clear=max(float(p["aoi_clear"]) for p in screened) if screened else "")
            tally[site][row["status"]] += 1
            rows.append(row)
            d += timedelta(days=1)

    out = T / "daily_vessel_counts.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows ({(d1 - d0).days + 1} days x {len(SITES)} ports) -> {out}")
    for site in SITES:
        t = tally[site]
        obs = [float(r["n_vessels"]) for r in rows if r["site"] == site and r["status"] == "observed"]
        print(f"  {site:20s} observed {t['observed']:3d}  dock-cloudy {t['observed_dock_cloudy']:2d}  "
              f"no-imagery {t['no_imagery']:2d}  cloudy {t['cloudy']:3d}  no-pass {t['no_pass']:4d}  "
              f"| mean vessels on observed days {np.mean(obs):.2f}")


if __name__ == "__main__":
    main()
