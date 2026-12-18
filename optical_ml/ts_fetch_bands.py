#!/usr/bin/env python3
"""
Time-series stage T3: fetch L2A dock-zone band crops for every selected pass, for the
NDWI water-flip docked-ship detector (sar_pipeline/detect_docked_ships_optical.py).

Reuses sar_pipeline/validation/fetch_s2_bands.fetch_scene_bands() unchanged, so the
detector sees exactly the inputs it was calibrated on (blue..swir22 + SCL, dock zone +
200 m, 10 m grid). Output goes to timeseries/s2_bands/<site>/ instead of the validation
cache, so the validated 68-date baseline in sar_pipeline/validation/s2_bands/ is left
untouched. ts_count.py builds the water-flip "usually water" baseline from this
3-year set instead.

Run in the `spatial` env. Idempotent (fetch_scene_bands skips existing files).
"""
import argparse
import csv
import sys
from pathlib import Path

from pystac_client import Client as StacClient

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "sar_pipeline" / "validation"))
import fetch_s2_bands as fsb  # noqa: E402

TS = HERE / "timeseries"
# No DN harmonisation is needed across the 2022 processing-baseline change: Earth Search's
# L2A COGs already have the +1000 BOA offset removed (earthsearch:boa_offset_applied), so
# raw DN from 2021 and 2024 are on the same scale. Checked 2026-10-16 on PAP open water:
# NDWI 0.86 (2021) vs 0.92 (2024) raw; adding 1000 to 2021 would have pushed it to 0.18.


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=Path, default=TS / "selected.csv", help="e.g. a shard of selected.csv")
    ap.add_argument("--ts-dir", type=Path, default=TS, help="run folder; crops go to <ts-dir>/s2_bands")
    args = ap.parse_args()
    fsb.OUT_DIR = args.ts_dir / "s2_bands"
    client = StacClient.open(fsb.S2_STAC_URL)
    rows = list(csv.DictReader(open(args.scenes)))
    print(f"{len(rows)} selected pass(es) -> {fsb.OUT_DIR}")
    failed = []
    for n, r in enumerate(rows, 1):
        try:
            p = fsb.fetch_scene_bands(r["site"], r["item_id"], client)
            if p is None:
                failed.append(r["item_id"])
        except Exception as ex:  # isolate per pass
            print(f"[{n}] FAILED {r['site']} {r['item_id']}: {ex}")
            failed.append(r["item_id"])
        if n % 25 == 0:
            print(f"  {n}/{len(rows)}")
    print(f"done, {len(failed)} failed" + "".join(f"\n  {f}" for f in failed))


if __name__ == "__main__":
    main()
