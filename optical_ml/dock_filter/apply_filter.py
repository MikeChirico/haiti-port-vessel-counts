#!/usr/bin/env python3
"""
Pier-detector filter, stage F3: apply the trained filter to a run's daily table.

Pier-detector filter (optical_ml/dock_filter/):
  F1. build_features.py   -- features + labels for every water-flip detection
  F2. train_eval.py       -- classifier, grouped cross-validation, effect on counts
  F3. apply_filter.py     -- this script

Adds two columns to the daily table and leaves every original column unchanged:
  n_docked_filtered   water-flip detections the filter keeps (p >= threshold)
  n_vessels_filtered  n_open + n_docked_filtered
Both are blank wherever n_docked is blank (unobserved days, dock zone cloudy).

Model: dock_filter/model.joblib (logistic regression on 25 features, trained on 126 labelled
detections). Default threshold: "keep90" (keeps 90% of real vessels in cross-validation).
In date-grouped cross-validation on the 56 reviewed passes, the total count went from 1.19x
to 0.98x of the reviewed truth (count r 0.84 -> 0.96; Cap-Haitien 1.79x -> 1.21x, Lafito
2.17x -> 1.33x). Visual QC: clearly better at Cap-Haitien; at Lafito the kept quay-edge
detections can't be confirmed at 10 m, and some small boats in Cap-Haitien's inner basin
may be removed.

Output: <run>/daily_vessel_counts_filtered.csv, dock_filter/detections_scored.csv
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
OML = HERE.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=OML / "daily5y")
    ap.add_argument("--threshold", default="keep90", help='"keep90", "f1", or a number')
    args = ap.parse_args()
    M = joblib.load(HERE / "model.joblib")
    thr = M["thresholds"][args.threshold] if args.threshold in M["thresholds"] else float(args.threshold)

    df = pd.read_csv(HERE / "features.csv")
    df["p_vessel"] = M["model"].predict_proba(df[M["features"]].fillna(pd.Series(M["fill"])).values)[:, 1]
    df["kept"] = df["p_vessel"] >= thr
    df[["site", "date", "item_id", "lon", "lat", "p_vessel", "kept", "label", "label_source"]].to_csv(
        HERE / "detections_scored.csv", index=False)

    kept_total = defaultdict(int)  # (site, date) -> kept detections summed over that day's passes
    for r in df.itertuples():
        kept_total[(r.site, r.date)] += int(r.kept)

    src = args.run_dir / "daily_vessel_counts.csv"
    rows = list(csv.DictReader(open(src)))
    for r in rows:
        if r["n_docked"] == "":
            r["n_docked_filtered"] = r["n_vessels_filtered"] = ""
        else:
            # average over ALL the day's passes, as ts_daily/export_counts do (fixed 2026-11-06: it divided
            # by the passes that happened to have a detection, doubling counts on two-pass days)
            k = kept_total.get((r["site"], r["date"]), 0) / max(int(r["n_passes"] or 0), 1)
            r["n_docked_filtered"] = round(k, 2)
            r["n_vessels_filtered"] = round(float(r["n_open"]) + k, 2)
    out = args.run_dir / "daily_vessel_counts_filtered.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"threshold {thr:.3f} ({args.threshold}); kept {int(df.kept.sum())}/{len(df)} water-flip detections -> {out}")
    for site in ["port_au_prince_main", "cap_haitien_port", "port_lafito"]:
        obs = [r for r in rows if r["site"] == site and r["status"] == "observed"]
        raw = sum(float(r["n_vessels"]) for r in obs) / len(obs)
        filt = sum(float(r["n_vessels_filtered"]) for r in obs) / len(obs)
        dr = sum(float(r["n_docked"]) for r in obs) / len(obs)
        df_ = sum(float(r["n_docked_filtered"]) for r in obs) / len(obs)
        print(f"  {site:20s} mean vessels per observed day: {raw:.2f} -> {filt:.2f}  (docked {dr:.2f} -> {df_:.2f})")


if __name__ == "__main__":
    main()
