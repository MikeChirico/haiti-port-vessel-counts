#!/usr/bin/env python3
"""
Pier-detector filter, stage F2: train a classifier on labelled water-flip detections and
measure honestly whether it improves the counts.

Pier-detector filter (optical_ml/dock_filter/):
  F1. build_features.py   -- features + labels for every water-flip detection
  F2. train_eval.py       -- this script

Evaluation is out-of-fold only:
  - Grouped cross-validation by ACQUISITION DATE (all detections from one date are in the same
    fold, so the model never sees the date it's scored on), 5 folds x 20 reshuffled repeats;
    each labelled detection gets its average out-of-fold probability.
  - Scored ONLY on the clean labels (review_scene + review_match). JIETStudio labels
    (`jiet`, noisier at the docks) are an optional extra training source (--with-jiet).
  - The yardstick is the count, not just AUC: on the 56 fully reviewed passes, the docked part
    of each pass total is recomputed keeping only detections with out-of-fold p >= threshold,
    and compared to the reviewed truth (same scoring as score_timeseries_review.py: ratio,
    count error, Pearson r per port), against the unfiltered detector.

Thresholds: "keep90" keeps 90% of real vessels in cross-validation; "f1" maximises F1.
Both are chosen on out-of-fold probabilities, so the reported precision at them is slightly
optimistic. That's noted in the output.

Output: printed tables; dock_filter/oof.csv; dock_filter/model.joblib (final model fit on all
training labels, with the chosen threshold).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
OML = HERE.parent
FEATS = ["area_px", "bbox_w", "bbox_h", "elong", "fill", "wf_mean", "wf_min", "persistence", "land_dist_px",
         "blob_blue", "blob_green", "blob_red", "blob_nir", "blob_swir16", "blob_swir22",
         "ring_blue", "ring_nir", "blob_ndwi", "ring_ndwi", "con_red", "con_nir", "con_swir",
         "haze", "cloud_near", "ai2_support"]
SITES = ["port_au_prince_main", "cap_haitien_port", "port_lafito"]


def models():
    return {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000,
                                                                               class_weight="balanced")),
        "boosted_trees": lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                                                min_samples_leaf=8, l2_regularization=1.0,
                                                                class_weight="balanced", random_state=0),
    }


def oof_probs(df, train_mask, make, repeats=20):
    """Average out-of-fold probability for every row in df (labelled rows only are trained on)."""
    X = df[FEATS].fillna(df[FEATS].median()).values
    y = df["label"].values
    groups = df["acq"].str.split("_").str[2].values  # acquisition date (YYYYMMDD)
    lab = df["label"].notna().values
    acc = np.zeros(len(df)); cnt = np.zeros(len(df))
    idx = np.flatnonzero(lab)
    for rep in range(repeats):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep)
        for tr, te in cv.split(idx, y[idx].astype(int), groups[idx]):
            tr_i, te_i = idx[tr], idx[te]
            tr_i = tr_i[train_mask[tr_i]]
            m = make().fit(X[tr_i], y[tr_i].astype(int))
            acc[te_i] += m.predict_proba(X[te_i])[:, 1]; cnt[te_i] += 1
    out = np.full(len(df), np.nan)
    out[cnt > 0] = acc[cnt > 0] / cnt[cnt > 0]
    return out


def pick_thresholds(p, y):
    order = np.argsort(-p); ps, ys = p[order], y[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys); rec = tp / ys.sum(); prec = tp / (tp + fp)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    keep90 = ps[np.argmax(rec >= 0.9)]
    return {"keep90": float(keep90), "f1": float(ps[np.argmax(f1)])}


def pr_at(p, y, t):
    keep = p >= t
    tp = int((keep & (y == 1)).sum()); fp = int((keep & (y == 0)).sum()); fn = int((~keep & (y == 1)).sum())
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1), int(keep.sum())


def count_effect(df, p_col, thr):
    """Recompute the 56 reviewed passes' totals with water-flip detections filtered."""
    sc = json.loads((OML / "timeseries/review_sample/score.json").read_text())["per_pass"]
    pc = {(r["site"], r["date"]): r for r in csv.DictReader(open(OML / "daily5y/pass_counts.csv"))}
    out = defaultdict(lambda: {"truth": [], "raw": [], "filt": []})
    for p in sc:
        if p["scene"] != "valid":
            continue
        r = pc.get((p["site"], p["date"]))
        if not r:
            continue
        dets = df[(df.site == p["site"]) & (df.date == p["date"])]
        kept = int((dets[p_col] >= thr).sum()) if len(dets) else 0
        raw = int(r["n_open"]) + int(r["n_docked"] or 0)
        filt = int(r["n_open"]) + kept
        for k in ("ALL", p["site"]):
            out[k]["truth"].append(p["truth"]); out[k]["raw"].append(raw); out[k]["filt"].append(filt)
    return out


def describe(v):
    t, a = np.array(v["truth"]), np.array(v["raw"])
    f = np.array(v["filt"])
    r = lambda x: np.corrcoef(t, x)[0, 1] if t.std() and x.std() else float("nan")
    return (f"truth {t.sum():3d} | unfiltered {a.sum():3d} ({a.sum() / t.sum():.2f}x, MAE {np.abs(a - t).mean():.2f}, "
            f"r {r(a):.2f}) | filtered {f.sum():3d} ({f.sum() / t.sum():.2f}x, MAE {np.abs(f - t).mean():.2f}, r {r(f):.2f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args()
    df = pd.read_csv(HERE / "features.csv")
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    clean = df["label_source"].isin(["review_scene", "review_match"]).values
    labelled = df["label"].notna().values
    print(f"{labelled.sum()} labelled detections ({int(df.label.sum())} real vessels); clean labels "
          f"{clean.sum()} ({int(df.label[clean].sum())} real); {len(df)} detections in total\n")

    yc = df["label"].values[clean].astype(int)
    print(f"{'model':16s} {'training labels':18s} {'AUC':>5s} {'AP':>5s} | keep 90% of vessels: precision, kept "
          f"| best F1: precision, recall")
    print(f"{'(no filter)':16s} {'':18s} {'':>5s} {'':>5s} | precision {yc.mean():.2f} (base rate)")
    results = {}
    for mname, make in models().items():
        for tname, tmask in (("clean only", clean), ("clean + jiet", labelled)):
            p = oof_probs(df, tmask, make, args.repeats)
            pc_ = p[clean]
            th = pick_thresholds(pc_, yc)
            P9, R9, k9 = pr_at(pc_, yc, th["keep90"]); Pf, Rf, _ = pr_at(pc_, yc, th["f1"])
            print(f"{mname:16s} {tname:18s} {roc_auc_score(yc, pc_):5.2f} {average_precision_score(yc, pc_):5.2f} | "
                  f"P {P9:.2f} (R {R9:.2f}, keeps {k9}/{len(yc)}) | P {Pf:.2f}, R {Rf:.2f}")
            results[(mname, tname)] = (p, th, roc_auc_score(yc, pc_))
    best = max(results, key=lambda k: results[k][2])
    p, th, _ = results[best]
    df["p_oof"] = p
    print(f"\nbest by AUC: {best[0]} trained on {best[1]}; thresholds {th}")
    print("(thresholds chosen on out-of-fold probabilities, so precision at them is slightly optimistic)\n")

    for tn in ("keep90", "f1"):
        eff = count_effect(df, "p_oof", th[tn])
        print(f"Effect on the 56 reviewed passes, threshold {tn} = {th[tn]:.2f}:")
        for k in ["ALL"] + SITES:
            print(f"  {k:20s} {describe(eff[k])}")
        print()

    # interpretability: logistic coefficients on standardised features (fit on clean labels)
    lr = models()["logistic"]().fit(df.loc[clean, FEATS].fillna(df[FEATS].median()).values, yc)
    coef = sorted(zip(FEATS, lr[-1].coef_[0]), key=lambda t: -abs(t[1]))[:8]
    print("strongest logistic features (standardised; + = more likely a real vessel):")
    for f, c in coef:
        print(f"  {f:14s} {c:+.2f}")

    df[["site", "date", "acq", "lon", "lat", "label", "label_source", "p_oof"]].to_csv(HERE / "oof.csv", index=False)
    import joblib
    mname, tname = best
    tmask = clean if tname == "clean only" else labelled
    final = models()[mname]().fit(df.loc[tmask, FEATS].fillna(df[FEATS].median()).values,
                                  df["label"].values[tmask].astype(int))
    joblib.dump({"model": final, "features": FEATS, "fill": df[FEATS].median().to_dict(),
                 "thresholds": th, "trained_on": tname, "model_name": mname}, HERE / "model.joblib")
    print(f"\n-> dock_filter/oof.csv, dock_filter/model.joblib ({mname}, {tname})")


if __name__ == "__main__":
    main()
