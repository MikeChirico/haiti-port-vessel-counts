#!/usr/bin/env python3
"""
Pier-detector filter, stage F1: features + labels for every water-flip (docked) detection.

Pier-detector filter (optical_ml/dock_filter/):
  F1. build_features.py   -- features for every water-flip detection in a run + labels (this script)
  F2. train_eval.py       -- classifier, grouped cross-validation, effect on counts

Why: in the 60-pass review the water-flip detector's precision was 0.42 (AI2 open water: 0.78).
It causes the Cap-Haitien (~1.8x) and Lafito (~2.2x) overcounts. This stage describes each
detection so a classifier can learn which ones are real vessels.

Each detection's flagged blob is re-derived exactly as detect_docked_ships_optical.detect_all
does (dock zone, cloud-free, water frequency >= 0.6 over the OTHER dates, not water now; the
connected component at the detection), then described by:
  geometry    area_px, bbox w/h, elongation, fill
  history     wf_mean / wf_min: how often the blob's pixels are water on other dates;
              persistence: share of other usable dates with a water-flip detection within 30 m
              (fixed structures recur on most dates; berths recur often; transient ships rarely);
              land_dist_px: distance to "usually land" (water frequency < 0.2)
  spectral    blob mean of blue..swir22 and NDWI now; the same for the surrounding water ring;
              blob-minus-ring contrast for red, NIR, SWIR1
  haze/cloud  ring blue / the site's typical sea blue (haze lifts it); cloud-class share of SCL
              within 300 m
  AI2 support highest AI2 score (any, >= 0.05) within 60 m in the same pass

Labels (label = 1 real vessel, 0 false alarm; blank = unlabelled), with label_source:
  review_scene  the pass was fully scene-checked in the 60-pass review: vessel if within 60 m
                of a Valid detection or an added missed vessel, else false alarm (cleanest)
  review_match  matched within 40 m to a Valid/Invalid call in sar_pipeline/review_data or in
                a dock_filter/review_round*/ uncertainty-sampling round
  jiet          JIETStudio-labelled image: vessel if within 60 m of a label box, else false
                alarm (noisier: labellers sometimes skipped berthed ships)

Output: dock_filter/features.csv (one row per detection). Run in the `spatial` env.
"""
import argparse
import csv
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy import ndimage
from skimage.measure import label as sk_label

HERE = Path(__file__).resolve().parent
OML = HERE.parent
HAITI = OML.parent
sys.path.insert(0, str(OML))
sys.path.insert(0, str(HAITI / "sar_pipeline"))
import detect_docked_ships_optical as ddo  # noqa: E402
from haiti_labels import acquisition_key, load_labeled_images  # noqa: E402

BANDS = ["blue", "green", "red", "nir", "swir16", "swir22"]


def dist_m(a, b):
    return math.hypot((a[0] - b[0]) * 105000, (a[1] - b[1]) * 111000)


def load_labels():
    st = json.loads((OML / "timeseries/review_sample/review_data/review_state.json").read_text())
    adds = json.loads((OML / "timeseries/review_sample/review_data/manual_additions.geojson").read_text())["features"]
    checked = {(v["site"], acquisition_key(v["item_id"])) for k, v in st.items()
               if k.endswith("|scene") and v.get("status") == "valid"}
    reviewed_any = {(v["site"], acquisition_key(v["item_id"])) for v in st.values()}
    truth = defaultdict(list)
    for k, v in st.items():
        if not k.endswith("|scene") and v.get("status") == "valid":
            truth[(v["site"], acquisition_key(v["item_id"]))].append((v["lon"], v["lat"]))
    for f in adds:
        p = f["properties"]; cs = f["geometry"]["coordinates"][0][:4]
        truth[(p["site"], acquisition_key(p["item_id"]))].append(
            (sum(c[0] for c in cs) / 4, sum(c[1] for c in cs) / 4))
    prod = defaultdict(list)
    for v in json.loads((HAITI / "sar_pipeline/review_data/review_state.json").read_text()).values():
        if v.get("status") in ("valid", "invalid"):
            prod[(v["site"], acquisition_key(v["item_id"]))].append(((v["lon"], v["lat"]), v["status"] == "valid"))
    # uncertainty-sampling rounds (prepare_uncertain_review.py): direct Valid/Invalid calls
    for rd in sorted(HERE.glob("review_round*/review_data/review_state.json")):
        for v in json.loads(rd.read_text()).values():
            if v.get("status") in ("valid", "invalid"):
                prod[(v["site"], acquisition_key(v["item_id"]))].append(((v["lon"], v["lat"]), v["status"] == "valid"))
    jiet = {}
    for im in load_labeled_images():
        tf = Transformer.from_crs(im["crs"], "EPSG:4326", always_xy=True)
        jiet[(im["site"], acquisition_key(im["item_id"]))] = [tf.transform(b["x"], b["y"]) for b in im["boxes"]]

    def label(key, pt):
        if key in checked:
            return int(any(dist_m(pt, t) <= 60 for t in truth[key])), "review_scene"
        near = [(dist_m(pt, q), y) for q, y in prod.get(key, []) if dist_m(pt, q) <= 40]
        if near:
            return int(min(near)[1]), "review_match"
        if key in jiet and key not in reviewed_any:
            return int(any(dist_m(pt, t) <= 60 for t in jiet[key])), "jiet"
        return "", ""
    return label


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=OML / "daily5y")
    ap.add_argument("--out", type=Path, default=HERE / "features.csv",
                    help="output CSV; use another path for side runs so the filter's own features.csv is untouched")
    args = ap.parse_args()
    run = args.run_dir
    ddo.BANDS_DIR = run / "s2_bands"
    label = load_labels()
    ref_items = {r["item_id"] for r in csv.DictReader(open(HERE / "reference_passes.csv"))}

    dets = defaultdict(list)  # site -> detections
    for f in sorted(glob.glob(str(run / "pass_detections/*/*.geojson"))):
        fc = json.loads(Path(f).read_text())
        for ft in fc["features"]:
            if ft["properties"]["source"] == "water_flip":
                dets[fc["site"]].append({"site": fc["site"], "date": fc["date"], "item_id": fc["item_id"],
                                         "lonlat": tuple(ft["geometry"]["coordinates"]), **ft["properties"]})

    rows = []
    for site, dl in dets.items():
        item_ids, stack, cloud_ok, dock_mask, T, crs = ddo.load_site_stack(site)
        idx = {it: i for i, it in enumerate(item_ids)}
        n = len(item_ids)
        water = np.stack([ddo.ndwi_water_mask(stack[i, 1], stack[i, 3]) for i in range(n)])
        # Site history (water frequency, sea colour, persistence) comes only from the passes the filter was
        # trained on (reference_passes.csv). Over all passes, every new image shifted these features and the
        # trees' hard splits flipped decisions on old dates (found 2026-12-03: 52 past port-days changed).
        # After retraining the filter, replace reference_passes.csv with the run's selected.csv.
        in_ref = np.array([it in ref_items for it in item_ids])
        wsum = (water & cloud_ok)[in_ref].sum(0); vsum = cloud_ok[in_ref].sum(0)
        wf_all = wsum / np.maximum(vsum, 1)
        land = ndimage.distance_transform_edt(~(wf_all < 0.2))
        sea_ref = np.where(wf_all >= 0.9, 1, 0).astype(bool)
        # typical sea blue at this site (median over dates of the median sea-pixel blue)
        site_blue = np.median([np.median(stack[i, 0][sea_ref & cloud_ok[i]]) for i in np.flatnonzero(in_ref)
                               if (sea_ref & cloud_ok[i]).sum() > 50])
        to_px = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        inv = ~T
        # all detections' pixel positions per date, for persistence
        pos_by_item = defaultdict(list)
        for d in dl:
            c, r = inv * to_px.transform(*d["lonlat"])
            d["rc"] = (r, c); pos_by_item[d["item_id"]].append((r, c))

        for d in dl:
            i = idx.get(d["item_id"])
            if i is None:
                raise ValueError(f"{site} {d['item_id']}: detection has no band crop in {ddo.BANDS_DIR}; "
                                 "it would silently get no pier-filter decision")
            # ~T gives pixel-corner coordinates (the detector stores pixel centres as col+0.5), so the
            # pixel is floor(); round() sent exact centres to the neighbouring pixel half the time
            # (fixed 2026-11-06)
            r, c = d["rc"]; ri, ci = int(math.floor(r)), int(math.floor(c))
            ri = min(max(ri, 0), stack.shape[2] - 1); ci = min(max(ci, 0), stack.shape[3] - 1)
            # water frequency over the OTHER dates, as the detector computes it
            own = cloud_ok[i] & in_ref[i]  # a pass outside the reference set isn't in the sums
            ws = wsum - (water[i] & own); vs = vsum - own
            wf = ws / np.maximum(vs, 1)
            cand = dock_mask & cloud_ok[i] & (vs >= 3) & (wf >= 0.6) & (~water[i])
            lab = sk_label(cand, connectivity=2)
            if lab[ri, ci] == 0:  # centroid can fall just outside an irregular blob: nearest component
                ys, xs = np.nonzero(lab)
                k = np.argmin((ys - ri) ** 2 + (xs - ci) ** 2) if len(ys) else None
                comp = lab[ys[k], xs[k]] if k is not None else 0
            else:
                comp = lab[ri, ci]
            blob = lab == comp if comp else np.zeros_like(cand)
            if not blob.any():
                blob[ri, ci] = True
            dil = ndimage.binary_dilation(blob, iterations=8) & ~ndimage.binary_dilation(blob, iterations=3)
            ring = dil & water[i] & cloud_ok[i]
            if ring.sum() < 5:
                ring = dil & cloud_ok[i]
            b = {k: float(stack[i, j][blob].mean()) for j, k in enumerate(BANDS)}
            g = {k: float(np.median(stack[i, j][ring])) if ring.any() else np.nan for j, k in enumerate(BANDS)}
            ndwi = lambda gr, ni: (gr - ni) / (gr + ni) if (gr + ni) else 0.0
            yy, xx = np.ogrid[:cand.shape[0], :cand.shape[1]]
            near = (yy - ri) ** 2 + (xx - ci) ** 2 <= 30 ** 2
            # persistence: other usable dates with a detection within 3 px (30 m)
            others = [it for it in item_ids if it != d["item_id"] and it in ref_items and cloud_ok[idx[it]][ri, ci]]
            pers = sum(any((rr - r) ** 2 + (cc - c) ** 2 <= 9 for rr, cc in pos_by_item.get(it, []))
                       for it in others) / max(len(others), 1)
            # AI2 support in the same pass
            acq = acquisition_key(d["item_id"])
            ai2 = 0.0
            pf = run / "pred_ai2" / site / f"{site}_{d['date']}_{acq}.geojson"
            if pf.exists():
                for ft in json.loads(pf.read_text())["features"]:
                    if dist_m(tuple(ft["geometry"]["coordinates"]), d["lonlat"]) <= 60:
                        ai2 = max(ai2, ft["properties"]["score"])
            w, h = d.get("bbox_w_px") or 1, d.get("bbox_h_px") or 1
            y, src = label((site, acq), d["lonlat"])
            rows.append({
                "site": site, "date": d["date"], "item_id": d["item_id"], "acq": acq,
                "lon": d["lonlat"][0], "lat": d["lonlat"][1], "label": y, "label_source": src,
                "area_px": d.get("area_px"), "bbox_w": w, "bbox_h": h, "elong": max(w, h) / max(min(w, h), 1),
                "fill": (d.get("area_px") or 0) / (w * h),
                "wf_mean": float(wf[blob].mean()), "wf_min": float(wf[blob].min()), "persistence": pers,
                "land_dist_px": float(land[ri, ci]),
                **{f"blob_{k}": v for k, v in b.items()}, **{f"ring_{k}": v for k, v in g.items()},
                "blob_ndwi": ndwi(b["green"], b["nir"]), "ring_ndwi": ndwi(g["green"], g["nir"]),
                "con_red": b["red"] - g["red"], "con_nir": b["nir"] - g["nir"], "con_swir": b["swir16"] - g["swir16"],
                "haze": (g["blue"] / site_blue) if site_blue else np.nan,
                "cloud_near": float((~cloud_ok[i][near]).mean()),  # SCL cloud/shadow/cirrus/nodata within 300 m
                "ai2_support": ai2,
            })
        print(f"{site}: {len([r for r in rows if r['site'] == site])} detections described")

    out = args.out
    with open(out, "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0])); wtr.writeheader(); wtr.writerows(rows)
    from collections import Counter
    print(f"-> {out}  ({len(rows)} rows)  labels:",
          dict(Counter((r["label_source"], r["label"]) for r in rows if r["label"] != "")))


if __name__ == "__main__":
    main()
