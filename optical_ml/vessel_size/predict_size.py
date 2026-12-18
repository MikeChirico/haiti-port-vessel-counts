#!/usr/bin/env python3
"""
Vessel size / type estimate for every counted detection, and a length cutoff for cargo ships.

Model: allenai/rslearn_projects sentinel2_vessel_attribute, run data_20250205_regress_00
(SatlasPretrain Swin-B + FPN, 9 L1C bands; heads for length, width, speed, heading and ship
type). It was trained on Sentinel-2 vessels matched to AIS; AI2's own pipeline applies it to
every detection from the vessel detector used here. Architecture and preprocessing are copied
from third_party/rslearn_projects/data/sentinel2_vessel_attribute/config.yaml and
rslp/sentinel2_vessels/predict_pipeline.py:
  - a 128 x 128 px (1.28 km) crop centred on the detection, 10 m grid
  - DN -> clip(DN - offset, 0, 10000) / 10000, offset 1000 for processing baseline >= 04.00,
    else 0 (same baseline handling as predict_ai2_s2.py)
  - length/width outputs are metres (raw / scale_factor 0.01); ship type is a softmax over
    cargo, tanker, passenger, service, tug, pleasure, fishing, enforcement, sar

Cargo cutoff: a detection counts as "large" if its estimated length >= --cutoff-m (default 60 m,
a rough line between small craft and coastal freighters, feeders and tankers; set your own).
Separately, `p_cargo_tanker` is the model's probability of cargo + tanker.

Inputs (run folder, default daily5y/): chips/, pass_detections/ (every detection the daily
counts used), and dock_filter/detections_scored.csv (which water-flip detections the pier
filter keeps).

Outputs:
  vessel_size/detections_size.csv                 one row per detection
  <run>/daily_vessel_counts_sized.csv             the filtered daily table plus:
      n_large_filtered   vessels >= cutoff (AI2 open water + filter-kept docked)
      n_cargo_tanker     vessels whose most likely type is cargo or tanker (same set)

Caveats:
  - No local ground truth for length yet: AIS or known ship lists would be needed to check it.
    Sentinel-2's 10 m pixels make lengths under ~30 m coarse.
  - The model saw mostly vessels at sea in training; lengths of ships tight against a quay are
    less certain (the hull can merge with the quay).
  - Crops near the edge of a chip are zero-filled beyond it (the chip covers the count area
    plus 320 m); `edge_fill` records the empty share.
Run in the `rslearn` env.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
import torch
from pyproj import Transformer
from rslearn.models.multitask import MultiTaskModel
from rslearn.models.pooling_decoder import PoolingDecoder
from rslearn.models.satlaspretrain import SatlasPretrain
from rslearn.train.model_context import ModelContext, RasterImage
from rslearn.train.tasks.classification import ClassificationHead
from rslearn.train.tasks.regression import RegressionHead

HERE = Path(__file__).resolve().parent
OML = HERE.parent
CKPT = OML / "checkpoints" / "sentinel2_vessel_attribute.ckpt"
CROP = 128
TYPES = ["cargo", "tanker", "passenger", "service", "tug", "pleasure", "fishing", "enforcement", "sar"]
REG = ["length", "width", "speed", "heading_x", "heading_y"]


def acq(item_id):
    return "_".join(item_id.split("_")[:3])


def build_model(device):
    dec = lambda out, head: [PoolingDecoder(in_channels=128, out_channels=out, num_conv_layers=1, num_fc_layers=2), head]
    decoders = {k: dec(1, RegressionHead()) for k in REG}
    decoders["ship_type"] = dec(len(TYPES), ClassificationHead())
    model = MultiTaskModel(encoder=[SatlasPretrain(model_identifier="Sentinel2_SwinB_SI_MS", fpn=True)],
                           decoders=decoders)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k.removeprefix("model."): v for k, v in sd.items() if k.startswith("model.")}, strict=True)
    return model.to(device).eval()


def crop(chip_path, lon, lat):
    with rasterio.open(chip_path) as src:
        dn = src.read().astype(np.float32); T = src.transform; crs = src.crs
        baseline = int(src.tags().get("processing_baseline", 400))
    c, r = ~T * Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    # ~T gives pixel-corner coordinates: the pixel containing the point is floor(), not round()
    r0, c0 = int(math.floor(r)) - CROP // 2, int(math.floor(c)) - CROP // 2
    out = np.zeros((dn.shape[0], CROP, CROP), np.float32)
    rs, cs = max(r0, 0), max(c0, 0)
    re, ce = min(r0 + CROP, dn.shape[1]), min(c0 + CROP, dn.shape[2])
    if re > rs and ce > cs:
        out[:, rs - r0:re - r0, cs - c0:ce - c0] = dn[:, rs:re, cs:ce]
    edge_fill = float((out[0] == 0).mean())
    offset = 1000.0 if baseline >= 400 else 0.0
    x = np.clip(np.clip(out - offset, 0, 10000) / 10000.0, 0, 1)
    x[:, out[0] == 0] = 0  # keep zero-filled area at 0
    return x, edge_fill


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=OML / "daily5y")
    ap.add_argument("--cutoff-m", type=float, default=60.0, help="length at/above which a vessel counts as large")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    run = args.run_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # pier-filter decision per water-flip detection, keyed by the exact pass (item_id) + position
    decisions = defaultdict(list)  # (site, item_id) -> [(lon, lat, kept)]
    for r in csv.DictReader(open(OML / "dock_filter" / "detections_scored.csv")):
        decisions[(r["site"], r["item_id"])].append((float(r["lon"]), float(r["lat"]), r["kept"] == "True"))

    def filter_kept(site, item_id, lon, lat):
        """Nearest decision within 1 m on the same pass. Raises if there is none: a silent default
        would drop a vessel from the counts (fixed 2026-11-06: a float-key miss defaulted to False)."""
        best = min(decisions.get((site, item_id), []), default=None,
                   key=lambda t: math.hypot((t[0] - lon) * 105000, (t[1] - lat) * 111000))
        if best is None or math.hypot((best[0] - lon) * 105000, (best[1] - lat) * 111000) > 1.0:
            raise ValueError(f"no pier-filter decision for water-flip detection {site} {item_id} {lon:.6f},{lat:.6f}; "
                             "re-run dock_filter/build_features.py and apply_filter.py")
        return best[2]

    dets = []
    for f in sorted((run / "pass_detections").glob("*/*.geojson")):
        fc = json.loads(f.read_text())
        chip = run / "chips" / fc["site"] / f"{fc['site']}_{fc['date']}_{acq(fc['item_id'])}.tif"
        for ft in fc["features"]:
            lon, lat = ft["geometry"]["coordinates"]; q = ft["properties"]
            dets.append({"site": fc["site"], "date": fc["date"], "item_id": fc["item_id"], "source": q["source"],
                         "lon": lon, "lat": lat, "ai2_score": q.get("score"), "chip": chip,
                         "counted_filtered": True if q["source"] == "ai2" else filter_kept(fc["site"], fc["item_id"], lon, lat)})
    print(f"{len(dets)} detections ({sum(d['source'] == 'ai2' for d in dets)} AI2, "
          f"{sum(d['source'] == 'water_flip' for d in dets)} water-flip), device {device}")

    model = build_model(device)
    with torch.no_grad():
        for i in range(0, len(dets), args.batch):
            batch = dets[i:i + args.batch]
            xs = []
            for d in batch:
                x, d["edge_fill"] = crop(d["chip"], d["lon"], d["lat"])
                xs.append(torch.from_numpy(x)[:, None])
            ctx = ModelContext(inputs=[{"image": RasterImage(x.to(device))} for x in xs], metadatas=[None] * len(xs))
            outs = model(ctx).outputs
            for d, o in zip(batch, outs):
                d["length_m"] = float(o["length"]) / 0.01
                d["width_m"] = float(o["width"]) / 0.01
                pr = o["ship_type"].float().cpu().numpy()
                d["type"] = TYPES[int(pr.argmax())]; d["type_prob"] = float(pr.max())
                d["p_cargo_tanker"] = float(pr[0] + pr[1])
            if (i // args.batch) % 20 == 0:
                print(f"  {min(i + args.batch, len(dets))}/{len(dets)}")

    cols = ["site", "date", "item_id", "source", "lon", "lat", "ai2_score", "counted_filtered", "length_m", "width_m",
            "type", "type_prob", "p_cargo_tanker", "edge_fill"]
    with open(HERE / "detections_size.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for d in dets:
            w.writerow({**d, **{k: round(d[k], 3) for k in ("length_m", "width_m", "type_prob", "p_cargo_tanker", "edge_fill")}})

    per = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # (site,date) -> item -> [large, cargo/tanker]
    for d in dets:
        if d["counted_filtered"]:
            v = per[(d["site"], d["date"])][d["item_id"]]
            v[0] += d["length_m"] >= args.cutoff_m
            v[1] += d["type"] in ("cargo", "tanker")
    src = run / "daily_vessel_counts_filtered.csv"
    rows = list(csv.DictReader(open(src)))
    tag = f"n_large_ge{int(args.cutoff_m)}m"
    for r in rows:
        if r["n_vessels_filtered"] == "":
            r[tag] = r["n_cargo_tanker"] = ""
        else:
            items = per.get((r["site"], r["date"]), {})
            n = max(int(r["n_passes"] or 0), 1)  # all the day's passes (fixed 2026-11-06: was len(items))
            r[tag] = round(sum(v[0] for v in items.values()) / n, 2)
            r["n_cargo_tanker"] = round(sum(v[1] for v in items.values()) / n, 2)
    out = run / "daily_vessel_counts_sized.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print(f"\n-> {HERE / 'detections_size.csv'}\n-> {out}  (cutoff {args.cutoff_m:.0f} m)")
    cnt = [d for d in dets if d["counted_filtered"]]
    for site in ["port_au_prince_main", "cap_haitien_port", "port_lafito"]:
        L = np.array([d["length_m"] for d in cnt if d["site"] == site])
        obs = [r for r in rows if r["site"] == site and r["status"] == "observed"]
        print(f"  {site:20s} counted {len(L):4d} | length median {np.median(L):5.0f} m, p90 {np.percentile(L, 90):5.0f} m"
              f" | >= {args.cutoff_m:.0f} m: {(L >= args.cutoff_m).mean():.0%}"
              f" | per observed day: all {np.mean([float(r['n_vessels_filtered']) for r in obs]):.2f},"
              f" large {np.mean([float(r[tag]) for r in obs]):.2f}, cargo/tanker {np.mean([float(r['n_cargo_tanker']) for r in obs]):.2f}")


if __name__ == "__main__":
    main()
