#!/usr/bin/env python3
"""
Sentinel-1 stage R2: run AI2's pretrained Sentinel-1 vessel detector on every port crop.

Model: allenai/rslearn_projects sentinel1_vessels, run data_20250521_model_20250530_
satlaspretrain_unfreeze4_13_1hist (Swin-B on two images + FPN + Faster R-CNN). Architecture and
preprocessing copied from third_party/rslearn_projects/data/sentinel1_vessels/config.yaml:
  - bands vv, vh as raw GRD amplitude; DN / 250, clipped to [0, 4]
  - two images stacked in time: the pass itself, then an older pass of the same place, which
    lets the model separate ships from fixed structures
  - 512 px patches, 10% overlap, distance-NMS at 10 px
The older image is the one 30-90 days earlier from the same relative orbit (same viewing
geometry) closest to 60 days before; if there is none, the same orbit direction. Passes with no
such image are skipped and listed.

Output: s1/pred/<site>/<chip>.geojson, every detection with score >= 0.05. Run in `rslearn` env.
"""
import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
import torch
from pyproj import Transformer
from rslearn.models.faster_rcnn import FasterRCNN
from rslearn.models.fpn import Fpn
from rslearn.models.multitask import MultiTaskModel
from rslearn.models.simple_time_series import SimpleTimeSeries
from rslearn.models.swin import Swin
from rslearn.train.model_context import ModelContext, RasterImage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "third_party" / "rslearn_projects"))
from predict_ai2_s2 import PATCH, patch_origins  # noqa: E402
from rslp.utils.nms import distance_nms  # noqa: E402

CKPT = HERE.parent / "checkpoints" / "sentinel1_vessels.ckpt"


def build_model(device):
    model = MultiTaskModel(
        encoder=[SimpleTimeSeries(encoder=Swin(pretrained=False, input_channels=2, output_layers=[1, 3, 5, 7]),
                                  num_timesteps_per_forward_pass=1, groups=[[0], [1]]),
                 Fpn(in_channels=[256, 512, 1024, 2048], out_channels=256)],
        decoders={"detect": [FasterRCNN(downsample_factors=[4, 8, 16, 32], num_channels=256, num_classes=2,
                                        anchor_sizes=[[32], [64], [128], [256]])]})
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k.removeprefix("model."): v for k, v in sd.items() if k.startswith("model.")}, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def detect(model, x, device):  # x: (2, T=2, H, W)
    boxes, scores = [], []
    for r0 in patch_origins(x.shape[2]):
        for c0 in patch_origins(x.shape[3]):
            t = torch.from_numpy(np.ascontiguousarray(x[:, :, r0:r0 + PATCH, c0:c0 + PATCH])).to(device)
            out = model(ModelContext(inputs=[{"image": RasterImage(t)}], metadatas=[None])).outputs[0]["detect"]
            k = out["labels"] == 1
            b = out["boxes"][k].cpu().numpy(); b[:, [0, 2]] += c0; b[:, [1, 3]] += r0
            boxes.append(b); scores.append(out["scores"][k].cpu().numpy())
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    if len(boxes):
        k = distance_nms(np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1), scores, 10)
        boxes, scores = boxes[k], scores[k]
    return boxes, scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2021-10-01", help="first date to predict (earlier crops are history only)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only", type=Path, help="text file of chip stems to run")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    chips = defaultdict(list)
    for f in sorted((HERE / "chips").glob("*/*.tif")):
        with rasterio.open(f) as r:
            t = r.tags()
            small = r.read(1, out_shape=(r.height // 8, r.width // 8))
        chips[f.parent.name].append({"f": f, "t": datetime.fromisoformat(t["datetime"].replace("Z", "+00:00")),
                                     "rel": t["rel_orbit"], "dir": t["orbit"], "valid": float((small > 0).mean())})
    only = set(args.only.read_text().split()) if args.only else None
    todo, nohist = [], []
    for site, cs in chips.items():
        for c in cs:
            if c["f"].name.split(f"{site}_")[1][:10] < args.start or (only and c["f"].stem not in only):
                continue
            if (HERE / "pred" / site / f"{c['f'].stem}.geojson").exists():
                continue
            hist = [h for h in cs if 30 <= (c["t"] - h["t"]).total_seconds() / 86400 <= 90 and h["dir"] == c["dir"]
                    and h["valid"] >= min(0.9, c["valid"] - 0.05)]
            same = [h for h in hist if h["rel"] == c["rel"]] or hist
            if not same:
                nohist.append(c["f"].stem); continue
            todo.append((site, c, min(same, key=lambda h: abs((c["t"] - h["t"]).total_seconds() / 86400 - 60))))
    print(f"{len(todo)} to run, {len(nohist)} without a usable older image, device {device}", flush=True)
    (HERE / "no_history.txt").write_text("\n".join(nohist))
    model = build_model(device)
    norm = lambda a: np.clip(a / 250.0, 0, 4).astype(np.float32)
    for n, (site, c, h) in enumerate(todo[: args.limit], 1):
        with rasterio.open(c["f"]) as r:
            a, T, crs = r.read(), r.transform, r.crs
        with rasterio.open(h["f"]) as r:
            b = r.read()
        boxes, scores = detect(model, np.stack([norm(a), norm(b)], 1), device)
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        feats = []
        for (x0, y0, x1, y1), s in zip(boxes, scores):
            mx, my = (float(v) for v in T * ((x0 + x1) / 2, (y0 + y1) / 2))
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": list(to_ll.transform(mx, my))},
                          "properties": {"score": round(float(s), 4), "map_x": mx, "map_y": my}})
        out = HERE / "pred" / site / f"{c['f'].stem}.geojson"; out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"type": "FeatureCollection", "crs_map": str(crs), "history": h["f"].stem,
                                   "same_orbit": h["rel"] == c["rel"], "features": feats}))
        if n % 50 == 0 or n <= 5:
            print(f"{n}/{len(todo)} {c['f'].stem}: {int((scores >= 0.7).sum())} det >=0.7", flush=True)


if __name__ == "__main__":
    main()
