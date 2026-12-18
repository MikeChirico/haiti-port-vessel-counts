#!/usr/bin/env python3
"""
Stage 2 of optical_ml: run AI2's pretrained Sentinel-2 vessel detector, zero-shot.

Pipeline (optical_ml/):
  1. fetch_l1c.py            -- L1C chips matching each labeled crop
  2. predict_ai2_s2.py       -- AI2 rslearn Sentinel-2 vessel detector (this script)
  3. score_predictions.py    -- compare predictions to the human labels

Model: allenai/rslearn_projects sentinel2_vessels, run data_20250213_02_all_bands
(Swin-B + FPN + Faster R-CNN, 9 L1C bands, CC-BY/Apache-2.0). Architecture and
preprocessing are copied from third_party/rslearn_projects/data/sentinel2_vessels/
config.yaml and config_predict_local_files.json. The model is built directly from
rslearn classes, and its weights are loaded from the Lightning checkpoint. This skips
rslearn's dataset/window machinery, which we don't need for ~64 local chips.
  - remap:      DN -> clip(DN - 1000, 0, 10000)   (the +1000 L1C offset, baseline >= 04.00)
  - normalize:  RGB (B04,B03,B02) / 3000, others / 8160, clipped to [0, 1]
  - inference:  512 px patches, 10% overlap, distance-NMS at 10 px between patches
                (rslp.utils.nms.distance_nms, the same merger AI2 uses in production)

Output: predictions/ai2_s2/<site>/<chip>.geojson, one Point per detection, with
score, the box in chip pixels, and map coordinates. Every detection with score
>= 0.05 is kept (Faster R-CNN's own floor), so score_predictions.py can sweep the
threshold. AI2's production threshold is 0.8.

Caveats:
  - AI2's production pipeline also drops detections near known marine
    infrastructure (NearInfraFilter). That is NOT applied here, since in a port it would
    mostly act on piers, which are exactly where we want to see what the model does.
  - Zero-shot: no Haiti data was used in training. Port/dock scenes are a small
    part of AI2's global training set, so docked ships are the expected weak spot.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
from pyproj import Transformer
from rslearn.models.faster_rcnn import FasterRCNN
from rslearn.models.fpn import Fpn
from rslearn.models.multitask import MultiTaskModel
from rslearn.models.swin import Swin
from rslearn.train.model_context import ModelContext, RasterImage

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "third_party" / "rslearn_projects"))
from rslp.utils.nms import distance_nms  # noqa: E402

CKPT = HERE / "checkpoints" / "sentinel2_vessels_best.ckpt"
CHIPS_DIR = HERE / "chips"
OUT_DIR = HERE / "predictions" / "ai2_s2"
PATCH = 512
OVERLAP = 0.1
NMS_PX = 10
RGB_STD, OTHER_STD = 3000.0, 8160.0


def build_model(device):
    model = MultiTaskModel(
        encoder=[
            Swin(pretrained=False, input_channels=9, output_layers=[1, 3, 5, 7]),
            Fpn(in_channels=[128, 256, 512, 1024], out_channels=128),
        ],
        decoders={"detect": [FasterRCNN(downsample_factors=[4, 8, 16, 32], num_channels=128,
                                         num_classes=2, anchor_sizes=[[32], [64], [128], [256]])]},
    )
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)["state_dict"]
    sd = {k.removeprefix("model."): v for k, v in sd.items() if k.startswith("model.")}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def preprocess(dn, baseline=400):
    """uint16 L1C DN (9,H,W) -> normalized float32, exactly as AI2's predict config.
    Processing baselines >= 04.00 (from 25 Jan 2022) carry a +1000 DN offset that AI2's remap
    removes. Older products have no offset, so nothing is subtracted (harmonised to the same scale)."""
    offset = 1000.0 if baseline >= 400 else 0.0
    x = np.clip(dn.astype(np.float32) - offset, 0, 10000)
    x[:3] /= RGB_STD
    x[3:] /= OTHER_STD
    return np.clip(x, 0, 1)


def patch_origins(size):
    if size <= PATCH:
        return [0]
    step = int(PATCH * (1 - OVERLAP))
    starts = list(range(0, size - PATCH, step)) + [size - PATCH]
    return sorted(set(starts))


@torch.no_grad()
def detect(model, x, device):
    """Run the detector over (9,H,W) normalized array; returns boxes (N,4) px, scores (N,)."""
    _, H, W = x.shape
    boxes, scores = [], []
    for r0 in patch_origins(H):
        for c0 in patch_origins(W):
            patch = x[:, r0:r0 + PATCH, c0:c0 + PATCH]
            t = torch.from_numpy(np.ascontiguousarray(patch))[:, None].to(device)  # C,T=1,H,W
            ctx = ModelContext(inputs=[{"image": RasterImage(t)}], metadatas=[None])
            out = model(ctx).outputs[0]["detect"]
            keep = out["labels"] == 1  # class 1 = vessel
            b = out["boxes"][keep].cpu().numpy()
            b[:, [0, 2]] += c0
            b[:, [1, 3]] += r0
            boxes.append(b)
            scores.append(out["scores"][keep].cpu().numpy())
    boxes = np.concatenate(boxes) if boxes else np.zeros((0, 4))
    scores = np.concatenate(scores) if scores else np.zeros(0)
    if len(boxes):
        centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
        keep = distance_nms(centers, scores, NMS_PX)
        boxes, scores = boxes[keep], scores[keep]
    return boxes, scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--chips-dir", type=Path, default=CHIPS_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(device)
    chips = sorted(args.chips_dir.glob(f"{args.site or '*'}/*.tif"))
    print(f"{len(chips)} chip(s), device={device}")
    for chip in chips:
        out_path = args.out_dir / chip.parent.name / f"{chip.stem}.geojson"
        if out_path.exists() and not args.overwrite:
            continue
        with rasterio.open(chip) as src:
            dn, T, crs, tags = src.read(), src.transform, src.crs, src.tags()
        boxes, scores = detect(model, preprocess(dn, int(tags.get("processing_baseline", 400))), device)
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        feats = []
        for (x0, y0, x1, y1), s in zip(boxes, scores):
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            mx, my = (float(v) for v in T * (cx, cy))
            lon, lat = to_ll.transform(mx, my)
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                          "properties": {"score": round(float(s), 4), "map_x": mx, "map_y": my,
                                         "box_px": [round(float(v), 1) for v in (x0, y0, x1, y1)]}})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "type": "FeatureCollection", "crs_map": str(crs), "chip": chip.name,
            "pad_px": int(tags.get("pad_px", 0)), "label_stem": tags.get("label_stem"),
            "features": feats}, indent=1))
        print(f"  {chip.stem}: {len(feats)} det (>=0.05), {int((scores >= 0.8).sum())} at >=0.8")


if __name__ == "__main__":
    main()
