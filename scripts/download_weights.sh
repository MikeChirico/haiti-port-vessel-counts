#!/usr/bin/env bash
# Download the three AI2 model checkpoints the pipeline uses (about 3.5 GB) into optical_ml/checkpoints/
# and check them against the copies the published counts were made with.
# Public bucket, no login. Re-running skips files that are already present and correct.
set -euo pipefail
cd "$(dirname "$0")/../optical_ml"
mkdir -p checkpoints
B=https://storage.googleapis.com/ai2-rslearn-projects-data/projects
# name | URL | sha256
while IFS='|' read -r name url sum; do
  f="checkpoints/$name"
  if [[ -f "$f" ]] && echo "$sum  $f" | sha256sum -c --quiet 2>/dev/null; then echo "ok    $name"; continue; fi
  echo "fetch $name"
  curl -fL --retry 5 -C - -o "$f" "$url"
  echo "$sum  $f" | sha256sum -c --quiet || {
    echo "  $name doesn't match the checkpoint used for the published counts (AI2 may have replaced it)."; exit 1; }
done <<LIST
sentinel2_vessels_best.ckpt|$B/sentinel2_vessels/data_20250213_02_all_bands/checkpoints/best.ckpt|2547ad10516cecc2471bfcdfdb0ff195b2a95a7c94385a46a3827025a0621f72
sentinel2_vessel_attribute.ckpt|$B/sentinel2_vessel_attribute/data_20250205_regress_00/checkpoints/best.ckpt|303cd443546af079c9ab4e048a628677074d64139fe22edd89b626d96e11837d
sentinel1_vessels.ckpt|$B/20260626_num_historical/data_20250521_model_20250530_satlaspretrain_unfreeze4_13_1hist/best.ckpt|85f86043db84f7e899de5c6642c3a0afc591621d277080a298d023b81c3633c5
LIST
echo "All checkpoints present and verified."
