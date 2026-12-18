#!/usr/bin/env bash
# Clone AI2's rslearn_projects (Apache-2.0) at the commit the published counts were made with.
# The detectors are built from its model definitions (optical_ml/predict_ai2_s2.py, s1/predict_s1.py).
set -euo pipefail
cd "$(dirname "$0")/../optical_ml"
D=third_party/rslearn_projects
COMMIT=9d7c5e3eab573b9f6dae0e6aff0cf164996c41f2
if [[ ! -d $D/.git ]]; then
  mkdir -p third_party
  git clone https://github.com/allenai/rslearn_projects "$D"
fi
git -C "$D" fetch --quiet origin "$COMMIT" 2>/dev/null || true
git -C "$D" checkout --quiet "$COMMIT"
echo "rslearn_projects at $(git -C "$D" rev-parse --short HEAD)"
