#!/usr/bin/env bash
# Downloads the released WATF-Net checkpoint (det-1232, 379 MB) from the GitHub release.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=${WATFNET_CKPT_URL:-https://github.com/nitvishnoi/WATFNet-BDD100K-Paper/releases/download/v1.1/watfnet_det-1232.pth}
SHA256=${WATFNET_CKPT_SHA256:-72248d4626905b1c5fd7bd71c6f1be53ad68fc87a737f20bbeaeb1a40071317b}
mkdir -p checkpoints
if [ ! -f checkpoints/watfnet_det-1232.pth ]; then
  curl -L --fail -o checkpoints/watfnet_det-1232.pth "$URL"
fi
if [ -n "$SHA256" ]; then
  echo "$SHA256  checkpoints/watfnet_det-1232.pth" | sha256sum -c -
fi
