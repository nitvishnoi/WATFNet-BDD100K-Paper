#!/usr/bin/env bash
# Downloads the released WATF-Net checkpoint (veh-1232, 379 MB) from the GitHub release.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=${WATFNET_CKPT_URL:-https://github.com/nitvishnoi/WATFNet-BDD100K-Paper/releases/download/v1.2/watfnet_veh-1232.pth}
SHA256=${WATFNET_CKPT_SHA256:-5988e7e80662bab2abb2cc766131a9a986be71a70775fffd975cd4cfb82f88a9}
mkdir -p checkpoints
if [ ! -f checkpoints/watfnet_veh-1232.pth ]; then
  curl -L --fail -o checkpoints/watfnet_veh-1232.pth "$URL"
fi
if [ -n "$SHA256" ]; then
  echo "$SHA256  checkpoints/watfnet_veh-1232.pth" | sha256sum -c -
fi
