#!/usr/bin/env bash
# Downloads the released WATF-Net checkpoint (Trial 82, 379 MB) from the GitHub release.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=${WATFNET_CKPT_URL:-https://github.com/<GITHUB_USER>/WATF-Net/releases/download/v1.0/watfnet_trial82.pth}
SHA256=${WATFNET_CKPT_SHA256:-84d56806f259a6e95e9fe80fc9d59bbeff471e8d48a0438a5b60ffd5522ee03b}
mkdir -p checkpoints
if [ ! -f checkpoints/watfnet_trial82.pth ]; then
  curl -L --fail -o checkpoints/watfnet_trial82.pth "$URL"
fi
if [ -n "$SHA256" ]; then
  echo "$SHA256  checkpoints/watfnet_trial82.pth" | sha256sum -c -
fi
