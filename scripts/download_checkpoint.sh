#!/usr/bin/env bash
# Downloads the released WATF-Net checkpoint (Trial 84, 379 MB) from the GitHub release.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=${WATFNET_CKPT_URL:-https://github.com/<GITHUB_USER>/WATF-Net/releases/download/v1.1/watfnet_trial84.pth}
SHA256=${WATFNET_CKPT_SHA256:-72248d4626905b1c5fd7bd71c6f1be53ad68fc87a737f20bbeaeb1a40071317b}
mkdir -p checkpoints
if [ ! -f checkpoints/watfnet_trial84.pth ]; then
  curl -L --fail -o checkpoints/watfnet_trial84.pth "$URL"
fi
if [ -n "$SHA256" ]; then
  echo "$SHA256  checkpoints/watfnet_trial84.pth" | sha256sum -c -
fi
