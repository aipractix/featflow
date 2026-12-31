#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec bash scripts/train.sh experiments/eyewear-verification/configs/dinov3_projection.yaml "$@"
