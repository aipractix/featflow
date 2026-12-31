#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec bash scripts/train.sh experiments/eyewear-verification/configs/resnet50_arcface.yaml "$@"
