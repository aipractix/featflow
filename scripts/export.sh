#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"
weights=${1:?Usage: export.sh WEIGHTS [--output PATH] [options]}
shift
dir=$(dirname "$weights")
if [[ $(basename "$dir") == weights ]]; then dir=$(dirname "$dir"); fi
run_featflow export --weights "$weights" --output "$dir/export/model.onnx" "$@"
