#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"
weights=${1:?Usage: evaluate.sh WEIGHTS DATA [options]}
data=${2:?Missing validation directory}
shift 2
run_featflow val --weights "$weights" --data "$data" "$@"
