#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"
config=${1:?Usage: train.sh CONFIG [options] [key=value ...]}
shift
run_featflow train --config "$config" "$@"
