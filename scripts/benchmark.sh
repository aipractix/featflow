#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"
archive=${1:?Usage: benchmark.sh ARCHIVE.npz [--batch-size N]}
shift
run_featflow benchmark "$archive" "$@"
