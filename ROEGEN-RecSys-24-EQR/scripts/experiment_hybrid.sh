#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RETRIEVER_TYPE="hybrid" \
QUERY_RETRIEVER_TYPE="dense" \
ALPHA="${ALPHA:-0.6}" \
bash "$ROOT_DIR/scripts/run_experiment.sh"