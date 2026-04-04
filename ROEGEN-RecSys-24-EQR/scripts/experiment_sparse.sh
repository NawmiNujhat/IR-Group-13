#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RETRIEVER_TYPE="sparse" \
QUERY_RETRIEVER_TYPE="sparse" \
bash "$ROOT_DIR/scripts/run_experiment.sh"