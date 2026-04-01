#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "Running dense experiments"
bash "$ROOT_DIR/scripts/experiment_dense.sh"

echo "Running sparse experiments"
bash "$ROOT_DIR/scripts/experiment_sparse.sh"

echo "Running hybrid experiments"
bash "$ROOT_DIR/scripts/experiment_hybrid.sh"

echo "All experiments completed"