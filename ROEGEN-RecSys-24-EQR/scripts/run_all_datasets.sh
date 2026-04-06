#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Dataset → cities mapping
declare -A DATASET_CITIES
DATASET_CITIES["TripAdvisor_Hotel"]="chicago london montreal nyc"
DATASET_CITIES["Yelp_Restaurant"]="nor phi"
DATASET_CITIES["Traveldest"]="cities"

for DOMAIN in "${!DATASET_CITIES[@]}"; do
    for CITY in ${DATASET_CITIES[$DOMAIN]}; do
        echo "============================================================"
        echo "Running all experiments: DOMAIN=${DOMAIN}  CITY=${CITY}"
        echo "============================================================"

        DOMAIN="$DOMAIN" \
        CITY="$CITY" \
        bash "$ROOT_DIR/scripts/run_all_experiments.sh"
    done
done

echo "All datasets and cities completed."
