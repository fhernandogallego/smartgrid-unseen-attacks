#!/usr/bin/env bash
# Runs the pipeline in the current Python environment (see README.md).
#   bash run.sh prepare       -> download and prepare the dataset
#   bash run.sh experiments   -> environment record, all experiments and the Mahalanobis analysis
# Interrupted runs can be restarted: finished configurations are skipped.
set -euo pipefail

MODE="${1:?Usage: bash run.sh prepare|experiments}"
cd "$(dirname "$0")"

DATA_DIR="${DATA_DIR:-$PWD/data}"
NJOBS="${NJOBS:--1}"
RAW="$DATA_DIR/raw/msu_power"
PROC="$DATA_DIR/processed/msu_power"
OUT="${OUT:-results}"
mkdir -p "$OUT"

case "$MODE" in
  prepare)
    DATA_DIR="$DATA_DIR" bash 01_download_data.sh
    python 02_prepare.py --raw "$RAW" --out "$PROC"
    ;;
  experiments)
    python 00_environment.py --out "$OUT/environment.json"
    for FEATS in all pmu; do
      python 03_experiments.py --data "$PROC" --exp split --features "$FEATS" --out "$OUT" --n-jobs "$NJOBS"
      python 03_experiments.py --data "$PROC" --exp lofo  --features "$FEATS" --out "$OUT" --n-jobs "$NJOBS"
      python 06_mahalanobis_contrib.py --data "$PROC" --features "$FEATS" --out "$OUT"
    done
    ;;
  *)
    echo "Unknown mode: $MODE (use prepare or experiments)"; exit 1 ;;
esac
