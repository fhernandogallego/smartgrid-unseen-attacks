#!/usr/bin/env bash
# Runs the pipeline in the current Python environment (see README.md).
#   bash run.sh prepare       -> download and prepare the MSU/ORNL dataset
#   bash run.sh experiments   -> environment record, all MSU/ORNL experiments, Mahalanobis analysis
#                                AUROC against natural events / normal operation, and hybrids at equal false alarms
#   bash run.sh timing        -> repeat the training-time measurement (run it on an idle machine)
#   bash run.sh sensitivity   -> random split with a matched training size (both datasets) and LOFO without
#                                any run of the held-out scenario (TU Delft); run it after prepare and tud
#   bash run.sh tud           -> second dataset: TU Delft digital substation (download, prepare,
#                                experiments and tables; needs bsdtar and about 4.5 GB of disk)
# Interrupted runs can be restarted: finished configurations are skipped.
set -euo pipefail

MODE="${1:?Usage: bash run.sh prepare|experiments|timing|tud|sensitivity}"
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
    mkdir -p analysis
    python 08_auroc_natural.py --results "$OUT/lofo_all.jsonl" --out analysis
    python 09_msu_rules.py --data "$PROC" --out analysis
    python 16_matched_fpr.py --data "$PROC" --out "$OUT/matched_fpr.json" --n-jobs "$NJOBS"
    ;;
  timing)
    uptime
    python 07_fit_time.py --data "$PROC" --features all --out "$OUT" --n-jobs "$NJOBS"
    ;;
  tud)
    # Cibin et al., IEEE Access 2026; Zenodo 10.5281/zenodo.23558261 (CC BY 4.0, 485 MB)
    TUD_RAW="$DATA_DIR/raw/tud_cpps"
    TUD_PROC="$DATA_DIR/processed/tud_cpps"
    RAR="$TUD_RAW/cpps_tud.rar"
    mkdir -p "$TUD_RAW"
    if [ ! -f "$RAR" ]; then
      curl -L --fail -o "$RAR" "https://zenodo.org/records/23558261/files/2026_10_19_CPPS_Dataset_CyberSec_DigitalSubstation_TUD.rar?download=1"
    fi
    python -c "import hashlib, sys; h = hashlib.md5(open(sys.argv[1], 'rb').read()).hexdigest(); sys.exit(0 if h == '1b55cedac6800b6bc8eb1a1debea5e63' else 'MD5 mismatch: ' + h)" "$RAR"
    if [ ! -d "$TUD_RAW/2026_10_19_CPPS_Dataset_CyberSec_DigitalSubstation_TUD" ]; then
      command -v bsdtar >/dev/null || { echo "bsdtar not found (install libarchive, e.g. conda install -c conda-forge libarchive)"; exit 1; }
      # CSV files and network captures of all runs
      bsdtar -xf "$RAR" -C "$TUD_RAW" --include "*.csv" --include "*.md" --include "*.pcapng"
    fi
    python 00_environment.py --out "$OUT/environment_tud.json"
    python 10_tud_prepare.py --raw "$TUD_RAW" --out "$TUD_PROC"
    for FEATS in pmu all; do
      python 11_tud_experiments.py --data "$TUD_PROC" --exp split --features "$FEATS" --out "$OUT" --n-jobs "$NJOBS"
      python 11_tud_experiments.py --data "$TUD_PROC" --exp lofo  --features "$FEATS" --out "$OUT" --n-jobs "$NJOBS"
    done
    python 12_tud_analyze.py --results "$OUT" --out analysis/tud
    python 14_tud_network.py --raw "$TUD_RAW" --data "$TUD_PROC" --out "$TUD_PROC"_net --n-jobs "$NJOBS"
    for FEATS in net allnet; do
      python 11_tud_experiments.py --data "$TUD_PROC"_net --exp lofo --features "$FEATS" --out "$OUT" --n-jobs "$NJOBS"
    done
    python 12_tud_analyze.py --results "$OUT" --out analysis/tud
    python 13_tud_rules.py --data "$TUD_PROC" --out analysis/tud
    python 17_incidents.py --data "$TUD_PROC"_net --out "$OUT/incidents" --n-jobs "$NJOBS"
    python 17_incidents.py --data "$TUD_PROC"_net --out "$OUT/incidents" --latex analysis/tud
    ;;
  sensitivity)
    TUD_PROC="$DATA_DIR/processed/tud_cpps"
    SENS="$OUT/sensitivity"
    python 15_sensitivity.py --bank msu --check size --data "$PROC" --out "$SENS" --features all --n-jobs "$NJOBS"
    for FEATS in pmu all; do
      python 15_sensitivity.py --bank tud --check size --data "$TUD_PROC" --out "$SENS" --features "$FEATS" --n-jobs "$NJOBS"
      python 15_sensitivity.py --bank tud --check windows --data "$TUD_PROC" --out "$SENS" --features "$FEATS" --n-jobs "$NJOBS"
      python 15_sensitivity.py --bank tud --check runs --data "$TUD_PROC" --out "$SENS" --features "$FEATS" --n-jobs "$NJOBS"
    done
    python 15_sensitivity.py --bank tud --check windows --data "$TUD_PROC"_net --out "$SENS" --features allnet --n-jobs "$NJOBS"
    python 15_sensitivity.py --bank tud --check runs --data "$TUD_PROC"_net --out "$SENS" --features allnet --n-jobs "$NJOBS"
    ;;
  *)
    echo "Unknown mode: $MODE (use prepare, experiments, timing, tud or sensitivity)"; exit 1 ;;
esac
