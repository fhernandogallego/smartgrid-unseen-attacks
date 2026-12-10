#!/usr/bin/env bash
# Descarga el Power System Attack Dataset (Mississippi State University / ORNL), versión multiclase.
#   bash 01_download_data.sh
# Usa el mismo entorno "tesis" del artículo 1 (necesita py7zr para descomprimir el .7z).
set -euo pipefail

DATA_DIR="${DATA_DIR:-$HOME/tesis/data}"
RAW="$DATA_DIR/raw/msu_power"
mkdir -p "$RAW"
BASE="http://www.ece.uah.edu/~thm0009/icsdatasets"

if [ ! -f "$RAW/multiclass.7z" ]; then
  echo ">> Descargando multiclass.7z (~20 MB)"
  curl -fL -o "$RAW/multiclass.7z" "$BASE/multiclass.7z"
fi
if [ ! -f "$RAW/PowerSystem_Dataset_README.pdf" ]; then
  curl -fL -o "$RAW/PowerSystem_Dataset_README.pdf" "$BASE/PowerSystem_Dataset_README.pdf"
fi

if ! ls "$RAW"/*.arff >/dev/null 2>&1; then
  echo ">> Descomprimiendo"
  python -c "import py7zr" 2>/dev/null || pip install py7zr
  python -m py7zr x "$RAW/multiclass.7z" "$RAW"
fi

N=$(ls "$RAW"/*.arff | wc -l)
echo ">> $N ficheros ARFF en $RAW (deberían ser 15)"
[ "$N" -eq 15 ] || { echo "ERROR: se esperaban 15 ficheros ARFF"; exit 1; }
