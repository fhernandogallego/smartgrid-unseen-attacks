#!/usr/bin/env python3
"""Línea base sin aprendizaje para los datos de TU Delft: una regla de coherencia de la protección.

La regla marca una ventana cuando ha habido un disparo de algún IED o una maniobra del interruptor en
los últimos 2 s y ninguna sobrecorriente en los últimos 2 s: una protección que actúa sin falta.
No se entrena, así que se evalúa sobre todas las ventanas (equivale a promediar los cinco folds
ponderando por ventanas).

    python 13_tud_rules.py --data $DATA_DIR/processed/tud_cpps --out results_v3/tud

Escribe tud_rules.csv (detección por familia, en falta y fuera de falta, y FPR en eventos naturales y
en operación normal) e imprime qué escenarios naturales dispara la regla.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CAP = 2.0  # s, el mismo límite que las variables causales de 10_tud_prepare.py
FAMILIES = ["goose_injection", "resource_exhaustion", "sv_injection", "reconnaissance"]


def protection_without_fault(d):
    acted = np.minimum.reduce([d["t_since_cb_change"], d["t_since_ied_trip"], d["t_since_vied_trip"]]) < CAP
    return acted & (d["t_since_overcurrent"] >= CAP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carpeta con data.parquet de 10_tud_prepare.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = pd.read_parquet(Path(args.data) / "data.parquet")
    flag = protection_without_fault(d)
    fault = d["fault_active"].astype(bool)
    row = {"rule": "protection_without_overcurrent",
           "fpr_natural": flag[d["event"] == "Natural"].mean(),
           "fpr_normal": flag[d["event"] == "Normal"].mean()}
    for fam in FAMILIES:
        m = (d["event"] == "Attack") & (d["family"] == fam)
        row[f"det_{fam}"] = flag[m].mean()
        row[f"det_{fam}_fault"] = flag[m & fault].mean() if (m & fault).any() else np.nan
        row[f"det_{fam}_nofault"] = flag[m & ~fault].mean() if (m & ~fault).any() else np.nan
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame([row])
    res.to_csv(out / "tud_rules.csv", index=False)
    print(res.T.round(3).to_string(header=False))
    nat = d[(d["event"] == "Natural") & flag]
    print("\neventos naturales marcados, por escenario:", nat["scenario"].value_counts().to_dict())


if __name__ == "__main__":
    main()
