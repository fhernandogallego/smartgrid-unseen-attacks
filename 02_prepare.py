"""Convierte los 15 ARFF del Power System Attack Dataset (MSU/ORNL) en un único parquet.

Uso:
    python 02_prepare.py --raw DATA_DIR/raw/msu_power --out DATA_DIR/processed/msu_power

Genera en <out>/:
    data.parquet   128 variables + scenario, set_id, event (Normal/Natural/Attack), family
    meta.json      escenarios, familias, valores infinitos, duplicados, grupos de variables

Decisiones (van a la metodología del artículo):
  * set_id = número del fichero (data1 ... data15). Los experimentos parten por conjunto,
    no al azar: las filas de un mismo conjunto son muestras de las mismas series temporales.
  * event: Normal (escenario 41), Natural (faltas 1-6 y mantenimiento 13-14), Attack (resto).
  * family (solo ataques): data_injection (7-12), command_injection (15-20),
    relay_setting_change (21-30, 35-40). Es la unidad que se deja fuera para simular ataques no vistos.
  * Impedancia infinita (línea abierta): se sustituye por un valor fijo grande (INF_VALUE)
    y se añade un indicador por relé.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

NATURAL = set(range(1, 7)) | {13, 14}
NORMAL = {41}
FAMILIES = {
    "data_injection": set(range(7, 13)),
    "command_injection": set(range(15, 21)),
    "relay_setting_change": set(range(21, 31)) | set(range(35, 41)),
}
LOG_PREFIXES = ("control_panel_log", "relay", "snort_log")
INF_VALUE = 1e6


def read_arff(path):
    names, rows, in_data = [], [], False
    with path.open(errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if in_data:
                rows.append(next(csv.reader([s])))
            elif s.lower().startswith("@attribute"):
                rest = s[len("@attribute"):].strip()
                if rest.startswith("'"):
                    names.append(rest[1:rest.index("'", 1)])
                else:
                    names.append(rest.split(None, 1)[0])
            elif s.lower().startswith("@data"):
                in_data = True
    df = pd.DataFrame(rows, columns=names)
    return df.apply(pd.to_numeric, errors="coerce")


def event_of(scenario):
    if scenario in NORMAL:
        return "Normal"
    if scenario in NATURAL:
        return "Natural"
    return "Attack"


def family_of(scenario):
    for fam, ids in FAMILIES.items():
        if scenario in ids:
            return fam
    return "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="carpeta con los 15 .arff")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = sorted(Path(args.raw).glob("*.arff"), key=lambda p: int(re.search(r"data(\d+)", p.name).group(1)))
    if len(files) != 15:
        print(f"[aviso] se esperaban 15 ficheros y hay {len(files)}")

    parts = []
    for f in files:
        df = read_arff(f)
        df["set_id"] = int(re.search(r"data(\d+)", f.name).group(1))
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)

    df["scenario"] = df.pop("marker").astype(int)
    df["event"] = df["scenario"].map(event_of)
    df["family"] = df["scenario"].map(family_of)

    meta_cols = ["set_id", "scenario", "event", "family"]
    features = [c for c in df.columns if c not in meta_cols]

    n_nan = int(df[features].isna().sum().sum())
    n_posinf = int(np.isposinf(df[features]).sum().sum())
    n_neginf = int(np.isneginf(df[features]).sum().sum())
    inf_cols = [c for c in features if np.isinf(df[c]).any()]
    for c in inf_cols:
        df[f"{c}_is_inf"] = np.isinf(df[c]).astype(np.float32)
        df[c] = df[c].replace([np.inf], INF_VALUE).replace([-np.inf], -INF_VALUE)
    df[features] = df[features].fillna(0)
    features = [c for c in df.columns if c not in meta_cols]

    constant = [c for c in features if df[c].nunique() <= 1]
    df = df.drop(columns=constant)
    features = [c for c in features if c not in constant]
    df[features] = df[features].astype(np.float32)

    dup_all = int(df.duplicated(subset=features + ["scenario"]).sum())
    contradictory = int(df.drop_duplicates(subset=features + ["scenario"])
                        .duplicated(subset=features, keep=False).sum())
    dup_cross_set = int(df.drop_duplicates(subset=features + ["set_id"])
                        .duplicated(subset=features, keep=False).sum())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "data.parquet", index=False)

    log_features = [c for c in features if c.startswith(LOG_PREFIXES)]
    meta = {
        "source": str(args.raw),
        "files": [f.name for f in files],
        "rows": int(len(df)),
        "n_features": len(features),
        "features": features,
        "log_features": log_features,
        "pmu_features": [c for c in features if c not in log_features],
        "nan_values_filled": n_nan,
        "pos_inf": n_posinf, "neg_inf": n_neginf,
        "inf_columns_with_indicator": inf_cols,
        "dropped_constant_cols": constant,
        "exact_duplicates": dup_all,
        "contradictory_rows": contradictory,
        "rows_shared_across_sets": dup_cross_set,
        "rows_per_set": {int(k): int(v) for k, v in df["set_id"].value_counts().sort_index().items()},
        "rows_per_event": {k: int(v) for k, v in df["event"].value_counts().items()},
        "rows_per_family": {k: int(v) for k, v in df["family"].value_counts().items()},
        "rows_per_scenario": {int(k): int(v) for k, v in df["scenario"].value_counts().sort_index().items()},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    print(f"filas: {len(df):,} | variables: {len(features)} (PMU {len(meta['pmu_features'])}, "
          f"registros {len(log_features)}) | conjuntos: {df['set_id'].nunique()}")
    print(f"inf: +{n_posinf} / -{n_neginf} en {inf_cols} | NaN rellenados: {n_nan} | constantes: {constant}")
    print(f"duplicados exactos: {dup_all} | contradictorias: {contradictory} | "
          f"filas repetidas entre conjuntos: {dup_cross_set}")
    print("eventos:", meta["rows_per_event"])
    print("familias:", meta["rows_per_family"])
    print(f"guardado en {out}")


if __name__ == "__main__":
    main()
