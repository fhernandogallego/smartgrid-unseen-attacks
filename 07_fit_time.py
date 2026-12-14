#!/usr/bin/env python3
"""Vuelve a medir SOLO el tiempo de entrenamiento (columna «Training» de la tabla de coste).

En results_v2, LightGBM y XGBoost tardaron unas 60 veces más que en la primera ejecución con los
mismos ajustes, mientras que RF, LogReg y las latencias con un hilo no cambiaron: el PC
probablemente estaba ocupado. Este script repite los mismos entrenamientos que 03_experiments.py
(LOFO: supervisados sin cada familia y detectores de una clase sin ataques, 3 folds × semillas)
sin evaluar nada, y anota la carga del sistema antes y después de cada medida.

Antes, un diagnóstico rápido: LightGBM y XGBoost en el fold 0 con 1, 8, 16 y 32 hilos.

    python 07_fit_time.py --data $DATA_DIR/processed/msu_power --out results_v2 --n-jobs 32

Escribe <out>/fit_time_<features>.json. Si existe, 04_analyze.py lo usa para la columna
«Training» en lugar de los fit_seconds de los .jsonl. Lanzarlo con el PC libre (comprobar con
`uptime` que la carga es menor que 1).
"""
import argparse
import importlib.util
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("exp", HERE / "03_experiments.py")
exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp)


def load1():
    try:
        return round(os.getloadavg()[0], 2)
    except OSError:
        return None


def timed(fn):
    l0 = load1()
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0, l0, load1()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carpeta con data.parquet y meta.json")
    ap.add_argument("--features", default="all", choices=["all", "pmu"])
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=os.cpu_count())
    ap.add_argument("--diag-threads", type=int, nargs="*", default=[1, 8, 16, 32],
                    help="hilos del diagnóstico de LightGBM/XGBoost (vacío = sin diagnóstico)")
    args = ap.parse_args()

    data = Path(args.data)
    df = pd.read_parquet(data / "data.parquet")
    meta = json.loads((data / "meta.json").read_text())
    feats = meta["features"] if args.features == "all" else meta["pmu_features"]
    X_all = df[feats].to_numpy(np.float32)
    y_all = df["event"].map({e: i for i, e in enumerate(exp.EVENTS)}).to_numpy()
    non_attack = (df["event"] != "Attack").to_numpy()

    start_load = load1()
    print(f"{len(df):,} filas | {len(feats)} variables ({args.features}) | n_jobs {args.n_jobs} | "
          f"carga del sistema al empezar {start_load}", flush=True)
    if start_load is not None and start_load > 1.0:
        print("AVISO: el PC no está libre (carga > 1). Los tiempos saldrán inflados.", flush=True)

    # Diagnóstico: ¿es cosa de los hilos o del PC ocupado?
    diag = []
    tr_sets, _, _ = exp.set_splits(0)
    keep = df["set_id"].isin(tr_sets).to_numpy()
    for name in ["lgbm", "xgb"]:
        for nj in args.diag_threads:
            s, l0, l1 = timed(lambda: exp.fit_supervised(name, 0, nj, X_all[keep], y_all[keep]))
            diag.append({"model": name, "n_jobs": nj, "fit_seconds": s, "load_before": l0, "load_after": l1})
            print(f"[diag] {name:<5} {nj:>2} hilos: {s:7.2f} s (carga {l0} -> {l1})", flush=True)

    runs = []
    for seed in args.seeds:
        for fold in range(len(exp.FOLDS)):
            tr_sets, _, _ = exp.set_splits(fold)
            tr = df["set_id"].isin(tr_sets).to_numpy()
            for name in exp.ONECLASS:
                s, l0, l1 = timed(lambda: exp.OneClass(name, seed, args.n_jobs).fit(X_all[tr & non_attack]))
                runs.append({"model": name, "type": "one-class", "seed": seed, "fold": fold,
                             "heldout": "all_unseen", "fit_seconds": s, "load_before": l0, "load_after": l1})
                print(f"[s{seed}|fold{fold}] {name:<12} {'':<21} {s:7.2f} s (carga {l0} -> {l1})", flush=True)
            for held in exp.FAMILIES:
                keep = tr & (df["family"] != held).to_numpy()
                for name in exp.SUPERVISED:
                    s, l0, l1 = timed(lambda: exp.fit_supervised(name, seed, args.n_jobs, X_all[keep], y_all[keep]))
                    runs.append({"model": name, "type": "supervised", "seed": seed, "fold": fold,
                                 "heldout": held, "fit_seconds": s, "load_before": l0, "load_after": l1})
                    print(f"[s{seed}|fold{fold}] {name:<12} sin={held:<21} {s:7.2f} s (carga {l0} -> {l1})",
                          flush=True)

    summary = pd.DataFrame(runs).groupby("model")["fit_seconds"].agg(["mean", "std", "min", "max"]).round(2)
    print("\n" + summary.to_string())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fit_time_{args.features}.json"
    path.write_text(json.dumps({
        "features": args.features, "n_jobs": args.n_jobs, "cpu_threads": os.cpu_count(),
        "load_start": start_load, "load_end": load1(), "timestamp": datetime.now().isoformat(timespec="seconds"),
        "diagnostic": diag, "runs": runs}, indent=1))
    print(f"resultados en {path}")


if __name__ == "__main__":
    main()
