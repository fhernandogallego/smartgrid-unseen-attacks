#!/usr/bin/env python3
"""TU Delft: alarmas por incidente en lugar de por ventana de 100 ms.

Un incidente es un tramo seguido de una ejecución con el mismo evento: un ataque (hasta el final de la
ejecución), una falta sin ataque o un tramo de operación normal. Hay alarma cuando se marcan k ventanas
seguidas (0,1, 0,5, 1, 2 y 3 s; las dos últimas se añadieron después de ver las tres primeras), todas dentro del incidente: una alarma que ya venía de antes del
ataque no cuenta como detección. El retraso va del inicio del ataque al final de la k-ésima ventana.
Los modelos, los folds y los umbrales son los del LOFO de 11_tud_experiments.py. Los modelos supervisados se
entrenan sin la familia excluida; su detección es la de esa familia y sus falsas alarmas, la media de las cuatro.

    python 17_incidents.py --data $TUD_PROC_net --out results/incidents              # guarda las ventanas marcadas
    python 17_incidents.py --data $TUD_PROC_net --out results/incidents --latex analysis/tud   # tabla y CSV
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FAMILIES = ["goose_injection", "resource_exhaustion", "sv_injection", "reconnaissance"]
K = (1, 5, 10, 20, 30)
NAMES = {"logreg": "LogReg", "mlp": "MLP", "rf": "RF", "extratrees": "ExtraTrees", "lgbm": "LightGBM", "xgb": "XGBoost",
         "pca": "PCA", "mahalanobis": "Mahalanobis", "iforest": "IForest", "lof": "LOF", "ocsvm": "OC-SVM",
         "autoencoder": "Autoencoder", "rf+mahalanobis": "RF + Mahalanobis", "lgbm+mahalanobis": "LightGBM + Mahalanobis",
         "rule": "Consistency rule"}


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def compute(exp, df, feats, args):
    y = df["event"].map({e: i for i, e in enumerate(exp.EVENTS)}).to_numpy()
    X = df[feats].to_numpy(np.float32)
    clean = (df["event"] != "Attack").to_numpy()
    for name in args.models:
        path, flags = Path(args.out) / f"flags_{name}.parquet", {}
        if path.exists():
            continue
        for seed in args.seeds:
            for fold in range(len(exp.FOLDS)):
                tr, va, te = (df["set_id"].isin(s).to_numpy() for s in exp.set_splits(fold))
                if name in exp.SUPERVISED:
                    for held in FAMILIES:
                        keep = tr & (df["family"] != held).to_numpy()
                        m = exp.fit_supervised(name, seed, args.n_jobs, X[keep], y[keep])
                        flags.setdefault(f"{held}|{seed}", np.zeros(len(df), bool))[te] = m.predict(X[te]) == exp.EVENTS.index("Attack")
                else:
                    det = exp.OneClass(name, seed, args.n_jobs).fit(X[tr & clean])
                    thr = np.quantile(det.score(X[va & clean]), 0.95)
                    flags.setdefault(f"any|{seed}", np.zeros(len(df), bool))[te] = det.score(X[te]) > thr
        pd.DataFrame(flags).to_parquet(path)
        print(name, "hecho", flush=True)


def first_alarm(flag, k):
    """Índice de la ventana que completa la primera racha de k ventanas marcadas, o -1."""
    run = 0
    for i, f in enumerate(flag):
        run = run + 1 if f else 0
        if run == k:
            return i
    return -1


def incidents(df, get, seeds):
    """Una fila por incidente, familia excluida, semilla y k."""
    block = (df["event"] != df.groupby("run")["event"].shift()).groupby(df["run"]).cumsum()
    rows = []
    for held in FAMILIES:
        for seed in seeds:
            flag = get(held, seed)
            for (run, b), idx in df.groupby([df["run"], block], sort=False).indices.items():
                event, fam = df["event"].iat[idx[0]], df["family"].iat[idx[0]]
                if event == "Attack" and fam != held:
                    continue
                f = flag[idx]
                for k in K:
                    i = first_alarm(f, k)
                    rows.append({"heldout": held, "seed": seed, "run": run, "event": event, "k": k, "alarm": i >= 0,
                                 "delay_s": (i + 1) * 0.1 if i >= 0 else np.nan, "windows": len(idx)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carpeta de 14_tud_network.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=list(NAMES)[:12])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--latex", help="escribe tud_incidents.csv y t_tud_incidents.tex a partir de lo calculado")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(args.data) / "meta.json").read_text())
    df = pd.read_parquet(Path(args.data) / "data.parquet").sort_values(["run", "t_start"], kind="stable").reset_index(drop=True)
    if not args.latex:
        return compute(load_module("tud", "11_tud_experiments.py").exp, df, meta["features"] + meta["net_features"], args)

    flags = {m: pd.read_parquet(out / f"flags_{m}.parquet") for m in list(NAMES)[:12]}
    rule = load_module("rules", "13_tud_rules.py").protection_without_fault(df).to_numpy()

    def getter(m):
        if m == "rule":
            return lambda h, s: rule
        parts = [flags[p] for p in m.split("+")]
        return lambda h, s: np.logical_or.reduce([p[f"{h}|{s}" if f"{h}|{s}" in p else f"any|{s}"].to_numpy() for p in parts])

    res = pd.concat([incidents(df, getter(m), args.seeds).assign(model=m) for m in NAMES])
    dst = Path(args.latex)
    dst.mkdir(parents=True, exist_ok=True)
    att, free = res[res["event"] == "Attack"], res[res["event"] != "Attack"]
    keys = ["model", "k"]
    t = att.pivot_table(index=keys, columns="heldout", values="alarm", aggfunc="mean")[FAMILIES]
    t = t.join(att.pivot_table(index=keys, columns="heldout", values="delay_s", aggfunc="median").add_prefix("delay_"))
    t = t.join(free.pivot_table(index=keys, columns="event", values="alarm", aggfunc="mean").add_prefix("alarm_"))
    t.to_csv(dst / "tud_incidents.csv")
    n = res[(res["model"] == "rule") & (res["seed"] == args.seeds[0]) & (res["k"] == 1)]
    print(n.groupby(["heldout", "event"]).agg(incidentes=("run", "size"), minutos=("windows", lambda w: w.sum() / 600)).round(1).to_string())
    print(t.round(2).to_string())

    lines = [r"\begin{tabular}{lcccccccccc}", r"\toprule",
             r" & \multicolumn{4}{c}{\textbf{Attacks detected (1~s)}} & \multicolumn{4}{c}{\textbf{Faults with a false alarm}} & \multicolumn{2}{c}{\textbf{Normal intervals}} \\",
             r"\textbf{Detector} & \textbf{GOOSE} & \textbf{Res. exh.} & \textbf{SV} & \textbf{Recon.} & \textbf{0.1~s} & \textbf{0.5~s} & \textbf{1~s} & \textbf{2~s} & \textbf{1~s} & \textbf{2~s} \\",
             r"\midrule"]
    for m in NAMES:
        cells = [t.loc[(m, 10), f] for f in FAMILIES] + [t.loc[(m, k), "alarm_Natural"] for k in K[:4]]
        cells += [t.loc[(m, k), "alarm_Normal"] for k in K[2:4]]
        lines.append(" & ".join([NAMES[m]] + [f"{c:.2f}" for c in cells]) + r" \\")
        if m in ("xgb", "autoencoder", "lgbm+mahalanobis"):
            lines.append(r"\midrule")
    (dst / "t_tud_incidents.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")


if __name__ == "__main__":
    main()
