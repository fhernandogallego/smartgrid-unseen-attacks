#!/usr/bin/env python3
"""¿Aporta algo el híbrido supervisado + Mahalanobis con las mismas falsas alarmas? (MSU/ORNL)

    python 16_matched_fpr.py --data DATA_DIR/processed/msu_power --out results/matched_fpr.json

Con el protocolo LOFO de 03_experiments.py, compara el híbrido con sus dos partes por separado cuando el umbral
de cada parte se baja hasta marcar la misma fracción de eventos naturales que el híbrido. Ese umbral se fija con
los eventos naturales de test, lo que favorece a los detectores por separado y no al híbrido: es una
comparación, no un detector que se pueda desplegar.
"""
import argparse
import json
import runpy
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="X does not have valid feature names")
exp = runpy.run_path(str(Path(__file__).with_name("03_experiments.py")))
ATTACK = exp["EVENTS"].index("Attack")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carpeta con data.parquet y meta.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["rf", "lgbm"])
    ap.add_argument("--families", nargs="+", default=list(exp["FAMILIES"]))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    df = pd.read_parquet(Path(args.data) / "data.parquet")
    feats = json.loads((Path(args.data) / "meta.json").read_text())["features"]
    X = df[feats].to_numpy(np.float32)
    y = df["event"].map({e: i for i, e in enumerate(exp["EVENTS"])}).to_numpy()
    event, family = df["event"].to_numpy(), df["family"].to_numpy()
    free = event != "Attack"
    rows = []
    for seed in args.seeds:
        for fold in range(len(exp["FOLDS"])):
            tr, va, te = (df["set_id"].isin(s).to_numpy() for s in exp["set_splits"](fold))
            det = exp["OneClass"]("mahalanobis", seed, args.n_jobs).fit(X[tr & free])
            score = det.score(X[te])
            flag_oc = score > np.quantile(det.score(X[va & free]), 1 - args.fpr)
            natural, normal = event[te] == "Natural", event[te] == "Normal"
            for held in args.families:
                unseen = family[te] == held
                keep = tr & (family != held)
                for name in args.models:
                    m = exp["fit_supervised"](name, seed, args.n_jobs, X[keep], y[keep])
                    proba = m.predict_proba(X[te])[:, ATTACK]
                    flag = m.predict(X[te]) == ATTACK
                    hybrid = flag | flag_oc
                    q = 1 - hybrid[natural].mean()
                    flags = {"supervised": flag, "mahalanobis": flag_oc, "hybrid": hybrid,
                             "supervised_matched": proba > np.quantile(proba[natural], q),
                             "mahalanobis_matched": score > np.quantile(score[natural], q)}
                    for detector, f in flags.items():
                        rows.append({"seed": seed, "fold": fold, "heldout": held, "model": name, "detector": detector,
                                     "detection": float(f[unseen].mean()), "fpr_natural": float(f[natural].mean()),
                                     "fpr_normal": float(f[normal].mean())})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))
    t = pd.DataFrame(rows).groupby(["heldout", "model", "detector"], sort=False)[["detection", "fpr_natural", "fpr_normal"]].mean()
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
