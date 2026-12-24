#!/usr/bin/env python3
"""¿Separan los detectores cada familia de ataque de los eventos naturales?

    python 08_auroc_natural.py --results results_v3/lofo_all.jsonl --out results_v3

Supervisados: AUROC de la familia NO vista en entrenamiento (probabilidad de la clase Attack).
Una clase: AUROC de cada familia (ninguna se ha visto). En los dos casos frente a tres negativos:
todas las filas sin ataque (como en el artículo), solo eventos naturales y solo operación normal.
Media ± desviación sobre 3 semillas × 3 folds. Escribe auroc_natural.csv y t_auroc_natural.tex.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

FAMILIES = ["data_injection", "command_injection", "relay_setting_change"]
SHORT = {"data_injection": "DI", "command_injection": "CmdI", "relay_setting_change": "RS"}
NAMES = {"logreg": "LogReg", "mlp": "MLP", "rf": "RF", "extratrees": "ExtraTrees", "lgbm": "LightGBM",
         "xgb": "XGBoost", "pca": "PCA", "mahalanobis": "Mahalanobis", "iforest": "IForest", "lof": "LOF",
         "ocsvm": "OC-SVM", "autoencoder": "Autoencoder"}
NEG = {"all": "auroc_per_family", "natural": "auroc_vs_natural_per_family", "normal": "auroc_vs_normal_per_family"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.results) if line.strip()]
    long = []
    for r in rows:
        if "+" in r["model"] or "auroc_vs_natural_per_family" not in r:
            continue
        kind = "one-class" if r["heldout"] == "all_unseen" else "supervised"
        fams = FAMILIES if kind == "one-class" else [r["heldout"]]
        for f in fams:
            for neg, key in NEG.items():
                if f in r.get(key, {}):
                    long.append({"kind": kind, "model": r["model"], "family": f, "negatives": neg,
                                 "auroc": r[key][f], "seed": r["seed"], "fold": r["scheme"]})
    df = pd.DataFrame(long)
    if df.empty:
        raise SystemExit("No hay AUROC frente a eventos naturales: ¿se lanzó 03_experiments.py actualizado?")
    t = df.groupby(["kind", "model", "family", "negatives"])["auroc"].agg(["mean", "std", "count"]).reset_index()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "auroc_natural.csv", index=False)

    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"\textbf{Detector} & \textbf{Unseen family} & \textbf{vs.\ all attack-free} & \textbf{vs.\ natural events} & \textbf{vs.\ normal operation} \\",
             r"\midrule"]
    for kind in ("supervised", "one-class"):
        lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{'Supervised (family left out)' if kind == 'supervised' else 'One-class (no attack seen)'}}}}} \\")
        for model in [m for m in NAMES if m in set(t.loc[t["kind"] == kind, "model"])]:
            for f in FAMILIES:
                cell = []
                for neg in NEG:
                    r = t[(t["kind"] == kind) & (t["model"] == model) & (t["family"] == f) & (t["negatives"] == neg)]
                    cell.append("--" if r.empty else f"{r['mean'].iloc[0]:.2f} $\\pm$ {r['std'].iloc[0]:.2f}")
                lines.append(f"{NAMES[model]} & {SHORT[f]} & " + " & ".join(cell) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (out / "t_auroc_natural.tex").write_text("\n".join(lines) + "\n")

    # Versión compacta para el manuscrito: una fila por detector, medias frente a naturales y normales
    lines = [r"\begin{tabular}{l" + "cc" * len(FAMILIES) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{SHORT[f]}}}}}" for f in FAMILIES) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(FAMILIES))),
             r"\textbf{Detector}" + r" & \textbf{Natural} & \textbf{Normal}" * len(FAMILIES) + r" \\"]
    for kind in ("supervised", "one-class"):
        title = "Supervised (family left out)" if kind == "supervised" else "One-class (no attack seen)"
        lines += [r"\midrule", rf"\multicolumn{{{1 + 2 * len(FAMILIES)}}}{{l}}{{\emph{{{title}}}}} \\"]
        for model in [m for m in NAMES if m in set(t.loc[t["kind"] == kind, "model"])]:
            cell = []
            for f in FAMILIES:
                for neg in ("natural", "normal"):
                    r = t[(t["kind"] == kind) & (t["model"] == model) & (t["family"] == f) & (t["negatives"] == neg)]
                    cell.append("--" if r.empty else f"{r['mean'].iloc[0]:.2f}")
            lines.append(f"{NAMES[model]} & " + " & ".join(cell) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "t_auroc_natural_compact.tex").write_text("\n".join(lines) + "\n")

    wide = t.pivot_table(index=["kind", "model", "family"], columns="negatives", values="mean").round(3)
    print(wide[["all", "natural", "normal"]].to_string())
    print(f"\nescrito {out / 'auroc_natural.csv'} y {out / 't_auroc_natural.tex'}")


if __name__ == "__main__":
    main()
