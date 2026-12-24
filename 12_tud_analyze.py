#!/usr/bin/env python3
"""Tablas del segundo banco de pruebas (TU Delft) a partir de los .jsonl de 11_tud_experiments.py.

    python 12_tud_analyze.py --results results_v3 --out analisis/tud

Media ± desviación sobre semillas × folds. Escribe CSV y tablas LaTeX:
  t_tud_split.tex  F1 macro con partición aleatoria por ventanas frente a partición por ejecuciones;
  t_tud_lofo.tex   detección de la familia no vista y falsos positivos (natural / normal), por modelo;
  tud_fault.csv    detección de cada familia durante una falta y fuera de ella (una clase y supervisados);
  tud_lofo.csv     lo mismo sin redondear, con los falsos positivos de cada familia excluida por separado
                   (en t_tud_lofo.tex se promedian) y n = evaluaciones en las que la familia está en el test;
  tud_auroc.csv    AUROC de la familia no vista frente a eventos naturales y frente a operación normal.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FAMILIES = ["goose_injection", "resource_exhaustion", "sv_injection", "reconnaissance"]
SHORT = {"goose_injection": "GOOSE", "resource_exhaustion": "Res. exh.", "sv_injection": "SV",
         "reconnaissance": "Recon."}
NAMES = {"logreg": "LogReg", "mlp": "MLP", "rf": "RF", "extratrees": "ExtraTrees", "lgbm": "LightGBM",
         "xgb": "XGBoost", "pca": "PCA", "mahalanobis": "Mahalanobis", "iforest": "IForest", "lof": "LOF",
         "ocsvm": "OC-SVM", "autoencoder": "Autoencoder"}
FEATS = {"pmu": "Physical", "all": "Physical + host"}
FEATS_NET = {"net": "Network", "allnet": "Physical + host + network"}   # 14_tud_network.py


def load(results, exp):
    rows = []
    for f in list(FEATS) + list(FEATS_NET):
        p = Path(results) / f"tud_{exp}_{f}.jsonl"
        if p.exists():
            rows += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)


def exp_sup(lt):
    """Modelos supervisados sin híbridos."""
    return {m for m in lt.loc[lt["kind"] == "supervised", "model"] if "+" not in m}


def ms(x):
    """Media ± desviación típica muestral (ddof=1), como en 04_analyze.py y en los CSV."""
    x = pd.Series(x).dropna()
    return "--" if x.empty else f"{x.mean():.2f} $\\pm$ {x.std():.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- partición aleatoria frente a partición por ejecuciones
    sp = load(args.results, "split")
    if not sp.empty:
        sp["protocol"] = np.where(sp["scheme"] == "random", "random", "by_run")
        sp = sp[sp["features"].isin(FEATS)]
        t = sp.groupby(["features", "model", "protocol"])["f1_macro"].agg(["mean", "std", "count"]).reset_index()
        t.to_csv(out / "tud_split.csv", index=False)
        lines = [r"\begin{tabular}{lcccc}", r"\toprule",
                 r" & \multicolumn{2}{c}{\textbf{Physical}} & \multicolumn{2}{c}{\textbf{Physical + host}} \\",
                 r"\textbf{Model} & \textbf{Random} & \textbf{By run} & \textbf{Random} & \textbf{By run} \\",
                 r"\midrule"]
        for m in [m for m in NAMES if m in set(sp["model"])]:
            cells = []
            for f in FEATS:
                for p in ("random", "by_run"):
                    cells.append(ms(sp.loc[(sp["features"] == f) & (sp["model"] == m) & (sp["protocol"] == p), "f1_macro"]))
            lines.append(f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (out / "t_tud_split.tex").write_text("\n".join(lines) + "\n")
        print(t.pivot_table(index="model", columns=["features", "protocol"], values="mean").round(3).to_string())

    # ---- LOFO
    lo = load(args.results, "lofo")
    if lo.empty:
        return
    sup = lo[lo["heldout"] != "all_unseen"].copy()
    one = lo[lo["heldout"] == "all_unseen"].copy()

    rows = []
    for (f, m, held), g in sup.groupby(["features", "model", "heldout"]):
        rows.append({"features": f, "model": m, "family": held, "kind": "supervised",
                     "detection": g["heldout_detection"].mean(), "detection_sd": g["heldout_detection"].std(),
                     "fpr_natural": g["fpr_natural"].mean(), "fpr_normal": g["fpr_normal"].mean(), "n": int(g["heldout_detection"].notna().sum())})
    for (f, m), g in one.groupby(["features", "model"]):
        for fam in FAMILIES:
            v = g["detection_per_family"].map(lambda d: d.get(fam, np.nan))
            rows.append({"features": f, "model": m, "family": fam, "kind": "one-class",
                         "detection": v.mean(), "detection_sd": v.std(),
                         "fpr_natural": g["fpr_natural"].mean(), "fpr_normal": g["fpr_normal"].mean(), "n": int(v.notna().sum())})
    lt = pd.DataFrame(rows)
    lt.to_csv(out / "tud_lofo.csv", index=False)

    write_lofo_table(lt, FEATS, out / "t_tud_lofo.tex")
    if set(FEATS_NET) & set(lt["features"]):
        write_lofo_table(lt, FEATS_NET, out / "t_tud_lofo_net.tex")
    _rest(lo, lt, out)


def write_lofo_table(lt, feats, path):
    """Detección de la familia no vista por modelo (filas) y familia (columnas), con FP natural / normal."""
    feats = {f: n for f, n in feats.items() if f in set(lt["features"])}
    ncol = 3 + len(FAMILIES)
    lines = [r"\begin{tabular}{l" + "c" * len(FAMILIES) + "cc}", r"\toprule",
             rf" & \multicolumn{{{len(FAMILIES)}}}{{c}}{{\textbf{{Detection of the unseen family}}}} & "
             r"\multicolumn{2}{c}{\textbf{FPR}} \\",
             r"\textbf{Detector} & " + " & ".join(rf"\textbf{{{SHORT[f]}}}" for f in FAMILIES)
             + r" & \textbf{Natural} & \textbf{Normal} \\"]
    hybrids = ["rf+mahalanobis", "lgbm+mahalanobis"]
    for f in feats:
        lines += [r"\midrule", rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{feats[f]} features}}}} \\", r"\midrule"]
        blocks = (("supervised", [m for m in NAMES if m in exp_sup(lt)]),
                  ("one-class", [m for m in NAMES if m in set(lt.loc[lt["kind"] == "one-class", "model"])]),
                  ("supervised", hybrids))
        for b, (kind, models) in enumerate(blocks):
            sub = lt[(lt["features"] == f) & (lt["kind"] == kind)]
            for m in [m for m in models if m in set(sub["model"])]:
                r = sub[sub["model"] == m].set_index("family")
                det = [("--" if fam not in r.index or pd.isna(r.loc[fam, "detection"])
                        else f"{r.loc[fam, 'detection']:.2f}") for fam in FAMILIES]
                name = " + ".join(NAMES[p] for p in m.split("+"))
                lines.append(f"{name} & " + " & ".join(det)
                             + f" & {r['fpr_natural'].mean():.2f} & {r['fpr_normal'].mean():.2f}" + r" \\")
            if b < len(blocks) - 1:
                lines.append(rf"\cmidrule{{1-{ncol}}}")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines) + "\n")


def _rest(lo, lt, out):
    # ---- durante una falta frente a fuera de ella
    fr = []
    for _, r in lo[~lo["model"].str.contains(r"\+")].iterrows():
        fams = FAMILIES if r["heldout"] == "all_unseen" else [r["heldout"]]
        for fam in fams:
            for tag in ("during_fault", "no_fault"):
                v = r.get(f"detection_per_family_{tag}", {})
                if isinstance(v, dict) and fam in v:
                    fr.append({"features": r["features"], "model": r["model"],
                               "kind": "one-class" if r["heldout"] == "all_unseen" else "supervised",
                               "family": fam, "when": tag, "detection": v[fam]})
    fr = pd.DataFrame(fr)
    if not fr.empty:
        ft = fr.groupby(["features", "kind", "model", "family", "when"])["detection"].mean().unstack("when").round(3)
        ft.to_csv(out / "tud_fault.csv")
        print("\nDetección de la familia no vista durante una falta y fuera de ella:")
        print(ft.to_string())

    # ---- AUROC frente a eventos naturales y frente a operación normal
    au = []
    for _, r in lo[~lo["model"].str.contains(r"\+")].iterrows():
        fams = FAMILIES if r["heldout"] == "all_unseen" else [r["heldout"]]
        for fam in fams:
            for neg, key in (("all", "auroc_per_family"), ("natural", "auroc_vs_natural_per_family"),
                             ("normal", "auroc_vs_normal_per_family")):
                d = r.get(key, {})
                if isinstance(d, dict) and fam in d:
                    au.append({"features": r["features"], "model": r["model"], "family": fam,
                               "kind": "one-class" if r["heldout"] == "all_unseen" else "supervised",
                               "negatives": neg, "auroc": d[fam]})
    au = pd.DataFrame(au)
    if not au.empty:
        at = au.groupby(["features", "kind", "model", "family", "negatives"])["auroc"].mean().unstack("negatives").round(3)
        at.to_csv(out / "tud_auroc.csv")

    print("\nLOFO (detección de la familia no vista):")
    print(lt.pivot_table(index=["features", "kind", "model"], columns="family", values="detection").round(2).to_string())
    print(f"\nescrito en {out}")


if __name__ == "__main__":
    main()
