#!/usr/bin/env python3
"""Tablas del artículo 2 a partir de los .jsonl de 03_experiments.py.

    python 04_analyze.py --results results_v2 --out analisis --latex manuscrito/tablas

Escribe analisis/tablas.md (media ± desviación sobre semillas y folds) y los CSV de cada tabla.
Rangos descriptivos de medias por fold. Los entrenamientos se solapan.


"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# Solo los .jsonl de MSU/ORNL: run.sh guarda los de TU Delft (tud_*.jsonl) en la misma carpeta
RESULT_FILES = [f"{exp}_{feats}.jsonl" for exp in ("split", "lofo") for feats in ("all", "pmu")]
FAMILIES = ["data_injection", "command_injection", "relay_setting_change"]
SHORT = {"data_injection": "DI", "command_injection": "CmdI", "relay_setting_change": "RS"}


def load(results):
    rows = []
    for f in [Path(results) / name for name in RESULT_FILES]:
        if not f.exists():
            continue
        with open(f) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    if not rows:
        raise SystemExit(f"No hay resultados de MSU/ORNL en {results} ({', '.join(RESULT_FILES)})")
    df = pd.DataFrame(rows)
    for fam in FAMILIES:
        df[f"det_{SHORT[fam]}"] = df["detection_per_family"].map(lambda d, fam=fam: d.get(fam) if isinstance(d, dict) else None)
        if "auroc_per_family" in df:
            df[f"auc_{SHORT[fam]}"] = df["auroc_per_family"].map(
                lambda d, fam=fam: d.get(fam) if isinstance(d, dict) else None)
    return df


def ms(g, cols, digits=3):
    """media ± desviación, como texto, para cada columna."""
    m, s = g[cols].mean(), g[cols].std()
    out = pd.DataFrame(index=m.index)
    for c in cols:
        out[c] = [f"{a:.{digits}f} ± {b:.{digits}f}" if pd.notna(a) else "—"
                  for a, b in zip(m[c], s[c].fillna(0))]
    return out


def fold_range(df, value, by="scheme"):
    """Media y extremos de las medias por fold."""
    x = df.groupby(by)[value].mean().to_numpy(dtype=float)
    if len(x) != 3 or not np.isfinite(x).all():
        raise ValueError("Se necesitan los tres folds MSU completos")
    return x.mean(), x.min(), x.max()


def fmt_range(m, lo, hi):
    sg = lambda v: f"{v:.3f}" if abs(v)>=0.0005 else (r"$-0^{*}$" if v<0 else "0.000")
    return f"{sg(m)} [{sg(lo)}, {sg(hi)}]"


def md(df):
    return df.to_markdown() if hasattr(df, "to_markdown") else df.to_string()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="analisis")
    ap.add_argument("--latex", help="carpeta donde escribir las tablas LaTeX del manuscrito")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(args.results)
    parts = []

    # T1. Partición aleatoria frente a partición por conjuntos (fuga entre escenarios)
    sp = df[df["exp"] == "split"].copy()
    sp["particion"] = sp["scheme"].where(sp["scheme"] == "random", "por_conjunto")
    t1 = sp.pivot_table(index="model", columns=["features", "particion"], values="f1_macro",
                        aggfunc=["mean", "std"])
    t1_txt = pd.DataFrame(index=t1.index)
    for feats in sorted(sp["features"].unique()):
        for part in ["random", "por_conjunto"]:
            t1_txt[f"{feats}/{part}"] = [f"{a:.3f} ± {b:.3f}" for a, b in
                                         zip(t1[("mean", feats, part)], t1[("std", feats, part)])]
    t1.to_csv(out / "t1_split.csv")
    parts.append("## T1. F1 macro (Normal/Natural/Attack): partición aleatoria frente a por conjuntos\n\n" + md(t1_txt))

    # T2. Supervisados con una familia sin ver: detección de la familia nueva y falsas alarmas
    lo = df[df["exp"] == "lofo"]
    sup = lo[(lo["heldout"].isin(FAMILIES)) & (~lo["model"].str.contains(r"\+"))]
    for feats in sorted(sup["features"].unique()):
        s = sup[sup["features"] == feats]
        g = s.groupby(["model", "heldout"])
        t2 = ms(g, ["heldout_detection", "fpr_natural", "fpr_normal"])
        t2.to_csv(out / f"t2_lofo_supervised_{feats}.csv")
        parts.append(f"## T2 ({feats}). Supervisados: detección de la familia NO vista y falsas alarmas\n\n" + md(t2))

    # T2b. Falsas alarmas por familia excluida (en T2 y en la tabla LaTeX se promedian las tres)
    fp = sup.groupby(["features", "model", "heldout"])[["heldout_detection", "fpr_natural", "fpr_normal"]].mean()
    fp.round(4).to_csv(out / "t2b_fpr_by_heldout.csv")

    # T3. Detectores de una clase (sin ver ataques), umbral al 5 % de FPR en validación
    oc = lo[lo["heldout"] == "all_unseen"]
    for feats in sorted(oc["features"].unique()):
        o = oc[oc["features"] == feats]
        cols = [f"det_{s}" for s in SHORT.values()] + [f"auc_{s}" for s in SHORT.values()] + ["fpr_natural", "fpr_normal",
                "latency_single_us", "size_kb"]
        t3 = ms(o.groupby("model"), cols)
        t3.to_csv(out / f"t3_oneclass_{feats}.csv")
        parts.append(f"## T3 ({feats}). Detectores de una clase: detección por familia, AUROC y falsas alarmas\n\n" + md(t3))

    # T4. Híbridos supervisado OR una clase, frente al supervisado solo
    hy = lo[lo["heldout"].isin(FAMILIES)]
    for feats in sorted(hy["features"].unique()):
        h = hy[hy["features"] == feats]
        base = h["model"].str.split("+").str[0]
        h = h[base.isin(["rf", "lgbm"])]
        t4 = ms(h.groupby(["heldout", "model"]), ["heldout_detection", "fpr_natural", "fpr_normal"])
        t4.to_csv(out / f"t4_hybrid_{feats}.csv")
        parts.append(f"## T4 ({feats}). Híbridos (supervisado OR una clase) con la familia sin ver\n\n" + md(t4))

    # T5. Coste de los supervisados (todas las familias y folds juntos)
    c = sup.groupby(["features", "model"])[["fit_seconds", "latency_single_us", "size_kb"]].mean().round(1)
    fit_time = load_fit_time(args.results)
    if fit_time:
        c["fit_seconds_07"] = [round(fit_time.get(m, float("nan")), 1) for _, m in c.index]
    c.to_csv(out / "t5_cost.csv")
    parts.append("## T5. Coste medio de los supervisados\n\n"
                 + ("fit_seconds_07: tiempo de entrenamiento repetido con 07_fit_time.py (el que va a la "
                    "tabla LaTeX).\n\n" if fit_time else "") + md(c))

    n = df.groupby(["exp", "features"]).size().rename("filas")
    parts.insert(0, "# Artículo 2: tablas de resultados\n\nEjecuciones leídas:\n\n" + md(n.to_frame()))
    (out / "tablas.md").write_text("\n\n".join(parts) + "\n")
    print(f"escrito {out / 'tablas.md'}")

    if args.latex:
        write_latex(df, Path(args.latex), fit_time)
        if fit_time:
            print("columna Training de t_cost.tex: tiempos de 07_fit_time.py")
        print(f"tablas LaTeX en {args.latex}")


# --------------------------------------------------------------------------- tablas LaTeX
# El manuscrito hace \input{tablas/<nombre>}: al regenerar con resultados nuevos, el texto
# de las tablas se actualiza solo. Formato booktabs (lo carga la clase del manuscrito).

NAME = {"logreg": "LogReg", "rf": "RF", "extratrees": "ExtraTrees", "lgbm": "LightGBM",
        "xgb": "XGBoost", "mlp": "MLP", "pca": "PCA", "mahalanobis": "Mahalanobis",
        "iforest": "IForest", "lof": "LOF", "ocsvm": "OC-SVM", "autoencoder": "Autoencoder"}
SUP_ORDER = ["logreg", "mlp", "rf", "extratrees", "lgbm", "xgb"]
OC_ORDER = ["pca", "mahalanobis", "iforest", "lof", "ocsvm", "autoencoder"]


def pm(s):
    return f"{s.mean():.2f} $\\pm$ {s.std():.2f}"


def tabular(cols, header, rows):
    lines = ["\\begin{tabular}{" + cols + "}", "\\toprule", header + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def load_fit_time(results, feats="all"):
    """Media de fit_seconds por modelo de 07_fit_time.py (medida repetida con el PC libre), o None."""
    path = Path(results) / f"fit_time_{feats}.json"
    if not path.exists():
        return None
    runs = pd.DataFrame(json.loads(path.read_text())["runs"])
    return runs.groupby("model")["fit_seconds"].mean().to_dict()


def write_latex(df, out, fit_time=None):
    """fit_time: {modelo: segundos} de 07_fit_time.py; si falta, se usan los fit_seconds de los .jsonl."""
    out.mkdir(parents=True, exist_ok=True)
    feats = "all"
    sp = df[(df["exp"] == "split") & (df["features"] == feats)]
    rows = []
    for m in SUP_ORDER:
        r = sp[(sp["model"] == m) & (sp["scheme"] == "random")]["f1_macro"]
        b = sp[(sp["model"] == m) & (sp["scheme"] != "random")]["f1_macro"]
        rows.append([NAME[m], pm(r), pm(b), f"{r.mean() - b.mean():.2f}"])
    (out / "t_split.tex").write_text(tabular(
        "lccc", "\\textbf{Model} & \\textbf{Random split} & \\textbf{Split by set} & \\textbf{Gap}", rows))

    lo = df[(df["exp"] == "lofo") & (df["features"] == feats)]
    sup = lo[lo["model"].isin(SUP_ORDER) & lo["heldout"].isin(FAMILIES)]
    rows = []
    for m in SUP_ORDER:
        s = sup[sup["model"] == m]
        det = [pm(s[s["heldout"] == f]["heldout_detection"]) for f in FAMILIES]
        rows.append([NAME[m], *det, pm(s["fpr_natural"]), pm(s["fpr_normal"])])
    (out / "t_lofo_supervised.tex").write_text(tabular(
        "lccccc", "\\textbf{Model} & \\textbf{DI} & \\textbf{CmdI} & \\textbf{RS} & "
                  "\\textbf{FPR natural} & \\textbf{FPR normal}", rows))

    oc = lo[lo["heldout"] == "all_unseen"]
    rows = []
    for m in OC_ORDER:
        o = oc[oc["model"] == m]
        rows.append([NAME[m], *[pm(o[f"det_{SHORT[f]}"]) for f in FAMILIES],
                     *[f"{o[f'auc_{SHORT[f]}'].mean():.2f}" for f in FAMILIES],
                     pm(o["fpr_natural"])])
    (out / "t_oneclass.tex").write_text(tabular(
        "lccccccc", "& \\multicolumn{3}{c}{\\textbf{Detection at 5\\% target FPR}} & "
                    "\\multicolumn{3}{c}{\\textbf{AUROC}} & \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
                    "\\textbf{Detector} & \\textbf{DI} & \\textbf{CmdI} & \\textbf{RS} & "
                    "\\textbf{DI} & \\textbf{CmdI} & \\textbf{RS} & \\textbf{FPR natural}", rows))

    rows = []
    for base in ["rf", "lgbm"]:
        for oc_name in [None] + OC_ORDER:
            name = base if oc_name is None else f"{base}+{oc_name}"
            h = lo[(lo["model"] == name) & lo["heldout"].isin(FAMILIES)]
            label = NAME[base] if oc_name is None else f"\\quad + {NAME[oc_name]}"
            rows.append([label, *[f"{h[h['heldout'] == f]['heldout_detection'].mean():.2f}" for f in FAMILIES],
                         f"{h['fpr_natural'].mean():.2f}", f"{h['fpr_normal'].mean():.2f}"])
        if base == "rf":
            rows.append(["\\midrule %"])
    body = tabular("lccccc", "\\textbf{Model} & \\textbf{DI} & \\textbf{CmdI} & \\textbf{RS} & "
                             "\\textbf{FPR natural} & \\textbf{FPR normal}", rows)
    (out / "t_hybrid.tex").write_text(body.replace("\\midrule % \\\\", "\\midrule"))

    rows = []
    for m in SUP_ORDER:
        r = []
        for fs in ["all", "pmu"]:
            b = df[(df["exp"] == "split") & (df["features"] == fs) & (df["model"] == m) & (df["scheme"] != "random")]
            h = df[(df["exp"] == "lofo") & (df["features"] == fs) & (df["model"] == m) & df["heldout"].isin(FAMILIES)]
            r += [f"{b['f1_macro'].mean():.3f}", f"{h['heldout_detection'].mean():.3f}"]
        rows.append([NAME[m], *r])
    (out / "t_features.tex").write_text(tabular(
        "lcccc", "& \\multicolumn{2}{c}{\\textbf{All (132)}} & \\multicolumn{2}{c}{\\textbf{PMU only (120)}} \\\\\n"
                 "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
                 "\\textbf{Model} & \\textbf{F1 by set} & \\textbf{Unseen det.} & "
                 "\\textbf{F1 by set} & \\textbf{Unseen det.}", rows))

    rows = []
    for m in SUP_ORDER:
        s = sup[sup["model"] == m]
        fit = fit_time[m] if fit_time else s["fit_seconds"].mean()
        rows.append([NAME[m], "supervised", f"{fit:.1f}",
                     f"{s['latency_single_us'].mean():.0f}", f"{s['size_kb'].mean():,.0f}"])
    for m in OC_ORDER:
        o = oc[oc["model"] == m]
        fit = fit_time[m] if fit_time else o["fit_seconds"].mean()
        rows.append([NAME[m], "one-class", f"{fit:.1f}",
                     f"{o['latency_single_us'].mean():.0f}", f"{o['size_kb'].mean():,.0f}"])
    # Rango de la diferencia detección - FPR natural de los supervisados (afirmación central) y de la
    # ganancia de los híbridos con Mahalanobis en los cambios de ajuste
    s = sup.assign(gap=sup["heldout_detection"] - sup["fpr_natural"])
    lo.loc[lo["heldout"].isin(FAMILIES), [
        "model", "scheme", "seed", "heldout", "heldout_detection", "fpr_natural", "fpr_normal"
    ]].to_csv(out / f"msu_paired_{feats}.csv", index=False)
    gap_rows = []
    for m in SUP_ORDER:
        gap_rows.append([NAME[m], *[fmt_range(*fold_range(s[(s["model"] == m) & (s["heldout"] == f)], "gap")) for f in FAMILIES]])
    (out / "t_gap_ci.tex").write_text(tabular(
        "lccc", "\\textbf{Model} & \\textbf{DI} & \\textbf{CmdI} & \\textbf{RS}", gap_rows))
    lines = []
    for base in ["rf", "lgbm"]:
        key = ["scheme", "seed"]
        a = lo[(lo["model"] == base) & (lo["heldout"] == "relay_setting_change")].set_index(key)
        b = lo[(lo["model"] == f"{base}+mahalanobis") & (lo["heldout"] == "relay_setting_change")].set_index(key)
        d = pd.DataFrame({"det": b["heldout_detection"] - a["heldout_detection"],
                          "fpr": b["fpr_natural"] - a["fpr_natural"]}).reset_index()
        lines.append(f"{base}+mahalanobis, RS: detección {fmt_range(*fold_range(d, 'det'))}, FPR natural {fmt_range(*fold_range(d, 'fpr'))}")
    (out / "hybrid_gain_ci.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    (out / "t_cost.tex").write_text(tabular(
        "llrrr", "\\textbf{Model} & \\textbf{Type} & \\textbf{Training (s)} & "
                 "\\textbf{Latency ($\\upmu$s)} & \\textbf{Size (KiB)}", rows))


if __name__ == "__main__":
    main()
