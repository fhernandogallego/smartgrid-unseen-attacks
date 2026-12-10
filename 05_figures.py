#!/usr/bin/env python3
"""Figuras del artículo 2 (PDF vectorial para LaTeX y PNG a 300 ppp).

    python 05_figures.py --results results_v2 --out analisis/figuras

  fig_split          F1 macro con partición aleatoria frente a partición por conjuntos
  fig_detect_fpr     Familia no vista: detección frente a falsas alarmas sobre eventos naturales
  fig_oneclass_auc   AUROC de los detectores de una clase por familia de ataque
  fig_hybrid         Detección de la familia no vista y falsas alarmas: RF solo frente a RF + una clase

Por defecto usa el conjunto de variables "all" (con "pmu" los resultados son casi iguales).
"""
import argparse
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("analyze", HERE / "04_analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#c8c8c8"
FAMILIES = an.FAMILIES
FAM_NAME = {"data_injection": "Data injection", "command_injection": "Command injection",
            "relay_setting_change": "Relay setting change"}
FAM_COLOR = {"data_injection": BLUE, "command_injection": ORANGE, "relay_setting_change": AQUA}
MODEL_NAME = {"logreg": "LogReg", "rf": "RF", "extratrees": "ExtraTrees", "lgbm": "LightGBM",
              "xgb": "XGBoost", "mlp": "MLP", "pca": "PCA", "mahalanobis": "Mahalanobis",
              "iforest": "IForest", "lof": "LOF", "ocsvm": "OC-SVM", "autoencoder": "Autoencoder"}
MODEL_MARKER = {"logreg": "o", "rf": "s", "extratrees": "D", "lgbm": "^", "xgb": "v", "mlp": "P"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
FULL_W = 6.9


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}")


def fig_split(df, out, feats):
    sp = df[(df["exp"] == "split") & (df["features"] == feats)].copy()
    sp["part"] = np.where(sp["scheme"] == "random", "random", "by_set")
    m = sp.groupby(["model", "part"])["f1_macro"].agg(["mean", "std"]).unstack("part")
    m = m.sort_values(("mean", "random"))
    y = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(FULL_W * 0.55, 2.3))
    for yi, (_, r) in zip(y, m.iterrows()):
        ax.plot([r[("mean", "by_set")], r[("mean", "random")]], [yi, yi], color=MUTED, lw=1.5, zorder=1)
    ax.errorbar(m[("mean", "random")], y, xerr=m[("std", "random")], fmt="o", ms=6, color=ORANGE,
                mec="white", mew=0.8, elinewidth=0.8, label="Random row split", zorder=3)
    ax.errorbar(m[("mean", "by_set")], y, xerr=m[("std", "by_set")], fmt="o", ms=6, color=BLUE,
                mec="white", mew=0.8, elinewidth=0.8, label="Split by scenario set (3 folds)", zorder=3)
    for yi, (_, r) in zip(y, m.iterrows()):
        d = r[("mean", "random")] - r[("mean", "by_set")]
        ax.text(r[("mean", "random")] + r[("std", "random")] + 0.02, yi, f"−{d:.2f}", va="center",
                fontsize=6.5, color=INK2)
    ax.set_yticks(y, [MODEL_NAME[i] for i in m.index])
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel("Macro-F1 (Normal / Natural / Attack), mean ± SD")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, out, "fig_split")


def fig_detect_fpr(df, out, feats):
    lo = df[(df["exp"] == "lofo") & (df["features"] == feats) & df["heldout"].isin(FAMILIES)]
    sup = lo[lo["model"].isin(MODEL_MARKER)]
    m = sup.groupby(["model", "heldout"])[["heldout_detection", "fpr_natural"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(FULL_W * 0.55, 3.0))
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--", zorder=1)
    ax.text(0.80, 0.86, "detection = false alarms", rotation=45, rotation_mode="anchor",
            ha="center", va="bottom", fontsize=6.5, color=INK2, transform_rotates_text=True)
    for _, r in m.iterrows():
        ax.scatter(r["fpr_natural"], r["heldout_detection"], s=30, marker=MODEL_MARKER[r["model"]],
                   color=FAM_COLOR[r["heldout"]], edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("False alarms on natural events")
    ax.set_ylabel("Detection rate of the unseen attack family")
    fam_h = [plt.Line2D([], [], ls="", marker="o", ms=6, color=FAM_COLOR[f], label=FAM_NAME[f]) for f in FAMILIES]
    mod_h = [plt.Line2D([], [], ls="", marker=mk, ms=5, color=INK2, label=MODEL_NAME[mo])
             for mo, mk in MODEL_MARKER.items()]
    leg = ax.legend(handles=fam_h, title="Unseen family", loc="upper left", frameon=False,
                    title_fontsize=7, alignment="left")
    ax.add_artist(leg)
    ax.legend(handles=mod_h, title="Model", loc="lower right", frameon=False, title_fontsize=7,
              alignment="left", ncol=2)
    save(fig, out, "fig_detect_fpr")


def fig_oneclass_auc(df, out, feats):
    oc = df[(df["exp"] == "lofo") & (df["features"] == feats) & (df["heldout"] == "all_unseen")]
    cols = [f"auc_{an.SHORT[f]}" for f in FAMILIES]
    m = oc.groupby("model")[cols].mean()
    m = m.loc[m.mean(axis=1).sort_values(ascending=False).index]
    # Divergente centrada en 0,5 (azar): naranja por debajo, gris en el centro, azul por encima
    cmap = LinearSegmentedColormap.from_list("div", ["#c4501b", "#f3c4a8", "#eeeeee", "#a9c8f0", "#1a5fb4"])
    fig, ax = plt.subplots(figsize=(FULL_W * 0.5, 2.4))
    im = ax.imshow(m.values, cmap=cmap, vmin=0.3, vmax=0.7, aspect="auto")
    ax.set_xticks(range(len(cols)), [FAM_NAME[f] for f in FAMILIES], rotation=15, ha="right")
    ax.set_yticks(range(len(m)), [MODEL_NAME[i] for i in m.index])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v - 0.5) > 0.13 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label("AUROC (0.5 = chance)")
    save(fig, out, "fig_oneclass_auc")


def fig_hybrid(df, out, feats, base="rf"):
    lo = df[(df["exp"] == "lofo") & (df["features"] == feats) & df["heldout"].isin(FAMILIES)]
    lo = lo[lo["model"].str.split("+").str[0] == base]
    m = lo.groupby(["heldout", "model"])[["heldout_detection", "fpr_natural"]].mean()
    variants = [base, f"{base}+mahalanobis", f"{base}+iforest"]
    names = {base: MODEL_NAME[base], f"{base}+mahalanobis": f"{MODEL_NAME[base]} + Mahalanobis",
             f"{base}+iforest": f"{MODEL_NAME[base]} + IForest"}
    colors = {base: MUTED, f"{base}+mahalanobis": BLUE, f"{base}+iforest": ORANGE}
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.9), sharey=True)
    y = np.arange(len(FAMILIES))[::-1]
    off = {v: d for v, d in zip(variants, (0.22, 0, -0.22))}
    for ax, metric, title in zip(axes, ["heldout_detection", "fpr_natural"],
                                 ["Unseen-family detection (higher is better)",
                                  "False alarms on natural events (lower is better)"]):
        for v in variants:
            vals = [m.loc[(f, v), metric] for f in FAMILIES]
            ax.barh(y + off[v], vals, height=0.2, color=colors[v], label=names[v])
            for yi, val in zip(y, vals):
                ax.text(val + 0.01, yi + off[v], f"{val:.2f}", va="center", fontsize=6, color=INK2)
        ax.set_xlim(0, 1)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [FAM_NAME[f] for f in FAMILIES])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.55, 0.98), ncol=3, frameon=False)
    fig.subplots_adjust(wspace=0.22)
    save(fig, out, "fig_hybrid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="analisis/figuras")
    ap.add_argument("--features", default="all", choices=["all", "pmu"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = an.load(args.results)
    print(f"figuras en {out}:")
    fig_split(df, out, args.features)
    fig_detect_fpr(df, out, args.features)
    fig_oneclass_auc(df, out, args.features)
    fig_hybrid(df, out, args.features)


if __name__ == "__main__":
    main()
