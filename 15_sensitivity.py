#!/usr/bin/env python3
"""Dos controles del protocolo del artículo 2.

  size  ¿Se debe la caída de la partición aleatoria a la partición por conjuntos (o ejecuciones) a que esta
        entrena con menos filas? Repite la partición aleatoria con tantas filas de entrenamiento como usa,
        de media, la partición por conjuntos. El test es el mismo que el de la partición aleatoria.
  runs  Solo TU Delft. En LOFO se quitan las ventanas etiquetadas con la familia no vista, pero no las
        ventanas de esas mismas ejecuciones anteriores al ataque. Aquí se quitan de entrenamiento y de
        validación TODAS las ejecuciones de los escenarios de esa familia, también para los detectores
        de una clase, que por eso se entrenan una vez por familia.
  windows  El LOFO del artículo (solo se quitan las ventanas de ataque), con el mismo código que runs para
        comparar los dos en los mismos folds. Los dos guardan pre_attack_fpr: alarmas en las ventanas de
        test de esos escenarios anteriores al ataque.

    python 15_sensitivity.py --bank msu --check size --data $PROC      --out results/sensitivity
    python 15_sensitivity.py --bank tud --check size --data $TUD_PROC  --out results/sensitivity --features pmu
    python 15_sensitivity.py --bank tud --check runs --data $TUD_PROC  --out results/sensitivity --features all
    python 15_sensitivity.py --bank tud --check windows --data $TUD_PROC --out results/sensitivity --features all
    python 15_sensitivity.py --latex tablas --out results/sensitivity --msu results --tud results_tud

Escribe <out>/<bank>_<check>_<features>.jsonl. Se puede relanzar: salta lo hecho. Resumen: --summary.
Tablas del artículo: --latex.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
# Primera carpeta de Scenarios/ en el dataset de TU Delft -> familia
SCENARIO_FAMILY = {"GOOSE Injection": "goose_injection", "Resource Exhaustion": "resource_exhaustion",
                   "SV Injection": "sv_injection", "Reconnaissance": "reconnaissance"}


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def done_keys(path):
    if not path.exists():
        return set()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {(r["model"], r["seed"], r["scheme"], r["heldout"]) for r in rows}


def run_size(exp, df, feats, args, write, done):
    y = df["event"].map({e: i for i, e in enumerate(exp.EVENTS)}).to_numpy()
    X = df[feats].to_numpy(np.float32)
    n = int(round(np.mean([df["set_id"].isin(exp.set_splits(k)[0]).sum() for k in range(len(exp.FOLDS))])))
    for seed in args.seeds:
        tr, te = train_test_split(np.arange(len(df)), test_size=0.3, stratify=df["scenario"], random_state=seed)
        tr, _ = train_test_split(tr, train_size=n, stratify=y[tr], random_state=seed)
        for name in args.models or exp.SUPERVISED:
            if name not in exp.SUPERVISED or (name, seed, "random_matched", "none") in done:
                continue
            pred = exp.fit_supervised(name, seed, args.n_jobs, X[tr], y[tr]).predict(X[te])
            write({"model": name, "seed": seed, "scheme": "random_matched", "heldout": "none", "n_train": n,
                   "f1_macro": float(f1_score(y[te], pred, average="macro"))})


def run_runs(exp, df, feats, args, write, done):
    y = df["event"].map({e: i for i, e in enumerate(exp.EVENTS)}).to_numpy()
    X = df[feats].to_numpy(np.float32)
    clean = (df["event"] != "Attack").to_numpy()
    of_family = df["scenario"].str.split("/").str[0].map(SCENARIO_FAMILY).fillna("none").to_numpy()
    missing = set(exp.FAMILIES) - set(of_family)
    if missing:
        raise SystemExit(f"Escenarios sin familia reconocida: faltan {missing}")
    for seed in args.seeds:
        for fold in range(len(exp.FOLDS)):
            tr_s, va_s, te_s = exp.set_splits(fold)
            tr, va, te = (df["set_id"].isin(s).to_numpy() for s in (tr_s, va_s, te_s))
            test = df[te]
            for held in exp.FAMILIES:
                if not (test["family"] == held).any():
                    continue
                keep = of_family != held if args.check == "runs" else (df["family"] != held).to_numpy()
                pre = (of_family[te] == held) & clean[te]
                for name in args.models or exp.SUPERVISED + exp.ONECLASS:
                    if (name, seed, f"fold{fold}", held) in done:
                        continue
                    if name in exp.SUPERVISED:
                        m = exp.fit_supervised(name, seed, args.n_jobs, X[tr & keep], y[tr & keep])
                        flag = m.predict(X[te]) == exp.EVENTS.index("Attack")
                    else:
                        det = exp.OneClass(name, seed, args.n_jobs).fit(X[tr & keep & clean])
                        thr = np.quantile(det.score(X[va & keep & clean]), 0.95)
                        flag = det.score(X[te]) > thr
                    rep = exp.detection_report(flag, test)
                    write({"model": name, "seed": seed, "scheme": f"fold{fold}", "heldout": held,
                           "kind": "supervised" if name in exp.SUPERVISED else "one-class",
                           "heldout_detection": rep["detection_per_family"][held],
                           "fpr_natural": rep["fpr_natural"], "fpr_normal": rep["fpr_normal"],
                           "pre_attack_fpr": float(np.mean(flag[pre])) if pre.any() else None,
                           "pre_attack_windows": int(pre.sum()),
                           "removed_train_windows": int((tr & ~keep & clean).sum())})


NAMES = {"logreg": "LogReg", "mlp": "MLP", "rf": "RF", "extratrees": "ExtraTrees", "lgbm": "LightGBM", "xgb": "XGBoost",
         "pca": "PCA", "mahalanobis": "Mahalanobis", "iforest": "IForest", "lof": "LOF", "ocsvm": "OC-SVM",
         "autoencoder": "Autoencoder"}


def latex(args):
    """t_control_size.tex y t_control_runs.tex, a partir de los controles y de los resultados del artículo."""
    out, src = Path(args.latex), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def read(path):
        return pd.read_json(path, lines=True)

    size = {}
    for bank, feats, path in (("msu", "all", Path(args.msu) / "split_all.jsonl"),
                              ("tud", "pmu", Path(args.tud) / "tud_split_pmu.jsonl")):
        d = read(path)
        is_random = d["scheme"] == "random"
        size[bank, "random"] = d[is_random].groupby("model")["f1_macro"].mean()
        size[bank, "matched"] = read(src / f"{bank}_size_{feats}.jsonl").groupby("model")["f1_macro"].mean()
        size[bank, "group"] = d[~is_random].groupby("model")["f1_macro"].mean()
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{\textbf{MSU/ORNL}} & \multicolumn{3}{c}{\textbf{TU Delft (physical)}} \\",
             r"\textbf{Model} & \textbf{Random} & \textbf{Same size} & \textbf{By set} & \textbf{Random} & \textbf{Same size} & \textbf{By run} \\",
             r"\midrule"]
    for m in list(NAMES)[:6]:
        lines.append(" & ".join([NAMES[m]] + [f"{v[m]:.3f}" for v in size.values()]) + r" \\")
    (out / "t_control_size.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")

    fams = ["goose_injection", "resource_exhaustion", "sv_injection", "reconnaissance"]
    w, r = (read(src / f"tud_{c}_allnet.jsonl") for c in ("windows", "runs"))
    lines = [r"\begin{tabular}{lcccccccccc}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{t}}}}}" for t in
                               ("GOOSE", "Res. exh.", "SV", "Recon.", "FPR natural")) + r" \\",
             r"\textbf{Detector}" + r" & \textbf{W} & \textbf{R}" * 5 + r" \\", r"\midrule"]
    for m in NAMES:
        a, b = w[w["model"] == m], r[r["model"] == m]
        cells = [f"{d.loc[d['heldout'] == f, 'heldout_detection'].mean():.2f}" for f in fams for d in (a, b)]
        cells += [f"{d.groupby('heldout')['fpr_natural'].mean().mean():.2f}" for d in (a, b)]
        lines.append(" & ".join([NAMES[m]] + cells) + r" \\")
        if m == "xgb":
            lines.append(r"\midrule")
    (out / "t_control_runs.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    print(f"tablas en {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", choices=["msu", "tud"])
    ap.add_argument("--check", choices=["size", "runs", "windows"])
    ap.add_argument("--data")
    ap.add_argument("--features", default="all", choices=["all", "pmu", "net", "allnet"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--summary", action="store_true", help="solo imprime las medias de lo ya calculado")
    ap.add_argument("--latex", help="solo escribe las tablas del artículo en esta carpeta")
    ap.add_argument("--msu", help="con --latex: carpeta con split_all.jsonl")
    ap.add_argument("--tud", help="con --latex: carpeta con tud_split_pmu.jsonl")
    args = ap.parse_args()
    if args.latex:
        return latex(args)
    if not (args.bank and args.check and (args.data or args.summary)):
        ap.error("faltan --bank, --check o --data")
    if args.check != "size" and args.bank != "tud":
        raise SystemExit("--check runs y windows solo tienen sentido con --bank tud")
    exp = load_module("exp", "03_experiments.py") if args.bank == "msu" else load_module("tud", "11_tud_experiments.py").exp

    path = Path(args.out) / f"{args.bank}_{args.check}_{args.features}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not args.summary:
        df = pd.read_parquet(Path(args.data) / "data.parquet")
        meta = json.loads((Path(args.data) / "meta.json").read_text())
        net = meta.get("net_features", [])
        feats = {"all": meta["features"], "pmu": meta["pmu_features"], "net": net, "allnet": meta["features"] + net}[args.features]
        if args.features in ("net", "allnet") and not net:
            raise SystemExit("--features net/allnet necesita la salida de 14_tud_network.py")

        def write(row):
            with path.open("a") as f:
                f.write(json.dumps({"bank": args.bank, "check": args.check, "features": args.features, **row}) + "\n")

        (run_size if args.check == "size" else run_runs)(exp, df, feats, args, write, done_keys(path))

    r = pd.read_json(path, lines=True)
    if args.check == "size":
        print(r.groupby("model")[["n_train", "f1_macro"]].mean().round(3).to_string())
    else:
        print(r.pivot_table(index=["kind", "model"], columns="heldout",
                            values=["heldout_detection", "pre_attack_fpr", "fpr_natural", "fpr_normal"]).round(2).to_string())


if __name__ == "__main__":
    main()
