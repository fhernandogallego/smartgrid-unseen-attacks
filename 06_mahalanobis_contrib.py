"""Por qué el detector de Mahalanobis detecta los cambios de ajuste de relés (RS) y los demás no.

Hipótesis del artículo (sección 4.3): desactivar la función de un relé cambia la relación conjunta
entre las medidas de las cuatro PMU aunque cada medida siga en su rango habitual. Si es así:
  1. la distancia completa (con correlaciones) separa RS mucho mejor que la distancia diagonal
     (cada variable por separado, sin correlaciones);
  2. en las filas RS la distancia completa crece mucho más que la diagonal: el cociente
     completa/diagonal de RS es claramente mayor que el de la operación normal y los eventos naturales;
  3. muchas filas RS detectadas tienen todas sus variables dentro de ±3 desviaciones típicas.

Usa el mismo preprocesado, folds y umbral (percentil 95 en validación sin ataques) que 03_experiments.py.

    python 06_mahalanobis_contrib.py --data $DATA_DIR/processed/msu_power --features all --out results_v2
"""
import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("exp", HERE / "03_experiments.py")
exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp)

WITHIN_SD = 3.0


def feature_group(name):
    """(dispositivo, tipo de medida) a partir del nombre de la columna."""
    if name.endswith("_is_inf"):
        return name.split("-")[0], "impedance"
    m = re.match(r"(control_panel|relay|snort)_?log(\d)$", name) or re.match(r"(relay)(\d)_log$", name)
    if m:
        return f"R{m.group(2)}", f"log_{m.group(1)}"
    dev, sig = re.split(r"[-:]", name, maxsplit=1)
    if sig in ("F", "DF"):
        return dev, "frequency"
    if sig.startswith("PA:Z"):
        return dev, "impedance"
    if sig == "S":
        return dev, "status"
    k = int(re.search(r"\d+", sig).group())
    kind = "angle" if sig.startswith("PA") else "magnitude"
    qty = "voltage" if k in (1, 2, 3, 7, 8, 9) else "current"
    comp = "phase" if k <= 6 else "sequence"
    return dev, f"{comp}_{qty}_{kind}"


def auroc(scores, positive, negative):
    if positive.sum() == 0 or negative.sum() == 0:
        return None
    y = np.r_[np.ones(positive.sum()), np.zeros(negative.sum())]
    return float(roc_auc_score(y, np.r_[scores[positive], scores[negative]]))


def analyse_fold(df, feats, fold, seed, fpr):
    tr_sets, va_sets, te_sets = exp.set_splits(fold)
    X = df[feats].to_numpy(np.float32)
    non_attack = (df["event"] != "Attack").to_numpy()
    tr = df["set_id"].isin(tr_sets).to_numpy()
    va = df["set_id"].isin(va_sets).to_numpy()
    te = df["set_id"].isin(te_sets).to_numpy()

    det = exp.OneClass("mahalanobis", seed, 1).fit(X[tr & non_attack])
    mu, P = det.model.location_, det.model.precision_
    sd = np.sqrt(np.maximum(np.diag(det.model.covariance_), 1e-12))

    def parts(rows):
        D = det.prep.transform(X[rows]) - mu
        DP = D @ P
        C = D * DP                                   # contribución de cada variable; suma = d²
        full = C.sum(axis=1)
        diag = ((D / sd) ** 2).sum(axis=1)           # distancia sin correlaciones
        within = (np.abs(D / sd) <= WITHIN_SD).all(axis=1)
        return full, diag, C, within

    thr_full = float(np.quantile(parts(va & non_attack)[0], 1 - fpr))
    thr_diag = float(np.quantile(parts(va & non_attack)[1], 1 - fpr))
    full, diag, C, within = parts(te)
    test = df[te]
    fam = test["family"].to_numpy()
    ev = test["event"].to_numpy()
    natural, attack_free = ev == "Natural", ev != "Attack"

    groups = [feature_group(f) for f in feats]
    devices = sorted({g[0] for g in groups})
    kinds = sorted({g[1] for g in groups})
    by_dev = np.stack([C[:, [g[0] == d for g in groups]].sum(axis=1) for d in devices], axis=1)
    by_kind = np.stack([C[:, [g[1] == k for g in groups]].sum(axis=1) for k in kinds], axis=1)
    denom = np.maximum(np.abs(full), 1e-12)[:, None]

    out = {"fold": fold, "seed": seed, "threshold_full": thr_full, "threshold_diag": thr_diag, "per_group": {}}
    masks = {"Normal": ev == "Normal", "Natural": natural}
    masks.update({f: fam == f for f in exp.FAMILIES})
    for name, m in masks.items():
        if m.sum() == 0:
            continue
        flagged = m & (full > thr_full)
        out["per_group"][name] = {
            "n": int(m.sum()),
            "detection_full": float((full[m] > thr_full).mean()),
            "detection_diag": float((diag[m] > thr_diag).mean()),
            "auroc_full_vs_attack_free": auroc(full, m, attack_free) if name in exp.FAMILIES else None,
            "auroc_diag_vs_attack_free": auroc(diag, m, attack_free) if name in exp.FAMILIES else None,
            "auroc_full_vs_natural": auroc(full, m, natural) if name in exp.FAMILIES else None,
            "auroc_diag_vs_natural": auroc(diag, m, natural) if name in exp.FAMILIES else None,
            "median_d2_full": float(np.median(full[m])),
            "median_full_to_diag_ratio": float(np.median(full[m] / np.maximum(diag[m], 1e-12))),
            "share_within_3sd": float(within[m].mean()),
            "share_within_3sd_of_flagged": float(within[flagged].mean()) if flagged.any() else None,
            "mean_share_by_device": dict(zip(devices, (by_dev[m] / denom[m]).mean(axis=0).round(4).tolist())),
            "mean_share_by_kind": dict(zip(kinds, (by_kind[m] / denom[m]).mean(axis=0).round(4).tolist())),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carpeta con data.parquet y meta.json")
    ap.add_argument("--features", default="all", choices=["all", "pmu"])
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--seed", type=int, default=0, help="Mahalanobis es determinista: basta una")
    ap.add_argument("--fpr", type=float, default=0.05)
    args = ap.parse_args()

    data = Path(args.data)
    df = pd.read_parquet(data / "data.parquet")
    meta = json.loads((data / "meta.json").read_text())
    feats = meta["features"] if args.features == "all" else meta["pmu_features"]
    res = [analyse_fold(df, feats, f, args.seed, args.fpr) for f in range(len(exp.FOLDS))]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"mahalanobis_contrib_{args.features}.json"
    path.write_text(json.dumps({"features": args.features, "folds": res}, indent=1))
    for r in res:
        rs = r["per_group"].get("relay_setting_change", {})
        print(f"fold {r['fold']}: RS AUROC completa {rs.get('auroc_full_vs_attack_free')} | "
              f"diagonal {rs.get('auroc_diag_vs_attack_free')} | completa/diagonal "
              f"{rs.get('median_full_to_diag_ratio')}")
    print(f"resultados en {path}")


if __name__ == "__main__":
    main()
