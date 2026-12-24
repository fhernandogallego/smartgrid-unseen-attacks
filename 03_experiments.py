"""Experimentos del artículo 2: ¿detectan los modelos ataques que no han visto?

Uso:
    python 03_experiments.py --data DATA_DIR/processed/msu_power --exp split --out results
    python 03_experiments.py --data ... --exp lofo  --out results
    python 03_experiments.py --data ... --exp lofo  --features pmu --seeds 0     # variante rápida

Experimentos
  split  Supervisado de 3 clases (Normal / Natural / Attack) con partición aleatoria por filas
         frente a partición por conjuntos (data1..data15). Mide cuánto infla la partición aleatoria.
  lofo   Leave-one-family-out: para cada familia de ataque F, los supervisados se entrenan sin F
         y se evalúa si detectan F en test. Los detectores de una clase se entrenan solo con
         operación sin ataques (Normal + Natural) y no ven ningún ataque. También se evalúa la
         combinación (híbrido): ataque si lo dice el supervisado O el detector de una clase.

Protocolo
  * 3 particiones por conjuntos: test = 5 conjuntos; validación = los 2 últimos conjuntos del
    bloque anterior (distinta en cada fold); entrenamiento = los 8 restantes. Varias semillas.
  * El umbral de los detectores de una clase se fija con la validación SIN ataques, para una
    tasa de falsos positivos objetivo (--fpr, 5 % por defecto). No se usa ninguna etiqueta de ataque.
  * Métricas: tasa de detección por familia (y de la familia no vista), falsos positivos sobre
    eventos naturales y sobre operación normal por separado, AUROC por familia, F1 macro
    (supervisados), y coste (entrenamiento, latencia por muestra con 1 hilo, tamaño).
  * Una línea JSON por ejecución en <out>/<exp>_<features>.jsonl; si se repite, salta lo hecho.
"""

import argparse
import io
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits

EVENTS = ["Normal", "Natural", "Attack"]
FAMILIES = ["data_injection", "command_injection", "relay_setting_change"]
FOLDS = [list(range(1, 6)), list(range(6, 11)), list(range(11, 16))]
SUPERVISED = ["logreg", "rf", "extratrees", "lgbm", "xgb", "mlp"]
ONECLASS = ["pca", "mahalanobis", "iforest", "lof", "ocsvm", "autoencoder"]
HYBRID_SUP = ["rf", "lgbm"]
OCSVM_MAX_TRAIN = 10_000
LATENCY_CALLS = 200
INPUT_CLIP = 10.0


# --------------------------------------------------------------------------- utilidades

def signed_log1p(X):
    """sign(x)·log(1+|x|): la impedancia infinita se guardó como 1e6 y hay magnitudes muy distintas."""
    return np.sign(X) * np.log1p(np.abs(X))


def clip(X):
    return np.clip(X, -INPUT_CLIP, INPUT_CLIP)


def scaler():
    return make_pipeline(FunctionTransformer(signed_log1p), StandardScaler(), FunctionTransformer(clip))


def size_kb(model):
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getbuffer().nbytes / 1024


def latency_us(fn, X, seed):
    """Mediana de LATENCY_CALLS llamadas de una muestra, con 1 hilo (nodo de borde)."""
    rng = np.random.default_rng(seed)
    times = []
    with threadpool_limits(1):
        for i in rng.integers(0, len(X), LATENCY_CALLS):
            t0 = time.perf_counter()
            fn(X[i:i + 1])
            times.append(time.perf_counter() - t0)
    return 1e6 * float(np.median(times))


def single_thread(model):
    if hasattr(model, "get_params") and "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)
    return model


def set_splits(fold):
    """test = un bloque de 5 conjuntos; validación = los 2 últimos del bloque anterior (cíclico),
    así cada fold tiene una validación distinta: {14,15}, {4,5} y {9,10}."""
    test = FOLDS[fold]
    val = FOLDS[fold - 1][-2:]
    train = [s for s in range(1, 16) if s not in test and s not in val]
    return train, val, test


# --------------------------------------------------------------------------- modelos

def build_supervised(name, seed, n_jobs):
    # class_weight="balanced": el 71 % de las filas son ataques; sin compensar, los modelos
    # tienden a llamar ataque a todo y disparan los falsos positivos sobre eventos naturales
    if name == "logreg":
        return make_pipeline(scaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, n_jobs=n_jobs, random_state=seed,
                                      class_weight="balanced")
    if name == "extratrees":
        return ExtraTreesClassifier(n_estimators=300, n_jobs=n_jobs, random_state=seed,
                                    class_weight="balanced")
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        # Ajustes del artículo 1: con los valores por defecto el softmax multiclase diverge
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, min_child_weight=1.0,
                              class_weight="balanced", n_jobs=n_jobs, random_state=seed, verbose=-1)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
                             n_jobs=n_jobs, random_state=seed)
    if name == "mlp":
        return make_pipeline(scaler(), MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                                                     max_iter=200, random_state=seed))
    raise ValueError(name)


def fit_supervised(name, seed, n_jobs, X, y):
    model = build_supervised(name, seed, n_jobs)
    if name == "xgb":
        # XGBoost no tiene class_weight: mismo efecto con pesos por muestra
        counts = np.bincount(y, minlength=len(EVENTS))
        w = (len(y) / (len(EVENTS) * np.maximum(counts, 1)))[y]
        return model.fit(X, y, sample_weight=w)
    return model.fit(X, y)   # la MLP de sklearn no admite pesos: queda sin compensar


class OneClass:
    """Detector entrenado solo con operación sin ataques. score(): mayor = más anómalo."""

    def __init__(self, name, seed, n_jobs):
        self.name, self.seed, self.n_jobs = name, seed, n_jobs
        self.prep = scaler()

    def fit(self, X):
        Z = self.prep.fit_transform(X)
        s, n = self.seed, self.name
        if n == "pca":
            self.model = PCA(n_components=0.95, random_state=s).fit(Z)
        elif n == "mahalanobis":
            self.model = EmpiricalCovariance(assume_centered=False).fit(Z)
        elif n == "iforest":
            self.model = IsolationForest(n_estimators=300, n_jobs=self.n_jobs, random_state=s).fit(Z)
        elif n == "lof":
            self.model = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=self.n_jobs).fit(Z)
        elif n == "ocsvm":
            idx = np.random.default_rng(s).permutation(len(Z))[:OCSVM_MAX_TRAIN]
            self.model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(Z[idx])
        elif n == "autoencoder":
            k = max(4, Z.shape[1] // 8)
            self.model = MLPRegressor(hidden_layer_sizes=(64, k, 64), early_stopping=True,
                                      max_iter=200, random_state=s).fit(Z, Z)
        else:
            raise ValueError(n)
        return self

    def score(self, X):
        Z = self.prep.transform(X)
        n = self.name
        if n == "pca":
            R = self.model.inverse_transform(self.model.transform(Z))
            return ((Z - R) ** 2).mean(axis=1)
        if n == "mahalanobis":
            return self.model.mahalanobis(Z)
        if n in ("iforest", "lof"):
            return -self.model.score_samples(Z)
        if n == "ocsvm":
            return -self.model.decision_function(Z)
        if n == "autoencoder":
            return ((Z - self.model.predict(Z)) ** 2).mean(axis=1)
        raise ValueError(n)


# --------------------------------------------------------------------------- métricas

def detection_report(is_attack_pred, test, scores=None):
    """Tasas de detección por familia y falsos positivos sobre Natural y Normal."""
    res = {"detection_per_family": {}, "auroc_per_family": {}}
    fam = test["family"].to_numpy()
    ev = test["event"].to_numpy()
    for f in FAMILIES:
        m = fam == f
        if m.any():
            res["detection_per_family"][f] = float(is_attack_pred[m].mean())
    res["detection_all_attacks"] = float(is_attack_pred[ev == "Attack"].mean())
    res["fpr_natural"] = float(is_attack_pred[ev == "Natural"].mean())
    res["fpr_normal"] = float(is_attack_pred[ev == "Normal"].mean())
    res["fpr_non_attack"] = float(is_attack_pred[ev != "Attack"].mean())
    if scores is not None:
        # AUROC de cada familia frente a: todas las filas sin ataque (la del artículo), solo los
        # eventos naturales (¿distingue el ataque de una falta?) y solo la operación normal
        res["auroc_vs_natural_per_family"], res["auroc_vs_normal_per_family"] = {}, {}
        for key, neg in (("auroc_per_family", ev != "Attack"),
                         ("auroc_vs_natural_per_family", ev == "Natural"),
                         ("auroc_vs_normal_per_family", ev == "Normal")):
            for f in FAMILIES:
                m = (fam == f) | neg
                y = (fam[m] == f).astype(int)
                if 0 < y.sum() < len(y):
                    res[key][f] = float(roc_auc_score(y, scores[m]))
    return res


# --------------------------------------------------------------------------- experimentos

def run_split(df, feats, args, writer):
    y_all = df["event"].map({e: i for i, e in enumerate(EVENTS)}).to_numpy()
    X_all = df[feats].to_numpy(np.float32)
    for seed in args.seeds:
        schemes = {"random": None}
        schemes.update({f"by_set_fold{k}": k for k in range(len(FOLDS))})
        for scheme, fold in schemes.items():
            if fold is None:
                idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.3,
                                                  stratify=df["scenario"], random_state=seed)
            else:
                tr_sets, _, te_sets = set_splits(fold)
                idx_tr = np.where(df["set_id"].isin(tr_sets))[0]
                idx_te = np.where(df["set_id"].isin(te_sets))[0]
            for name in args.models or SUPERVISED:
                if name not in SUPERVISED:
                    continue
                key = dict(exp="split", scheme=scheme, model=name, seed=seed, heldout="none")
                if writer.done(key):
                    continue
                t0 = time.perf_counter()
                m = fit_supervised(name, seed, args.n_jobs, X_all[idx_tr], y_all[idx_tr])
                fit_s = time.perf_counter() - t0
                pred = m.predict(X_all[idx_te])
                proba = m.predict_proba(X_all[idx_te])[:, EVENTS.index("Attack")]
                test = df.iloc[idx_te]
                row = {**key, "f1_macro": f1_score(y_all[idx_te], pred, average="macro"),
                       **detection_report(pred == EVENTS.index("Attack"), test, proba),
                       "fit_seconds": fit_s, "n_train": int(len(idx_tr)), "n_test": int(len(idx_te))}
                writer.write(row)


def run_lofo(df, feats, args, writer):
    X_all = df[feats].to_numpy(np.float32)
    y_all = df["event"].map({e: i for i, e in enumerate(EVENTS)}).to_numpy()
    non_attack = (df["event"] != "Attack").to_numpy()
    for seed in args.seeds:
        for fold in range(len(FOLDS)):
            tr_sets, va_sets, te_sets = set_splits(fold)
            tr = df["set_id"].isin(tr_sets).to_numpy()
            va = df["set_id"].isin(va_sets).to_numpy()
            te = df["set_id"].isin(te_sets).to_numpy()
            test = df[te]
            X_te = X_all[te]

            # 1) Detectores de una clase: no ven ataques, son los mismos para todas las familias
            oc_flags = {}
            for name in args.models or ONECLASS:
                if name not in ONECLASS:
                    continue
                key = dict(exp="lofo", scheme=f"fold{fold}", model=name, seed=seed, heldout="all_unseen")
                t0 = time.perf_counter()
                det = OneClass(name, seed, args.n_jobs).fit(X_all[tr & non_attack])
                fit_s = time.perf_counter() - t0
                thr = float(np.quantile(det.score(X_all[va & non_attack]), 1 - args.fpr))
                s_te = det.score(X_te)
                oc_flags[name] = s_te > thr
                if not writer.done(key):
                    row = {**key, "threshold": thr, "target_fpr": args.fpr,
                           **detection_report(oc_flags[name], test, s_te), "fit_seconds": fit_s,
                           "latency_single_us": latency_us(det.score, X_te, seed),
                           "size_kb": size_kb(det), "n_train": int((tr & non_attack).sum())}
                    writer.write(row)

            # 2) Supervisados sin la familia F, y su combinación con los de una clase
            for held in FAMILIES:
                if not (test["family"] == held).any():
                    continue   # (TU Delft) familia sin ejecuciones en este fold de test
                keep = tr & (df["family"] != held).to_numpy()
                for name in args.models or SUPERVISED:
                    if name not in SUPERVISED:
                        continue
                    key = dict(exp="lofo", scheme=f"fold{fold}", model=name, seed=seed, heldout=held)
                    hybrids = [dict(key, model=f"{name}+{oc}") for oc in oc_flags if name in HYBRID_SUP]
                    if writer.done(key) and all(writer.done(h) for h in hybrids):
                        continue
                    t0 = time.perf_counter()
                    m = fit_supervised(name, seed, args.n_jobs, X_all[keep], y_all[keep])
                    fit_s = time.perf_counter() - t0
                    proba = m.predict_proba(X_te)[:, EVENTS.index("Attack")]
                    flag = m.predict(X_te) == EVENTS.index("Attack")
                    rep = detection_report(flag, test, proba)
                    if not writer.done(key):
                        writer.write({**key, **rep, "heldout_detection": rep["detection_per_family"][held],
                                      "fit_seconds": fit_s,
                                      "latency_single_us": latency_us(single_thread(m).predict, X_te, seed),
                                      "size_kb": size_kb(m), "n_train": int(keep.sum())})
                    for h in hybrids:
                        if writer.done(h):
                            continue
                        oc = h["model"].split("+")[1]
                        rep_h = detection_report(flag | oc_flags[oc], test)
                        writer.write({**h, **rep_h, "heldout_detection": rep_h["detection_per_family"][held],
                                      "target_fpr": args.fpr})


class Writer:
    def __init__(self, path, features, fpr=0.05):
        self.path, self.features, self.keys = path, features, set()
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if "target_fpr" in r and r["target_fpr"] != fpr:
                    raise ValueError(f"{path}: --fpr cambió. Use un directorio nuevo.")
                self.keys.add(self._k(r))

    @staticmethod
    def _k(r):
        return (r["exp"], r["scheme"], r["model"], r["seed"], r["heldout"])

    def done(self, key):
        return self._k(key) in self.keys

    def write(self, row):
        row = {**row, "features": self.features, "timestamp": datetime.now().isoformat(timespec="seconds")}
        with self.path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.keys.add(self._k(row))
        det = row.get("detection_per_family", {})
        held = row.get("heldout_detection")
        print(f"[{row['exp']}|{row['scheme']}|s{row['seed']}] {row['model']:<20} sin={row['heldout']:<21}"
              + (f" F1m {row['f1_macro']:.3f}" if "f1_macro" in row else "")
              + (f" | no vista {held:.3f}" if held is not None else "")
              + " | det " + " ".join(f"{k[:4]}={v:.2f}" for k, v in det.items())
              + f" | FP nat {row['fpr_natural']:.3f} nor {row['fpr_normal']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carpeta con data.parquet y meta.json")
    ap.add_argument("--exp", required=True, choices=["split", "lofo"])
    ap.add_argument("--features", default="all", choices=["all", "pmu", "net", "allnet"],
                    help="all = PMU + registros; pmu = solo medidas físicas; net y allnet = solo red y todo + red (TU Delft, salida de 14_tud_network.py)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=None, help="subconjunto de modelos")
    ap.add_argument("--fpr", type=float, default=0.05, help="FPR objetivo en validación (una clase)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    data = Path(args.data)
    df = pd.read_parquet(data / "data.parquet")
    meta = json.loads((data / "meta.json").read_text())
    feats = {"all": meta["features"], "pmu": meta["pmu_features"],
             "net": meta.get("net_features"), "allnet": meta["features"] + meta.get("net_features", [])}[args.features]
    if not feats or (args.features == "allnet" and "net_features" not in meta):
        raise SystemExit("--features net/allnet necesita la salida de 14_tud_network.py")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    writer = Writer(out / f"{args.exp}_{args.features}.jsonl", args.features, args.fpr)
    print(f"{len(df):,} filas | {len(feats)} variables ({args.features}) | exp {args.exp} | semillas {args.seeds}")
    (run_split if args.exp == "split" else run_lofo)(df, feats, args, writer)
    print(f"resultados en {writer.path}")


if __name__ == "__main__":
    main()
