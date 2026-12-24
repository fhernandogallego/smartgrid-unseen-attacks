#!/usr/bin/env python3
"""Mismos experimentos que 03_experiments.py en el segundo banco de pruebas (TU Delft).

    python 11_tud_experiments.py --data $DATA_DIR/processed/tud_cpps --exp split --features all --out results_v3
    python 11_tud_experiments.py --data ... --exp lofo --features pmu --out results_v3

Reutiliza los modelos, el protocolo y las métricas de 03_experiments.py; solo cambia:
  * familias: goose_injection, resource_exhaustion, sv_injection, reconnaissance;
  * folds: 5 por ejecución (set_id 0-4 de 10_tud_prepare.py): test = fold k, validación = fold k-1,
    entrenamiento = los otros tres; la partición «random» del experimento split mezcla ventanas
    vecinas de la misma ejecución entre entrenamiento y test (la fuga que se quiere medir);
  * además de las métricas de siempre, la detección de cada familia durante una falta y fuera de ella.
--features pmu = solo variables físicas (RTDS); all = físicas + recursos del vIED; net = solo red y
allnet = físicas + recursos + red (las dos últimas con --data = salida de 14_tud_network.py).
Escribe <out>/tud_<exp>_<features>.jsonl.
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("exp", HERE / "03_experiments.py")
exp = importlib.util.module_from_spec(spec)
sys.modules["exp"] = exp
spec.loader.exec_module(exp)

FAMILIES = ["goose_injection", "resource_exhaustion", "sv_injection", "reconnaissance"]
N_FOLDS = 5
_report = exp.detection_report


def set_splits(fold):
    test = [fold]
    val = [(fold - 1) % N_FOLDS]
    train = [k for k in range(N_FOLDS) if k not in test + val]
    return train, val, test


def detection_report(is_attack_pred, test, scores=None):
    res = _report(is_attack_pred, test, scores)
    fam = test["family"].to_numpy()
    fault = test["fault_active"].to_numpy() > 0
    for tag, cond in (("during_fault", fault), ("no_fault", ~fault)):
        res[f"detection_per_family_{tag}"] = {}
        res[f"n_per_family_{tag}"] = {}
        for f in FAMILIES:
            m = (fam == f) & cond
            if m.any():
                res[f"detection_per_family_{tag}"][f] = float(is_attack_pred[m].mean())
                res[f"n_per_family_{tag}"][f] = int(m.sum())
    return res


exp.FAMILIES = FAMILIES
exp.FOLDS = [[k] for k in range(N_FOLDS)]
exp.set_splits = set_splits
exp.detection_report = detection_report

_Writer = exp.Writer


class Writer(_Writer):
    """Igual que en 03_experiments.py, con el prefijo tud_ en el fichero."""

    def __init__(self, path, features, fpr=0.05):
        super().__init__(path.with_name("tud_" + path.name), features, fpr)


exp.Writer = Writer

if __name__ == "__main__":
    exp.main()
