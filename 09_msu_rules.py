#!/usr/bin/env python3
"""Regla de coherencia de la protección en MSU/ORNL, equivalente a la de 13_tud_rules.py.

Un episodio de actuación es un tramo de filas consecutivas (dentro de un conjunto y escenario) con algún
relé actuado: log del relé activo o impedancia infinita (línea abierta). La regla marca las filas de un
episodio si no hay huella de falta ni en la primera fila del episodio ni en las tres anteriores: una
protección que actúa sin falta. Como huella de falta se usa el hueco de tensión (<0.7 x el percentil 1 de
la operación normal). La sobrecorriente no sirve: al abrirse una línea la corriente se reparte por las
demás y supera el umbral también en la inyección de comandos. No se entrena, así que se evalúa sobre todas
las filas.

    python 09_msu_rules.py --data $DATA_DIR/processed/msu_power --out results_v3

Es un diagnóstico retrospectivo, no un detector: usa información que un detector no tendría. Los umbrales
salen de las filas de operación normal (escenario 41) de los 15 conjuntos, incluido el test, y los episodios
se cortan con el número de escenario, que es la etiqueta. Aun con esa ventaja la regla sirve de poco.

Escribe msu_rules.csv e imprime, por clase, la fracción de episodios con huella de falta (antes del
disparo y en su primera fila) y la fracción de filas y de episodios que marca la regla.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RELAYS = [1, 2, 3, 4]
LOOKBACK = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carpeta con data.parquet de 02_prepare.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = pd.read_parquet(Path(args.data) / "data.parquet")
    normal = d["scenario"] == 41
    sag, over, act = [], [], []
    for r in RELAYS:
        v = d[[f"R{r}-PM1:V", f"R{r}-PM2:V", f"R{r}-PM3:V"]].min(axis=1)
        i = d[[f"R{r}-PM4:I", f"R{r}-PM5:I", f"R{r}-PM6:I"]].max(axis=1)
        sag.append(v < 0.7 * v[normal].quantile(0.01))
        over.append(i > 1.5 * i[normal].quantile(0.99))
        act += [d[f"relay{r}_log"] != 0, d[f"R{r}-PA:Z_is_inf"] > 0]
    d["sag"] = np.logical_or.reduce(sag)
    d["over"] = np.logical_or.reduce(over)
    d["act"] = np.logical_or.reduce(act)
    d["cls"] = np.where(d["event"] == "Attack", d["family"], d["event"])

    flags, episodes = [], []
    for _, x in d.groupby(["set_id", "scenario"], sort=False):
        a, s, o = x["act"].to_numpy(), x["sag"].to_numpy(), x["over"].to_numpy()
        flag = np.zeros(len(x), dtype=bool)
        starts = np.flatnonzero(a & ~np.r_[False, a[:-1]])
        for k in starts:
            end = k + np.argmax(~a[k:]) if (~a[k:]).any() else len(a)
            prev = slice(max(0, k - LOOKBACK), k)
            visible = s[prev].any() or s[k]
            flag[k:end] = not visible
            episodes.append({"cls": x["cls"].iloc[0], "sag_before": s[prev].any(), "over_before": o[prev].any(),
                             "sag_first": s[k], "over_first": o[k], "flagged": not visible})
        flags.append(pd.Series(flag, index=x.index))
    d["rule"] = pd.concat(flags)
    ep = pd.DataFrame(episodes)

    res = d.groupby("cls").agg(rows=("rule", "size"), rows_actuated=("act", "mean"), rows_flagged=("rule", "mean"))
    res = res.join(ep.groupby("cls").agg(episodes=("flagged", "size"), sag_before=("sag_before", "mean"),
                                         over_before=("over_before", "mean"), sag_first=("sag_first", "mean"),
                                         over_first=("over_first", "mean"), episodes_flagged=("flagged", "mean")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "msu_rules.csv")
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
