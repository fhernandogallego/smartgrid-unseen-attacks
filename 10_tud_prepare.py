#!/usr/bin/env python3
"""Segundo banco de pruebas del artículo 2: subestación digital IEC 61850 de TU Delft (Cibin et al.,
IEEE Access 2026; https://doi.org/10.5281/zenodo.23558261, CC BY 4.0).

    python 10_tud_prepare.py --raw $DATA_DIR/raw/tud_cpps --out $DATA_DIR/processed/tud_cpps

Convierte cada ejecución (60-200 s) en ventanas de 100 ms con la misma estructura que msu_power
(event = Normal / Natural / Attack, family, set_id = fold), para que 03_experiments.py se pueda
reutilizar sin cambios (lo hace 11_tud_experiments.py).

Variables (sin ninguna que identifique la ejecución o el escenario):
  * físicas (RTDS, bus 1): RMS y pico de corrientes y tensiones por fase, corriente y tensión
    residuales, desequilibrio, estado del interruptor y señales de disparo del IED y del vIED,
    variación respecto a la ventana anterior y tiempos causales (desde la última sobrecorriente,
    el último cambio del interruptor y el último disparo, y retardo del disparo tras la sobrecorriente),
    limitados a 2 s;
  * de recursos del vIED (monitor «top»): carga de las 4 CPU, RAM, CPU y memoria del proceso y
    tasa de red enviada y recibida.
Excluidas a propósito, porque delatan el escenario y no el ataque: FLT_input (es la orden de
falta, la etiqueta), el instante absoluto o relativo, NI y PR (el vIED se lanzó con otra prioridad
en las ejecuciones de agotamiento de recursos), PID, USER, COMMAND, TIME+, VIRT/RES/SHR y los
contadores de red acumulados desde el arranque, y la duración de la ejecución.

Etiquetas por ventana:
  * Attack si el ataque está activo: agotamiento de recursos, toda la ejecución; ataques por red,
    desde la primera trama maliciosa hasta 1 s después de la última (horas de la captura del vIED;
    los relojes de captura y RTDS coinciden: el interruptor se abre unos 50 ms después de la
    primera trama GOOSE inyectada);
  * en las ejecuciones con ataque por red se descartan las ventanas posteriores (el sistema queda
    alterado por el ataque, p. ej. interruptor abierto sin falta);
  * si no hay ataque: Natural si la orden de falta está activa en la ventana; si no, Normal.
  fault_active marca además los ataques que ocurren durante una falta.

Folds (set_id 0-4): en cada subescenario la ejecución i va al fold i mod 5; las de reconocimiento
e inyección SV (una por subescenario) se reparten entre folds. Así el test de cada fold contiene
ejecuciones completas que no se han visto, nunca ventanas vecinas de las de entrenamiento.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

WIN = 0.1           # s
CAP = 2.0           # s, límite de los tiempos causales
OVERCURRENT = 2.0   # kA de pico (operación normal ≈ 0,5 kA; falta ≈ 9,8 kA)
ATTACK_TAIL = 1.0   # s tras la última trama maliciosa
FAMILY = {"GOOSE Injection": "goose_injection", "Resource Exhaustion": "resource_exhaustion",
          "SV Injection": "sv_injection", "Reconnaissance": "reconnaissance"}
PHYS = ["I_rms_a", "I_rms_b", "I_rms_c", "V_rms_a", "V_rms_b", "V_rms_c", "I_peak", "V_peak",
        "I_res_rms", "V_res_rms", "I_unbalance", "V_unbalance", "cb_closed", "cb_changes",
        "ied_trip", "vied_trip", "d_I_rms_max", "d_V_rms_min", "I_peak_prev1s",
        "t_since_overcurrent", "t_since_cb_change", "t_since_ied_trip", "t_since_vied_trip",
        "ied_trip_delay", "vied_trip_delay", "cb_delay"]
HOST = ["cpu1", "cpu2", "cpu3", "cpu4", "ram", "proc_cpu", "proc_mem", "net_tx_mbps", "net_rx_mbps"]


# --------------------------------------------------------------------------- capturas

def pcapng_times(path):
    """Hora (s UTC) de cada trama de un pcapng, en orden; frame_number = índice + 1."""
    data = Path(path).read_bytes()
    out, tsres, n_if, pos, e = [], {}, 0, 0, "<"
    while pos + 12 <= len(data):
        btype = struct.unpack_from(e + "I", data, pos)[0]
        if btype == 0x0A0D0D0A:                                   # cabecera de sección
            e = "<" if data[pos + 8:pos + 12] == b"\x4d\x3c\x2b\x1a" else ">"
            tsres, n_if = {}, 0
        blen = struct.unpack_from(e + "I", data, pos + 4)[0]
        if btype == 1:                                            # interfaz: resolución
            res, opt, end = 1e-6, pos + 16, pos + blen - 4
            while opt + 4 <= end:
                code, olen = struct.unpack_from(e + "HH", data, opt)
                if code == 0:
                    break
                if code == 9:
                    v = data[opt + 4]
                    res = 2.0 ** -(v & 0x7F) if v & 0x80 else 10.0 ** -v
                opt += 4 + ((olen + 3) // 4) * 4
            tsres[n_if] = res
            n_if += 1
        elif btype == 6:                                          # paquete con hora
            iface, hi, lo = struct.unpack_from(e + "III", data, pos + 8)
            out.append(((hi << 32) | lo) * tsres.get(iface, 1e-6))
        elif btype == 3:                                          # paquete sin hora
            out.append(np.nan)
        pos += blen
    return np.array(out)


def attack_interval(run_dir, scenario, t0_utc):
    """(inicio, fin) del ataque en segundos desde el inicio del RTDS, o None."""
    if scenario == "Resource Exhaustion":
        return 0.0, np.inf
    if scenario not in ("GOOSE Injection", "SV Injection", "Reconnaissance"):
        return None
    labs = [p for p in run_dir.glob("*_labels.csv") if "attacker" not in p.name]
    if len(labs) != 1:
        raise SystemExit(f"{run_dir}: se esperaba una etiqueta del lado del vIED, hay {len(labs)}")
    lab = labs[0]
    cap = lab.with_name(lab.name.replace("_labels.csv", ".pcapng"))
    lb = pd.read_csv(lab)
    t = pcapng_times(cap)
    if len(t) != len(lb):
        raise SystemExit(f"{cap.name}: {len(t)} tramas y {len(lb)} etiquetas")
    tm = t[lb.loc[lb["label"] == 1, "frame_number"].to_numpy() - 1] - t0_utc
    return float(np.nanmin(tm)), float(np.nanmax(tm)) + ATTACK_TAIL


# --------------------------------------------------------------------------- variables

def since(events, te, cap=CAP):
    """Tiempo desde el último evento <= te (limitado a cap)."""
    if len(events) == 0:
        return np.full(len(te), cap)
    i = np.searchsorted(events, te, side="right") - 1
    out = np.where(i >= 0, te - events[np.clip(i, 0, None)], cap)
    return np.minimum(out, cap)


def delay_after(onsets, events, te, cap=CAP):
    """Retardo entre la última sobrecorriente (<= te) y el primer evento posterior, si ya ha ocurrido
    antes de te; si no ha ocurrido, el tiempo transcurrido; cap si no hay sobrecorriente reciente."""
    out = np.full(len(te), cap)
    if len(onsets) == 0:
        return out
    i = np.searchsorted(onsets, te, side="right") - 1
    ok = i >= 0
    o = onsets[np.clip(i, 0, None)]
    j = np.searchsorted(events, o, side="left") if len(events) else np.zeros(len(te), int)
    has = (j < len(events)) & ok
    ev = np.where(has, events[np.clip(j, 0, max(len(events) - 1, 0))] if len(events) else 0, np.inf)
    d = np.where(ev <= te, ev - o, te - o)
    out[ok] = np.minimum(d[ok], cap)
    return out


def rising(t, x):
    x = np.asarray(x) > 0.5
    return t[1:][x[1:] & ~x[:-1]]


def physical_windows(d):
    t = d["time"].to_numpy()
    t = t - t[0]
    w = np.floor(t / WIN + 1e-9).astype(int)
    I = d[["I1_a", "I1_b", "I1_c"]].to_numpy()
    V = d[["V1_a", "V1_b", "V1_c"]].to_numpy()
    g = pd.DataFrame({"w": w, "Ia2": I[:, 0] ** 2, "Ib2": I[:, 1] ** 2, "Ic2": I[:, 2] ** 2,
                      "Va2": V[:, 0] ** 2, "Vb2": V[:, 1] ** 2, "Vc2": V[:, 2] ** 2,
                      "Iabs": np.abs(I).max(1), "Vabs": np.abs(V).max(1),
                      "Ir2": I.sum(1) ** 2, "Vr2": V.sum(1) ** 2,
                      "cb": d["CB1_state"].to_numpy(), "cbch": np.r_[0, np.abs(np.diff(d["CB1_state"].to_numpy()))],
                      "ied": d["ied_trip_signal"].to_numpy(), "vied": d["vied_trip_signal"].to_numpy(),
                      "flt": d["FLT_input"].to_numpy(), "t": t})
    a = g.groupby("w").agg(n=("t", "size"), t_end=("t", "max"),
                           Ia2=("Ia2", "mean"), Ib2=("Ib2", "mean"), Ic2=("Ic2", "mean"),
                           Va2=("Va2", "mean"), Vb2=("Vb2", "mean"), Vc2=("Vc2", "mean"),
                           I_peak=("Iabs", "max"), V_peak=("Vabs", "max"), Ir2=("Ir2", "mean"),
                           Vr2=("Vr2", "mean"), cb_closed=("cb", "mean"), cb_changes=("cbch", "sum"),
                           ied_trip=("ied", "mean"), vied_trip=("vied", "mean"), fault_active=("flt", "max"))
    f = pd.DataFrame(index=a.index)
    for ph in "abc":
        f[f"I_rms_{ph}"] = np.sqrt(a[f"I{ph}2"])
        f[f"V_rms_{ph}"] = np.sqrt(a[f"V{ph}2"])
    f["I_peak"], f["V_peak"] = a["I_peak"], a["V_peak"]
    f["I_res_rms"], f["V_res_rms"] = np.sqrt(a["Ir2"]), np.sqrt(a["Vr2"])
    Ir = f[["I_rms_a", "I_rms_b", "I_rms_c"]]
    Vr = f[["V_rms_a", "V_rms_b", "V_rms_c"]]
    f["I_unbalance"] = (Ir.max(1) - Ir.min(1)) / (Ir.mean(1) + 1e-3)
    f["V_unbalance"] = (Vr.max(1) - Vr.min(1)) / (Vr.mean(1) + 1e-3)
    for c in ("cb_closed", "cb_changes", "ied_trip", "vied_trip"):
        f[c] = a[c]
    f["d_I_rms_max"] = Ir.max(1).diff().fillna(0)
    f["d_V_rms_min"] = Vr.min(1).diff().fillna(0)
    f["I_peak_prev1s"] = f["I_peak"].shift(1).rolling(int(round(1 / WIN)), min_periods=1).max().fillna(f["I_peak"])
    # tiempos causales: solo usan lo ocurrido hasta el final de la ventana
    te = a["t_end"].to_numpy()
    over = np.abs(I).max(1) > OVERCURRENT
    onsets = t[1:][over[1:] & ~over[:-1]]
    cb_ev = t[1:][np.diff(d["CB1_state"].to_numpy()) != 0]
    ied_r, vied_r = rising(t, d["ied_trip_signal"]), rising(t, d["vied_trip_signal"])
    f["t_since_overcurrent"] = since(onsets, te)
    f["t_since_cb_change"] = since(cb_ev, te)
    f["t_since_ied_trip"] = since(ied_r, te)
    f["t_since_vied_trip"] = since(vied_r, te)
    f["ied_trip_delay"] = delay_after(onsets, ied_r, te)
    f["vied_trip_delay"] = delay_after(onsets, vied_r, te)
    f["cb_delay"] = delay_after(onsets, cb_ev, te)
    f["t_start"] = a.index.to_numpy() * WIN
    f["t_end"] = te
    f["fault_active"] = a["fault_active"].to_numpy()
    f["n_samples"] = a["n"].to_numpy()
    return f[f["n_samples"] >= 0.8 * WIN / 0.0016].reset_index(drop=True)


def host_windows(res_csv, t0_utc, win_start):
    m = pd.read_csv(res_csv)
    ts = pd.to_datetime(m["Timestamp"], utc=True).map(pd.Timestamp.timestamp).to_numpy() - t0_utc
    h = pd.DataFrame({"t": ts,
                      "cpu1": m["CPU 1 Usage (%)"], "cpu2": m["CPU 2 Usage (%)"],
                      "cpu3": m["CPU 3 Usage (%)"], "cpu4": m["CPU 4 Usage (%)"],
                      "ram": m["RAM Usage (%)"], "proc_cpu": m["%CPU"], "proc_mem": m["%MEM"]})
    dt = np.diff(ts, prepend=np.nan)
    gib = 1024 ** 3 / 1e6
    h["net_tx_mbps"] = np.diff(m["Network Sent (GiB)"].to_numpy(), prepend=np.nan) * gib / dt
    h["net_rx_mbps"] = np.diff(m["Network Received (GiB)"].to_numpy(), prepend=np.nan) * gib / dt
    h = h.sort_values("t").dropna()
    w = pd.DataFrame({"t": win_start + WIN}).reset_index()
    # última muestra disponible al final de la ventana (causal); hasta 5 s de antigüedad
    j = pd.merge_asof(w.sort_values("t"), h, on="t", direction="backward", tolerance=5.0)
    return j.sort_values("index")[HOST].reset_index(drop=True)


# --------------------------------------------------------------------------- principal

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="carpeta que contiene Scenarios/ (dataset descomprimido)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = next(Path(args.raw).rglob("Scenarios"))
    runs = sorted(root.rglob("*_rscad.csv"))
    print(f"{len(runs)} ejecuciones con medidas del RTDS en {root}")

    parts, info = [], []
    for rscad in runs:
        run_dir = rscad.parent
        rel = run_dir.relative_to(root).parts
        # Scenarios/<escenario>/<subescenario>/<ejecución> o, en Baseline, Reconnaissance y
        # SV Injection, Scenarios/<escenario>/<ejecución>: entonces el subescenario es el escenario
        scenario, sub = rel[0], rel[1] if len(rel) > 2 else rel[0]
        res = list(run_dir.glob("resource_monitor_*.csv"))
        if not res:
            print(f"  sin monitor de recursos, se omite: {'/'.join(rel)}")
            continue
        d = pd.read_csv(rscad)
        t0_utc = pd.Timestamp(d["formatted_datetime"].iloc[0]).timestamp()   # hora de la 1.ª muestra
        f = physical_windows(d)
        hst = host_windows(res[0], t0_utc, f["t_start"].to_numpy())
        f = pd.concat([f, hst], axis=1)
        iv = attack_interval(run_dir, scenario, t0_utc)
        fam = FAMILY.get(scenario, "none")
        if iv is None:
            attack = np.zeros(len(f), bool)
            keep = np.ones(len(f), bool)
        else:
            a0, a1 = iv
            attack = (f["t_end"] > a0) & (f["t_start"] < a1)
            keep = f["t_start"].to_numpy() < a1        # se descarta lo posterior al ataque
        f["event"] = np.where(attack, "Attack", np.where(f["fault_active"] > 0, "Natural", "Normal"))
        f["family"] = np.where(attack, fam, "none")
        f["scenario"] = scenario + "/" + sub
        f["run"] = "/".join(rel)
        f = f[keep & f[HOST].notna().all(1).to_numpy()]
        parts.append(f)
        info.append({"run": "/".join(rel), "scenario": scenario, "sub": sub, "windows": len(f),
                     "attack_windows": int((f["event"] == "Attack").sum()),
                     "attack_start_s": None if iv is None else round(iv[0], 3),
                     "attack_end_s": None if iv is None or np.isinf(iv[1]) else round(iv[1], 3)})
        print(f"  {'/'.join(rel):<60} {len(f):5d} ventanas | ataque {info[-1]['attack_windows']:5d}"
              + ("" if iv is None else f" | {iv[0]:.2f}-{iv[1]:.2f} s"))

    df = pd.concat(parts, ignore_index=True)
    # folds por ejecución
    runs_tab = pd.DataFrame(info)
    runs_tab["set_id"] = 0
    for (sc, sub), g in runs_tab.groupby(["scenario", "sub"]):
        runs_tab.loc[g.index, "set_id"] = np.arange(len(g)) % 5
    df["set_id"] = df["run"].map(runs_tab.set_index("run")["set_id"]).astype(int)
    df["fault_active"] = df["fault_active"].astype(int)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "data.parquet", index=False)
    runs_tab.to_csv(out / "runs.csv", index=False)
    meta = {"dataset": "TU Delft CPPS digital substation (Cibin et al., IEEE Access 2026), v2",
            "doi": "10.5281/zenodo.23558261", "window_s": WIN, "features": PHYS + HOST,
            "pmu_features": PHYS, "host_features": HOST, "n_windows": len(df), "n_runs": len(runs_tab),
            "events": df["event"].value_counts().to_dict(),
            "families": df.loc[df["event"] == "Attack", "family"].value_counts().to_dict(),
            "attack_during_fault": df[df["event"] == "Attack"].groupby("family")["fault_active"].mean().round(3).to_dict(),
            "windows_per_fold": df["set_id"].value_counts().sort_index().to_dict()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps({k: meta[k] for k in ("n_windows", "n_runs", "events", "families",
                                            "attack_during_fault", "windows_per_fold")}, indent=1))


if __name__ == "__main__":
    main()
