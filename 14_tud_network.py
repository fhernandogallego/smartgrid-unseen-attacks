#!/usr/bin/env python3
"""Variables de red para los datos de TU Delft, en las mismas ventanas de 100 ms de 10_tud_prepare.py.

    python 14_tud_network.py --raw $DATA_DIR/raw/tud_cpps --data $DATA_DIR/processed/tud_cpps \
        --out $DATA_DIR/processed/tud_cpps_net --n-jobs 16

Lee la captura del lado del vIED de cada ejecución (el punto en el que se colocaría un sensor de red en
la subestación; en las ejecuciones con captura del atacante, esa se ignora) y calcula, por ventana:
  * SV: tramas y muestras con smpCnt fuera de secuencia (por flujo);
  * GOOSE: tramas, cambios de stNum y tramas incoherentes con la secuencia de su bloque de control
    (ni stNum igual y sqNum + 1, ni stNum + 1 y sqNum = 0);
  * resto: tramas ARP, ICMP y SYN sin ACK; y la suma del último segundo (ventana actual incluida) de SYN,
    ARP y tramas GOOSE incoherentes.
Excluidas a propósito, porque delatan la grabación y no el ataque: direcciones, puertos e identificadores
concretos; el volumen de tráfico IP, los puertos de destino distintos y las MAC de origen distintas (los
domina el tráfico de gestión, sobre todo sesiones RDP, que es de 3 a 5 veces mayor en las grabaciones
de inyección GOOSE aunque el ataque va por capa 2); y el intervalo mínimo entre tramas SV (cambia de una
grabación a otra por la captura, no por el ataque).
Las horas de la captura se pasan a segundos desde la primera muestra del RTDS, como en 10_tud_prepare.py.

Escribe en --out el data.parquet de --data con las variables de red añadidas, runs.csv y un meta.json
con el grupo net_features (11_tud_experiments.py --features net | allnet).
"""
import argparse
import json
import shutil
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

WIN = 0.1
ROLL = 10  # ventanas (1 s)
NET = ["sv_frames", "sv_smpcnt_anom", "goose_frames", "goose_st_changes", "goose_seq_anom",
       "arp_frames", "icmp_frames", "tcp_syn", "tcp_syn_1s", "arp_frames_1s", "goose_seq_anom_1s"]
ET_GOOSE, ET_SV, ET_ARP, ET_IP, ET_VLAN = 0x88B8, 0x88BA, 0x0806, 0x0800, 0x8100


def blocks(path):
    """(hora en s UTC, bytes de la trama) de cada paquete de un pcapng."""
    data = Path(path).read_bytes()
    tsres, n_if, pos, e = {}, 0, 0, "<"
    while pos + 12 <= len(data):
        btype = struct.unpack_from(e + "I", data, pos)[0]
        if btype == 0x0A0D0D0A:
            e = "<" if data[pos + 8:pos + 12] == b"\x4d\x3c\x2b\x1a" else ">"
            tsres, n_if = {}, 0
        blen = struct.unpack_from(e + "I", data, pos + 4)[0]
        if btype == 1:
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
        elif btype == 6:
            iface, hi, lo, caplen = struct.unpack_from(e + "IIII", data, pos + 8)
            yield ((hi << 32) | lo) * tsres.get(iface, 1e-6), data[pos + 28:pos + 28 + caplen]
        pos += blen


def tlv(b, p):
    """(tag, inicio del valor, longitud) del TLV BER en la posición p."""
    tag, ln = b[p], b[p + 1]
    p += 2
    if ln & 0x80:
        k = ln & 0x7F
        ln = int.from_bytes(b[p:p + k], "big")
        p += k
    return tag, p, ln


def goose_fields(pdu):
    """(gocbRef, stNum, sqNum) de un goosePdu."""
    tag, p, ln = tlv(pdu, 0)
    end, ref, st, sq = p + ln, b"", None, None
    while p < end:
        tag, v, ln = tlv(pdu, p)
        if tag == 0x80:
            ref = pdu[v:v + ln]
        elif tag == 0x85:
            st = int.from_bytes(pdu[v:v + ln], "big")
        elif tag == 0x86:
            sq = int.from_bytes(pdu[v:v + ln], "big")
            break
        p = v + ln
    return ref, st, sq


def sv_fields(pdu):
    """[(svID, smpCnt)] de cada ASDU de un savPdu."""
    out = []
    tag, p, ln = tlv(pdu, 0)
    end = p + ln
    while p < end:
        tag, v, ln = tlv(pdu, p)
        if tag == 0xA2:                                   # seqASDU
            q, qend = v, v + ln
            while q < qend:
                _, a, aln = tlv(pdu, q)                   # ASDU
                r, rend, sid, cnt = a, a + aln, b"", None
                while r < rend:
                    t2, v2, l2 = tlv(pdu, r)
                    if t2 == 0x80:
                        sid = pdu[v2:v2 + l2]
                    elif t2 == 0x82:
                        cnt = int.from_bytes(pdu[v2:v2 + l2], "big")
                        break
                    r = v2 + l2
                out.append((sid, cnt))
                q = a + aln
            break
        p = v + ln
    return out


def run_features(args):
    """Variables de red por ventana (índice = número de ventana) de una ejecución."""
    cap, t0_utc, n_win = args
    n = n_win + 1
    c = {k: np.zeros(n) for k in ("sv_frames", "sv_smpcnt_anom", "goose_frames", "goose_st_changes",
                                  "goose_seq_anom", "arp_frames", "icmp_frames", "tcp_syn")}
    sv_prev, go_prev = {}, {}
    for ts, pkt in blocks(cap):
        w = int(np.floor((ts - t0_utc) / WIN + 1e-9))
        if w < 0 or w >= n or len(pkt) < 14:
            continue
        try:
            et, off = struct.unpack_from(">H", pkt, 12)[0], 14
            while et == ET_VLAN:
                et, off = struct.unpack_from(">H", pkt, off + 2)[0], off + 4
            if et == ET_SV:
                c["sv_frames"][w] += 1
                appid = pkt[off:off + 2]
                for sid, cnt in sv_fields(pkt[off + 8:]):
                    key = (appid, sid)
                    p = sv_prev.get(key)
                    if p is not None and cnt != p + 1 and not (cnt == 0 and p >= 3999):
                        c["sv_smpcnt_anom"][w] += 1
                    sv_prev[key] = cnt
            elif et == ET_GOOSE:
                c["goose_frames"][w] += 1
                ref, st, sq = goose_fields(pkt[off + 8:])
                key = (pkt[off:off + 2], ref)
                p = go_prev.get(key)
                if p is not None and st is not None and sq is not None:
                    if st != p[0]:
                        c["goose_st_changes"][w] += 1
                    if not ((st == p[0] and sq == p[1] + 1) or (st == p[0] + 1 and sq == 0)):
                        c["goose_seq_anom"][w] += 1
                go_prev[key] = (st, sq)
            elif et == ET_ARP:
                c["arp_frames"][w] += 1
            elif et == ET_IP:
                ihl, proto = (pkt[off] & 0x0F) * 4, pkt[off + 9]
                if proto == 1:
                    c["icmp_frames"][w] += 1
                elif proto == 6:
                    fl = pkt[off + ihl + 13]
                    if fl & 0x02 and not fl & 0x10:
                        c["tcp_syn"][w] += 1
        except (struct.error, IndexError):
            continue
    f = pd.DataFrame(c)
    for k in ("tcp_syn", "arp_frames", "goose_seq_anom"):
        f[f"{k}_1s"] = f[k].rolling(ROLL, min_periods=1).sum()
    return f[NET].iloc[:n_win]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="carpeta que contiene Scenarios/ (dataset descomprimido)")
    ap.add_argument("--data", required=True, help="salida de 10_tud_prepare.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    root = next(Path(args.raw).rglob("Scenarios"))
    data = Path(args.data)
    df = pd.read_parquet(data / "data.parquet")
    df["w"] = np.round(df["t_start"] / WIN).astype(int)

    jobs, runs = [], []
    for run, g in df.groupby("run", sort=False):
        run_dir = root / run
        caps = [p for p in run_dir.glob("*.pcapng") if "attacker" not in p.name]
        if len(caps) != 1:
            raise SystemExit(f"{run}: se esperaba una captura del vIED y hay {len(caps)}")
        rscad = next(run_dir.glob("*_rscad.csv"))
        t0 = pd.Timestamp(pd.read_csv(rscad, nrows=1)["formatted_datetime"].iloc[0]).timestamp()
        jobs.append((str(caps[0]), t0, int(g["w"].max()) + 1))
        runs.append(run)

    parts = []
    with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
        for run, f in zip(runs, ex.map(run_features, jobs)):
            f["run"], f["w"] = run, np.arange(len(f))
            parts.append(f)
            print(f"  {run:<60} SV/ventana {f['sv_frames'].median():5.0f} | GOOSE incoh. "
                  f"{int(f['goose_seq_anom'].sum()):4d} | SYN {int(f['tcp_syn'].sum()):5d}", flush=True)
    net = pd.concat(parts, ignore_index=True)
    out_df = df.merge(net, on=["run", "w"], how="left", validate="one_to_one").drop(columns="w")
    miss = int(out_df[NET].isna().any(axis=1).sum())
    if miss:
        raise SystemExit(f"{miss} ventanas sin variables de red")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out / "data.parquet", index=False)
    shutil.copy(data / "runs.csv", out / "runs.csv")
    meta = json.loads((data / "meta.json").read_text())
    meta["net_features"] = NET
    meta["n_windows"] = len(out_df)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    s = out_df.groupby(np.where(out_df["event"] == "Attack", out_df["family"], out_df["event"]))[NET].mean()
    print("\nmedia por clase:\n" + s.round(2).T.to_string())
    print(f"\n{len(out_df):,} ventanas con {len(NET)} variables de red en {out}")


if __name__ == "__main__":
    main()
