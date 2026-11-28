"""IEEE European Low Voltage Test Feeder (IEEE PES, 906 buses, 55 single-phase loads), read from the published
OpenDSS files in network/european_lv/, and rebuilt in this package's modelling style:

* explicit neutral conductor (4-wire lines, no Kron reduction),
* Dyn transformer with the LV star point earthed through `neutral_ground_ohm`,
* optional neutral re-earthing at every customer connection point (`reearth_ohm`, PME style),
* single-phase loads connected phase-to-neutral.

The published linecodes give only sequence data (R1, X1, R0, X0). For a single-phase load the zero-sequence loop
of the Kron-reduced reference is (2 Z1 + Z0) / 3 = Z1 + (Z0 - Z1) / 3, so the explicit-neutral model uses phase
conductors with Z1 and a neutral conductor with Zn = (Z0 - Z1) / 3 and no mutual terms. With the neutral earthed
only at the transformer this is algebraically identical to the reference; re-earthing makes it differ slightly
(part of the neutral current returns through earth). Where Z0 <= Z1 (3 linecodes) the neutral impedance is
floored at a small positive value; the size of that effect is reported by the cross-check (crosscheck_eu.py).
"""
import re
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NET_DIR = ROOT / "network" / "european_lv"
ZN_FLOOR_OHM_PER_KM = 0.001


def _kv(line):
    return {k.lower(): v for k, v in re.findall(r"(\w+)=(\[[^\]]*\]|\([^)]*\)|[^\s]+)", line)}


def read_network(net_dir=NET_DIR):
    d = Path(net_dir)
    linecodes = {}
    for ln in (d / "LineCode.txt").read_text().splitlines():
        if not ln.strip().lower().startswith("new linecode"):
            continue
        name = ln.split()[1].split(".", 1)[1]
        p = _kv(ln)
        linecodes[name] = {k: float(p[k]) for k in ("r1", "x1", "r0", "x0")}
    lines = []
    for ln in (d / "Lines.txt").read_text().splitlines():
        if not ln.strip().lower().startswith("new line"):
            continue
        p = _kv(ln)
        lines.append({"name": ln.split()[1].split(".", 1)[1], "bus1": p["bus1"], "bus2": p["bus2"],
                      "linecode": p["linecode"], "length_m": float(p["length"])})
    shapes = {}
    for ln in (d / "LoadShapes.txt").read_text().splitlines():
        m = re.search(r"Loadshape\.(\w+).*file=([^)]+)\)", ln, re.I)
        if m:
            shapes[m.group(1)] = m.group(2)
    loads = []
    for ln in (d / "Loads.txt").read_text().splitlines():
        if not ln.strip().lower().startswith("new load"):
            continue
        p = _kv(ln)
        bus, ph = p["bus1"].split(".")
        loads.append({"name": ln.split()[1].split(".", 1)[1], "bus": bus, "phase": int(ph) - 1,
                      "kv": float(p["kv"]), "pf": float(p["pf"]), "shape_file": shapes[p["yearly"]]})
    tx = _kv((d / "Transformers.txt").read_text())
    master = (d / "Master.dss").read_text()
    src = _kv(re.search(r"Edit Vsource\.Source[^\n]*", master, re.I).group(0))
    return {"dir": d, "linecodes": linecodes, "lines": lines, "loads": loads,
            "source": {"basekv": float(src["basekv"]), "pu": float(src["pu"]), "isc3": float(src["isc3"]),
                       "isc1": float(src["isc1"])},
            "transformer": {"kva": float(tx["kvas"].strip("[]").split()[0]), "xhl": float(tx["xhl"]),
                            "kvs": [float(x) for x in tx["kvs"].strip("[]").split()]}}


def load_profiles(net, which=None):
    """Published 1-min daily profiles (kW) of the 55 loads, or of profile numbers `which` (1..100)."""
    if which is None:
        files = [net["dir"] / l["shape_file"] for l in net["loads"]]
    else:
        files = [net["dir"] / "Daily_1min_100profiles" / f"load_profile_{i}.txt" for i in which]
    return np.array([np.loadtxt(f) for f in files])


def available_profiles(net):
    return sorted(int(re.search(r"(\d+)", p.name).group(1))
                  for p in (net["dir"] / "Daily_1min_100profiles").glob("load_profile_*.txt"))


def path_lengths(net):
    """Line length (m) from the transformer LV bus '1' to every bus."""
    adj = defaultdict(list)
    for l in net["lines"]:
        adj[l["bus1"]].append((l["bus2"], l["length_m"]))
        adj[l["bus2"]].append((l["bus1"], l["length_m"]))
    dist, q = {"1": 0.0}, deque(["1"])
    while q:
        b = q.popleft()
        for nb, L in adj[b]:
            if nb not in dist:
                dist[nb] = dist[b] + L
                q.append(nb)
    return dist


def neutral_impedance(lc):
    rn = max((lc["r0"] - lc["r1"]) / 3, ZN_FLOOR_OHM_PER_KM)
    xn = max((lc["x0"] - lc["x1"]) / 3, ZN_FLOOR_OHM_PER_KM)
    return rn, xn


def dss_commands(net, *, kva, pct_r, pct_x, kv_lv, pct_noload=0.0, src_pu, isc3, isc1, neutral_ground_ohm, reearth_ohm,
                 load_slots, load_kv, load_model):
    """OpenDSS script of the explicit-neutral model. load_slots: list of (name, bus, phase0)."""
    kv_hv = net["source"]["basekv"]
    cmds = ["clear", "set DefaultBaseFrequency=50",
            f"new circuit.eulv basekv={kv_hv} pu={src_pu} phases=3 bus1=SourceBus isc3={isc3} isc1={isc1}",
            f"new transformer.tr1 phases=3 windings=2 buses=[SourceBus 1.1.2.3.4] conns=[delta wye] "
            f"kvs=[{kv_hv} {kv_lv}] kvas=[{kva} {kva}] %rs=[{pct_r / 2} {pct_r / 2}] xhl={pct_x} %noloadloss={pct_noload}",
            f"new reactor.ng phases=1 bus1=1.4 bus2=1.0 r={neutral_ground_ohm} x=0"]
    for name, lc in net["linecodes"].items():
        rn, xn = neutral_impedance(lc)
        r, x = lc["r1"], lc["x1"]
        cmds.append(f"new linecode.{name} nphases=4 units=km "
                    f"rmatrix=[{r} | 0 {r} | 0 0 {r} | 0 0 0 {rn}] xmatrix=[{x} | 0 {x} | 0 0 {x} | 0 0 0 {xn}] "
                    f"cmatrix=[0 | 0 0 | 0 0 0 | 0 0 0 0]")
    for l in net["lines"]:
        cmds.append(f"new line.{l['name']} phases=4 bus1={l['bus1']}.1.2.3.4 bus2={l['bus2']}.1.2.3.4 "
                    f"linecode={l['linecode']} length={l['length_m']} units=m")
    if reearth_ohm:
        for b in sorted({ld["bus"] for ld in net["loads"]}, key=lambda s: int(s)):
            cmds.append(f"new reactor.re_{b} phases=1 bus1={b}.4 bus2={b}.0 r={reearth_ohm} x=0")
    for name, bus, ph in load_slots:
        cmds.append(f"new load.{name} phases=1 bus1={bus}.{ph + 1}.4 kv={load_kv} kw=0 pf={load_model['pf']} "
                    f"model=1 vminpu={load_model['vminpu']} vmaxpu={load_model['vmaxpu']}")
    cmds += [f"set voltagebases=[{kv_hv} {kv_lv}]", "calcvoltagebases", "set mode=snapshot",
             "set controlmode=off", "set maxiterations=100"]
    return cmds


class VoltageReader:
    """Vectorised reading of node voltages and of every line's phase and neutral current from one
    AllBusVolts call (the explicit-neutral linecodes are diagonal, so I = dV / Z per conductor)."""

    def __init__(self, dss, net, buses_rows):
        names = [n.lower() for n in dss.Circuit.AllNodeNames()]
        idx = {n: i for i, n in enumerate(names)}
        self.idx = idx
        self.rows = buses_rows
        self.vi = np.array([[idx[f"{b}.{c}"] for c in (1, 2, 3, 4)] for b in buses_rows])
        lc = net["linecodes"]
        a, b, z = [], [], []
        for l in net["lines"]:
            L = l["length_m"] / 1000
            c = lc[l["linecode"]]
            rn, xn = neutral_impedance(c)
            a.append([idx[f"{l['bus1']}.{k}"] for k in (1, 2, 3, 4)])
            b.append([idx[f"{l['bus2']}.{k}"] for k in (1, 2, 3, 4)])
            z.append([complex(c["r1"], c["x1"]) * L] * 3 + [complex(rn, xn) * L])
        self.la, self.lb, self.lz = np.array(a), np.array(b), np.array(z)

    def volts(self, dss):
        v = np.array(dss.Circuit.AllBusVolts())
        return v[0::2] + 1j * v[1::2]

    def line_currents(self, v):
        return (v[self.la] - v[self.lb]) / self.lz          # [line, conductor] complex A

    def line_losses_kw(self, i_line):
        p = (np.abs(i_line) ** 2 * self.lz.real)
        return p[:, :3].sum() / 1000, p[:, 3].sum() / 1000
