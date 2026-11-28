"""Fallback engine: a small numpy nodal solver for the same 3-phase 4-wire circuit.

Used only if OpenDSS (opendssdirect.py) cannot be installed. It models the transformer and MV source
as a per-phase Thevenin source behind the transformer leakage impedance (valid for Dyn: LV zero-sequence
current circulates in the delta, so every sequence sees the leakage impedance), the 4x4 coupled line
segments, the two neutral earths and constant-power loads (constant impedance below 0.7 pu, as in OpenDSS
model=1 with vminpu=0.7). tests/test_engines.py checks it against OpenDSS to within about 1 %.
"""
import numpy as np

from .engine_common import dead_result, load_table, pack

NAME = "numpy"
BUSES = ["lv", "b1", "b2", "b3"]


class Engine:
    name = NAME

    def __init__(self, cfg, nodes):
        self.cfg = cfg
        t, f = cfg["transformer"], cfg["feeder"]
        self.v_ph = t["kv_lv"] * 1000 / np.sqrt(3)
        self.i_rated = t["kva"] * 1000 / (3 * self.v_ph)
        self.slots = load_table(cfg, nodes)
        self.slot_index = {k: i for i, (k, _, _) in enumerate(self.slots)}
        zb = t["kv_lv"] ** 2 / (t["kva"] / 1000)
        z_src = 1j * t["kv_lv"] ** 2 / cfg["source"]["mva_sc3"]
        self.z_s = (t["pct_r"] + 1j * t["pct_x"]) / 100 * zb + z_src
        self.p_noload_kw = t["kva"] * t["pct_noload"] / 100
        L = f["segment_length_m"] / 1000
        r, xs, xm = f["r_ohm_per_km"], f["x_self_ohm_per_km"], f["x_mutual_ohm_per_km"]
        self.z_line = (np.eye(4) * r + 1j * (np.eye(4) * xs + (1 - np.eye(4)) * xm)) * L
        self.r_seg = r * L
        self.r_ng, self.r_re = t["neutral_ground_ohm"], f["remote_earth_ohm"]
        self.pf = cfg["load_pf"]
        self.tanphi = np.tan(np.arccos(self.pf))
        self.src_pu = 1.0
        self.open_phases = set()
        self.tx_out = False
        self.fault = None
        self.slot_bus = np.array([BUSES.index(b) for _, b, _ in self.slots])
        self.slot_ph = np.array([p for _, _, p in self.slots])
        self._v = None
        self._build_y()

    def _idx(self, bus, cond):
        return 4 * bus + cond

    def _build_y(self):
        n = 16
        Y = np.zeros((n, n), complex)
        ys = 1 / self.z_s
        for p in range(3):
            Y[p, p] += ys
        Y[3, 3] += 1 / self.r_ng
        Y[15, 15] += 1 / self.r_re
        for seg in range(3):
            conds = [c for c in range(4) if not (seg == 0 and c in self.open_phases)]
            zl = self.z_line[np.ix_(conds, conds)]
            yl = np.linalg.inv(zl)
            a = [self._idx(seg, c) for c in conds]
            b = [self._idx(seg + 1, c) for c in conds]
            Y[np.ix_(a, a)] += yl
            Y[np.ix_(b, b)] += yl
            Y[np.ix_(a, b)] -= yl
            Y[np.ix_(b, a)] -= yl
        if self.fault is not None:
            fb = BUSES.index(self.fault["bus"])
            i1 = self._idx(fb, self.fault["phases"][0])
            i2 = self._idx(fb, 3) if self.fault["kind"] == "pn" else self._idx(fb, self.fault["phases"][1])
            yf = 1 / self.fault["r_ohm"]
            Y[i1, i1] += yf
            Y[i2, i2] += yf
            Y[i1, i2] -= yf
            Y[i2, i1] -= yf
        # isolated nodes (open conductor with nothing attached) get a tiny shunt to keep Y invertible
        Y += np.eye(n) * 1e-9
        self.Yinv = np.linalg.inv(Y)

    def set_source_pu(self, pu):
        self.src_pu = float(pu)

    def set_open_phases(self, phases):
        phases = set(phases)
        if phases != self.open_phases:
            self.open_phases = phases
            self._build_y()

    def set_tx_out(self, out):
        self.tx_out = out

    def set_fault(self, fault):
        self.fault = fault
        self._build_y()

    def solve(self, kw):
        if self.tx_out:
            return dead_result(self)
        e = self.v_ph * self.src_pu * np.exp(-2j * np.pi / 3 * np.arange(3))
        i_src = np.zeros(16, complex)
        i_src[:3] = e / self.z_s
        s_load = np.zeros(16, complex)  # not used directly
        P = kw * 1000
        Q = P * self.tanphi
        S = P + 1j * Q
        ip = self._idx(self.slot_bus, self.slot_ph)
        inn = self._idx(self.slot_bus, 3)
        v = self.Yinv @ i_src if self._v is None else self._v
        for _ in range(60):
            vpn = v[ip] - v[inn]
            mag = np.abs(vpn)
            vbase = self.v_ph
            # constant power above 0.7 pu, constant impedance below
            scale = np.where(mag < 0.7 * vbase, (mag / (0.7 * vbase)) ** 2, 1.0)
            il = np.conj(S * scale / np.where(mag > 1e-6, vpn, 1))
            inj = i_src.copy()
            np.add.at(inj, ip, -il)
            np.add.at(inj, inn, il)
            v_new = self.Yinv @ inj
            if np.max(np.abs(v_new - v)) < 1e-6:
                v = v_new
                break
            v = v_new
        self._v = v
        i_head = (np.linalg.inv(self.z_line[np.ix_(*[[c for c in range(4) if c not in self.open_phases]] * 2)])
                  @ (v[[c for c in range(4) if c not in self.open_phases]] - v[[4 + c for c in range(4) if c not in self.open_phases]]))
        ih = np.zeros(4, complex)
        ih[[c for c in range(4) if c not in self.open_phases]] = i_head
        # segment currents and line losses
        line_loss, i_n_seg = 0.0, []
        for seg in range(3):
            conds = [c for c in range(4) if not (seg == 0 and c in self.open_phases)]
            zl = self.z_line[np.ix_(conds, conds)]
            a = [self._idx(seg, c) for c in conds]
            b = [self._idx(seg + 1, c) for c in conds]
            dv = v[a] - v[b]
            ic = np.linalg.solve(zl, dv)
            line_loss += np.real(np.vdot(ic, dv))  # sum(dv * conj(ic))
            i_n_seg.append(abs(ic[conds.index(3)]))
        i_ph = np.array([(e[p] - v[p]) / self.z_s for p in range(3)])
        s_in = np.sum(e * np.conj(i_ph)) / 1000
        tx_cu = np.sum(np.abs(i_ph) ** 2) * np.real(self.z_s) / 1000
        p_in = np.real(s_in) + self.p_noload_kw
        vpn = np.zeros((3, 3))
        for b in range(1, 4):
            vpn[b - 1] = np.abs(v[4 * b:4 * b + 3] - v[4 * b + 3]) / self.v_ph
        vb3 = v[12:15] - v[15]
        i_fault = 0.0
        if self.fault is not None:
            fb = BUSES.index(self.fault["bus"])
            i1 = self._idx(fb, self.fault["phases"][0])
            i2 = self._idx(fb, 3) if self.fault["kind"] == "pn" else self._idx(fb, self.fault["phases"][1])
            i_fault = abs((v[i1] - v[i2]) / self.fault["r_ohm"])
        n_loss = sum(i * i * self.r_seg for i in i_n_seg) / 1000
        return pack(self, ih, p_in, np.imag(s_in), tx_cu + self.p_noload_kw, line_loss / 1000, n_loss,
                    vpn, vb3, abs(v[15]), i_fault)
