"""Primary engine: OpenDSS (via opendssdirect.py) model of a Dyn transformer and 3-phase 4-wire feeder
with an explicit neutral conductor (no Kron reduction)."""
import numpy as np
import opendssdirect as dss

from .engine_common import dead_result, load_table, pack

NAME = "opendss"


class Engine:
    name = NAME

    def __init__(self, cfg, nodes):
        self.cfg = cfg
        t = cfg["transformer"]
        self.v_ph = t["kv_lv"] * 1000 / np.sqrt(3)
        self.i_rated = t["kva"] * 1000 / (3 * self.v_ph)
        self.slots = load_table(cfg, nodes)
        self.slot_index = {k: i for i, (k, _, _) in enumerate(self.slots)}
        self.r_seg = cfg["feeder"]["r_ohm_per_km"] * cfg["feeder"]["segment_length_m"] / 1000
        self._build()
        self.open_phases = set()
        self.tx_out = False
        self.fault = None

    def _cmd(self, c):
        dss.Text.Command(c)
        err = dss.Error.Description()
        if err:
            raise RuntimeError(f"{c}: {err}")

    def _build(self):
        c, t, f = self.cfg, self.cfg["transformer"], self.cfg["feeder"]
        r, xs, xm = f["r_ohm_per_km"], f["x_self_ohm_per_km"], f["x_mutual_ohm_per_km"]
        rmat = f"[{r} | 0 {r} | 0 0 {r} | 0 0 0 {r}]"
        xmat = f"[{xs} | {xm} {xs} | {xm} {xm} {xs} | {xm} {xm} {xm} {xs}]"
        L = f["segment_length_m"] / 1000
        cmds = [
            "clear",
            f"new circuit.lv basekv={t['kv_hv']} pu=1.0 phases=3 bus1=src mvasc3={c['source']['mva_sc3']} mvasc1={c['source']['mva_sc3']}",
            f"new transformer.tx phases=3 windings=2 buses=[src lv.1.2.3.4] conns=[delta wye] "
            f"kvs=[{t['kv_hv']} {t['kv_lv']}] kvas=[{t['kva']} {t['kva']}] %rs=[{t['pct_r']/2} {t['pct_r']/2}] "
            f"xhl={t['pct_x']} %noloadloss={t['pct_noload']}",
            f"new reactor.ng phases=1 bus1=lv.4 bus2=lv.0 r={t['neutral_ground_ohm']} x=0",
            f"new linecode.lc4 nphases=4 units=km rmatrix={rmat} xmatrix={xmat} cmatrix=[0|0 0|0 0 0|0 0 0 0]",
            f"new line.head phases=4 bus1=lv.1.2.3.4 bus2=b1.1.2.3.4 linecode=lc4 length={L} units=km",
            f"new line.s2 phases=4 bus1=b1.1.2.3.4 bus2=b2.1.2.3.4 linecode=lc4 length={L} units=km",
            f"new line.s3 phases=4 bus1=b2.1.2.3.4 bus2=b3.1.2.3.4 linecode=lc4 length={L} units=km",
            f"new reactor.re phases=1 bus1=b3.4 bus2=b3.0 r={f['remote_earth_ohm']} x=0",
        ]
        kv = t["kv_lv"] / np.sqrt(3)
        self.load_names = []
        for i, (key, bus, p) in enumerate(self.slots):
            name = f"ld{i}"
            cmds.append(f"new load.{name} phases=1 bus1={bus}.{p+1}.4 kv={kv:.4f} kw=0 pf={c['load_pf']} "
                        f"model=1 vminpu=0.7 vmaxpu=1.3")
            self.load_names.append(name)
        cmds += ["set voltagebases=[11 0.4]", "calcvoltagebases", "set mode=snapshot", "set controlmode=off",
                 "set maxiterations=50"]
        for cmd in cmds:
            self._cmd(cmd)
        self._last_kw = np.full(len(self.slots), -1.0)

    # ---------------------------------------------------------------- disturbances / protection state
    def set_source_pu(self, pu):
        dss.Vsources.First()
        dss.Vsources.PU(float(pu))

    def set_open_phases(self, phases):
        phases = set(phases)
        if phases == self.open_phases:
            return
        for p in range(3):
            self._cmd(f"{'open' if p in phases else 'close'} line.head term=1 {p+1}")
        self.open_phases = phases

    def set_tx_out(self, out):
        if out == self.tx_out:
            return
        self._cmd(f"{'disable' if out else 'enable'} transformer.tx")
        self.tx_out = out

    def set_fault(self, fault):
        """fault: None or dict(kind='pn'|'pp', bus, phases=[p] or [p,q], r_ohm)."""
        made = getattr(self, "_fault_made", False)
        if made:
            self._cmd("disable fault.f1")
        self.fault = fault
        if fault is None:
            return
        ph = fault["phases"]
        if fault["kind"] == "pn":
            b1, b2 = f"{fault['bus']}.{ph[0]+1}", f"{fault['bus']}.4"
        else:
            b1, b2 = f"{fault['bus']}.{ph[0]+1}", f"{fault['bus']}.{ph[1]+1}"
        if made:
            self._cmd(f"edit fault.f1 bus1={b1} bus2={b2} r={fault['r_ohm']} enabled=yes")
        else:
            self._cmd(f"new fault.f1 phases=1 bus1={b1} bus2={b2} r={fault['r_ohm']}")
            self._fault_made = True

    # ---------------------------------------------------------------- solve
    def solve(self, kw):
        """kw: array of kW per load slot. Returns a dict of measured / calculated quantities."""
        if self.tx_out:
            return dead_result(self)
        changed = np.nonzero(kw != self._last_kw)[0]
        for i in changed:
            dss.Loads.Name(self.load_names[i])
            dss.Loads.kW(float(kw[i]))
        self._last_kw = kw.copy()
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            # rare with a floating (open) phase conductor: retry with more iterations, then Newton
            self.n_retries = getattr(self, "n_retries", 0) + 1
            self._cmd("set maxiterations=500")
            dss.Solution.Solve()
            if not dss.Solution.Converged():
                self._cmd("set algorithm=newton")
                dss.Solution.Solve()
                self._cmd("set algorithm=normal")
            self._cmd("set maxiterations=50")
            if not dss.Solution.Converged():
                raise RuntimeError("OpenDSS power flow did not converge")
        dss.Circuit.SetActiveElement("Line.head")
        cur = np.array(dss.CktElement.Currents()[:8]).reshape(4, 2)
        i_head = cur[:, 0] + 1j * cur[:, 1]
        p_line_loss = dss.CktElement.Losses()[0]
        i_n_seg = [abs(i_head[3])]
        for ln in ("Line.s2", "Line.s3"):
            dss.Circuit.SetActiveElement(ln)
            cur = np.array(dss.CktElement.Currents()[:8]).reshape(4, 2)
            i_n_seg.append(abs(cur[3, 0] + 1j * cur[3, 1]))
            p_line_loss += dss.CktElement.Losses()[0]
        dss.Circuit.SetActiveElement("Transformer.tx")
        p_tx_loss = dss.CktElement.Losses()[0]
        pw = np.array(dss.CktElement.Powers())
        nc = dss.CktElement.NumConductors()
        p_in, q_in = pw[0:2 * nc:2].sum(), pw[1:2 * nc:2].sum()
        vpn = np.zeros((3, 3))
        vb3 = None
        for b, bus in enumerate(("b1", "b2", "b3")):
            dss.Circuit.SetActiveBus(bus)
            v = np.array(dss.Bus.Voltages()).reshape(-1, 2)
            v = v[:, 0] + 1j * v[:, 1]
            nodes = list(dss.Bus.Nodes())
            vn = v[nodes.index(4)]
            vc = np.array([v[nodes.index(k)] if k in nodes else 0j for k in (1, 2, 3)]) - vn
            vpn[b] = np.abs(vc) / self.v_ph
            if bus == "b3":
                vb3, vn_end = vc, abs(vn)
        i_fault = 0.0
        if self.fault is not None:
            dss.Circuit.SetActiveElement("Fault.f1")
            c = dss.CktElement.Currents()
            i_fault = abs(c[0] + 1j * c[1])
        p_n_loss = sum(i * i * self.r_seg for i in i_n_seg) / 1000
        return pack(self, i_head, p_in, q_in, p_tx_loss / 1000, p_line_loss / 1000, p_n_loss, vpn, vb3, vn_end, i_fault)

