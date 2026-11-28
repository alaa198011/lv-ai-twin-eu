"""OpenDSS engine for the IEEE European LV Test Feeder (906 buses, 55 customers), in the same explicit-neutral style
as engine_dss.py and with the same result dictionary, so sim.py, cyber.py, the controllers and metrics run on it
unchanged. Differences from the 3-bus engine:

* V_pu has one row per measured bus: row 0 is the transformer LV terminals (bus '1'), then one row per customer
  bus (Engine.bus_row maps a node's bus name to its row).
* VUF and the end-of-feeder neutral voltage are taken at the customer bus with the longest cable path.
* The uncontrollable event-load slots (case 7) sit at the farthest customer bus.
"""
import numpy as np
import opendssdirect as dss

from .engine_common import dead_result, pack
from .eu_network import VoltageReader, dss_commands, path_lengths, read_network

NAME = "opendss"          # same solver label as engine_dss so the run-identity checks accept it


def eu_load_table(cfg, nodes, far_bus):
    slots = []
    for j, n in enumerate(nodes):
        phs = [0, 1, 2] if n["supply"] == "3ph" else [n["home_phase"]]
        for p in phs:
            slots.append(((j, p), n["bus"], p))
    for p in range(3):
        slots.append((("evt", p), far_bus, p))
    return slots


class Engine:
    name = NAME

    def __init__(self, cfg, nodes):
        self.cfg = cfg
        t, nw = cfg["transformer"], cfg["network"]
        self.v_ph = t["kv_lv"] * 1000 / np.sqrt(3)
        self.i_rated = t["kva"] * 1000 / (3 * self.v_ph)
        self.net = read_network()
        dist = path_lengths(self.net)
        cust_buses = []
        for n in nodes:
            if n["bus"] not in cust_buses:
                cust_buses.append(n["bus"])
        self.far_bus = max(cust_buses, key=lambda b: dist[b])
        self.slots = eu_load_table(cfg, nodes, self.far_bus)
        self.slot_index = {k: i for i, (k, _, _) in enumerate(self.slots)}
        self.rows = ["1"] + cust_buses
        self.bus_row = {b: i for i, b in enumerate(self.rows)}
        self.far_row = self.bus_row[self.far_bus]
        self.load_names = [f"ld{i}" for i in range(len(self.slots))]
        cmds = dss_commands(self.net, kva=t["kva"], pct_r=t["pct_r"], pct_x=t["pct_x"], kv_lv=t["kv_lv"], pct_noload=t["pct_noload"],
                            src_pu=nw["source_pu"], isc3=nw["source_isc3_A"], isc1=nw["source_isc1_A"],
                            neutral_ground_ohm=t["neutral_ground_ohm"], reearth_ohm=nw["reearth_ohm"],
                            load_slots=[(nm, b, p) for nm, (_, b, p) in zip(self.load_names, self.slots)],
                            load_kv=round(t["kv_lv"] / np.sqrt(3), 4),
                            load_model={"pf": cfg["load_pf"], "vminpu": 0.7, "vmaxpu": 1.3})
        for c in cmds:
            self._cmd(c)
        self.reader = VoltageReader(dss, self.net, self.rows)
        self._last_kw = np.full(len(self.slots), -1.0)
        self.open_phases = set()
        self.tx_out = False
        self.fault = None

    def _cmd(self, c):
        dss.Text.Command(c)
        err = dss.Error.Description()
        if err:
            raise RuntimeError(f"{c[:160]}: {err}")

    def set_source_pu(self, pu):
        dss.Vsources.First()
        dss.Vsources.PU(float(pu) * self.cfg["network"]["source_pu"])

    def set_open_phases(self, phases):
        phases = set(phases)
        if phases == self.open_phases:
            return
        for p in range(3):
            self._cmd(f"{'open' if p in phases else 'close'} line.LINE1 term=1 {p + 1}")
        self.open_phases = phases

    def set_tx_out(self, out):
        if out == self.tx_out:
            return
        self._cmd(f"{'disable' if out else 'enable'} transformer.tr1")
        self.tx_out = out

    def set_fault(self, fault):
        made = getattr(self, "_fault_made", False)
        if made:
            self._cmd("disable fault.f1")
        self.fault = fault
        if fault is None:
            return
        bus = self.cfg["network"]["fault_bus_map"].get(fault["bus"], fault["bus"])
        ph = fault["phases"]
        b1 = f"{bus}.{ph[0] + 1}"
        b2 = f"{bus}.4" if fault["kind"] == "pn" else f"{bus}.{ph[1] + 1}"
        if made:
            self._cmd(f"edit fault.f1 bus1={b1} bus2={b2} r={fault['r_ohm']} enabled=yes")
        else:
            self._cmd(f"new fault.f1 phases=1 bus1={b1} bus2={b2} r={fault['r_ohm']}")
            self._fault_made = True

    def solve(self, kw):
        if self.tx_out:
            r = dead_result(self)
            r["V_pu"] = np.zeros((len(self.rows), 3))
            return r
        for i in np.nonzero(kw != self._last_kw)[0]:
            dss.Loads.Name(self.load_names[i])
            dss.Loads.kW(float(kw[i]))
        self._last_kw = kw.copy()
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            self.n_retries = getattr(self, "n_retries", 0) + 1
            self._cmd("set maxiterations=500")
            dss.Solution.Solve()
            if not dss.Solution.Converged():
                self._cmd("set algorithm=newton")
                dss.Solution.Solve()
                self._cmd("set algorithm=normal")
            self._cmd("set maxiterations=100")
            if not dss.Solution.Converged():
                raise RuntimeError("OpenDSS power flow did not converge")
        v = self.reader.volts(dss)
        il = self.reader.line_currents(v)
        i_head = il[0].copy()                            # LINE1 leaves the transformer LV bus
        for p in self.open_phases:
            i_head[p] = 0
        loss_ph, loss_n = self.reader.line_losses_kw(il)
        dss.Circuit.SetActiveElement("Transformer.tr1")
        p_tx_loss = dss.CktElement.Losses()[0] / 1000
        pw = np.array(dss.CktElement.Powers())
        nc = dss.CktElement.NumConductors()
        p_in, q_in = pw[0:2 * nc:2].sum(), pw[1:2 * nc:2].sum()
        vb = v[self.reader.vi]                           # [row, conductor 1..4]
        vc = vb[:, :3] - vb[:, 3:4]
        vpn = np.abs(vc) / self.v_ph
        i_fault = 0.0
        if self.fault is not None:
            dss.Circuit.SetActiveElement("Fault.f1")
            c = dss.CktElement.Currents()
            i_fault = abs(c[0] + 1j * c[1])
        return pack(self, i_head, p_in, q_in, p_tx_loss, loss_ph + loss_n, loss_n, vpn, vc[self.far_row],
                    abs(vb[self.far_row, 3]), i_fault)
