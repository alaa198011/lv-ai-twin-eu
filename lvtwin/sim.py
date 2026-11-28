"""Lockstep simulation of the virtual plant (OpenDSS) with a control level attached through an interface.

Per 1 s step: plant events -> served power per node -> power flow -> thermal -> record -> controller.
Part 1 uses DirectInterface (exact values, commands applied at once). Part 2 uses cyber.CyberInterface
(virtual ESP32-S3 nodes, MQTT bus with delay / loss / outage, noisy measurements, switching failures)."""
import time

import numpy as np

from .controllers import ON, DEFERRED, SHED, TRANSFER, DEAD, Observation
from .thermal import Thermal


def node_rows(eng, nodes):
    """Row of each node's bus in the engine's V_pu (3-bus engines: b1..b3; European feeder: eng.bus_row)."""
    rows = getattr(eng, "_node_rows", None)
    if rows is None:
        bus_row = getattr(eng, "bus_row", None)
        rows = np.array([bus_row[n["bus"]] if bus_row else int(n["bus"][1]) - 1 for n in nodes])
        eng._node_rows = rows
    return rows


def make_engine(cfg, nodes, engine="auto"):
    if cfg.get("network", {}).get("type") == "european_lv":
        from . import engine_eu
        return engine_eu.Engine(cfg, nodes)
    if engine in ("auto", "opendss"):
        try:
            from . import engine_dss
            return engine_dss.Engine(cfg, nodes)
        except ImportError:
            if engine == "opendss":
                raise
    from . import engine_np
    return engine_np.Engine(cfg, nodes)


class Plant:
    """The simulated reality. Controllers never read it directly in Part 2."""

    def __init__(self, cfg, scn, engine="auto"):
        self.cfg, self.scn = cfg, scn
        self.nodes = scn["nodes"]
        self.N = len(self.nodes)
        self.eng = make_engine(cfg, self.nodes, engine)
        self.i_rated = self.eng.i_rated
        self.v_ph = self.eng.v_ph
        self.amp_per_kw = 1000 / (self.v_ph * cfg["load_pf"]) / self.i_rated
        self.dt = scn["dt_s"]
        self.status = np.full(self.N, ON)
        self.phase = np.array([n["home_phase"] for n in self.nodes])
        self.transfer_left = np.zeros(self.N)
        self.pending_phase = self.phase.copy()
        self.backlog = np.zeros(self.N)
        self.served = np.zeros(self.N)
        self.open_phases, self.tx_out = set(), False
        self.protection_log = []
        self.action_log = []
        self.fault_sched = sorted(scn["faults"], key=lambda f: f["t_s"])
        self.restore_at = []      # (t, what)
        self.res = None
        n = len(scn["t"])
        self.rec = {k: np.zeros(n) for k in (
            "IA", "IB", "IC", "IN", "S", "P", "Q", "loss_tx", "loss_line", "loss_n", "VUF", "theta_o", "theta_h",
            "vmin", "vmax", "src_pu", "evt_kw", "I_fault")}
        self.rec_status = np.zeros((n, self.N), np.int8)
        self.rec_phase = np.zeros((n, self.N), np.int8)
        self.rec_served = np.zeros((n, self.N), np.float32)
        self.rec_vnode = np.zeros((n, self.N), np.float32)
        self.acc = dict(deferred=0.0, recovered=0.0, unserved=0.0, interrupted=0.0, fault_unserved=0.0)
        self.thermal = None
        self.ageing_rate = np.zeros(n)
        self.unsafe_fault_actions = 0
        self.dead = np.zeros(3, bool)

    # ---------------------------------------------------------------- physical actions (called by interfaces)
    def apply(self, j, action, to=None, t=0.0, fail=False):
        """Execute a switching action at node j. Returns True if executed."""
        if fail:
            return False
        st = self.status[j]
        target = to if action == "move" else self.phase[j]
        if action in ("restore", "move") and getattr(self, "dead", np.zeros(3, bool))[target]:
            self.unsafe_fault_actions += 1
        if action == "defer" and st == ON:
            self.status[j] = DEFERRED
        elif action == "shed" and st == ON:
            self.status[j] = SHED
        elif action == "restore" and st in (DEFERRED, SHED):
            self.status[j] = ON
        elif action == "move" and st == ON and to is not None and to != self.phase[j]:
            self.status[j] = TRANSFER
            self.pending_phase[j] = to
            self.transfer_left[j] = self.cfg["phase_change"]["break_before_make_s"]
        elif action == "transfer_fail_close" and st == ON:
            # break succeeded but make failed: node retries closing onto its old phase after `to` seconds
            self.status[j] = TRANSFER
            self.pending_phase[j] = self.phase[j]
            self.transfer_left[j] = to
        else:
            return False
        self.action_log.append((t, j, action, to))
        return True

    # ---------------------------------------------------------------- one step
    def step(self, k):
        t = self.scn["t"][k]
        dt, h = self.dt, self.dt / 3600
        eng = self.eng
        # protection and repairs
        fault_now = None
        while self.fault_sched and self.fault_sched[0]["t_s"] <= t:
            f = self.fault_sched.pop(0)
            fault_now = f
        for item in list(self.restore_at):
            if item[0] <= t:
                self.restore_at.remove(item)
                if item[1] == "tx":
                    self.tx_out = False
                else:
                    self.open_phases -= set(item[1])
                self.protection_log.append({"t_s": t, "event": "repaired_reclosed", "what": str(item[1])})
        eng.set_source_pu(self.scn["src_pu"][k])
        if fault_now is not None and fault_now["kind"] == "tx":
            self.tx_out = True
            self.restore_at.append((t + fault_now["repair_s"], "tx"))
            self.protection_log.append({"t_s": t, "event": "transformer_fault_tripped", "I_fault_A": float("nan")})
        eng.set_open_phases(self.open_phases)
        eng.set_tx_out(self.tx_out)
        if fault_now is not None and fault_now["kind"] in ("pn", "pp"):
            eng.set_fault(fault_now)
        dead = np.zeros(3, bool)
        if self.tx_out:
            dead[:] = True
        for p in self.open_phases:
            dead[p] = True
        # served power
        d = self.scn["demand"][k]
        served = np.zeros(self.N)
        extra = self.cfg["level1"]["flex_recovery_extra_frac"]
        for j in range(self.N):
            st = self.status[j]
            if dead[self.phase[j]] and st != TRANSFER:
                self.acc["fault_unserved"] += d[j] * h
                if st == DEFERRED:
                    self.backlog[j] += d[j] * h
                    self.acc["deferred"] += d[j] * h
                continue
            if st == TRANSFER:
                self.acc["interrupted"] += d[j] * h
            elif st == SHED:
                self.acc["unserved"] += d[j] * h
            elif st == DEFERRED:
                self.acc["deferred"] += d[j] * h
                self.backlog[j] += d[j] * h
            else:
                p = d[j]
                if self.backlog[j] > 0:
                    rec = min(extra * self.nodes[j]["kw"], self.backlog[j] / h)
                    p += rec
                    self.backlog[j] -= rec * h
                    self.acc["recovered"] += rec * h
                served[j] = p
        self.served = served
        kw = np.zeros(len(eng.slots))
        for j in range(self.N):
            if served[j] > 0:
                kw[eng.slot_index[(j, int(self.phase[j]))]] = served[j]
        for p in range(3):
            if not dead[p]:
                kw[eng.slot_index[("evt", p)]] = self.scn["evt_kw"][k, p]
        r = eng.solve(kw)
        if fault_now is not None and fault_now["kind"] in ("pn", "pp"):
            # independent protection: fuse (phase-to-neutral) or feeder breaker (phase-to-phase), cleared within the step
            i_f = r["I_fault_A"]
            if fault_now["kind"] == "pn":
                opened = fault_now["phases"]
                dev = "feeder fuse"
            else:
                opened = [0, 1, 2]
                dev = "feeder circuit breaker"
            self.protection_log.append({"t_s": t, "event": f"{fault_now['kind']}_fault_cleared_by_{dev}",
                                        "I_fault_A": round(float(i_f), 1), "phases_opened": opened})
            self.open_phases |= set(opened)
            self.restore_at.append((t + fault_now["repair_s"], tuple(opened)))
            eng.set_fault(None)
        self.res = r
        i_pu = r["I"] / self.i_rated
        k_eq, k_max = float(np.sqrt(np.mean(i_pu ** 2))), float(i_pu.max())
        if self.thermal is None:
            self.thermal = Thermal(self.cfg["thermal"], self.scn["ambient"][0], k_eq, k_max)
        th_o, th_h, v = self.thermal.step(dt, k_eq, k_max, self.scn["ambient"][k])
        R = self.rec
        R["IA"][k], R["IB"][k], R["IC"][k] = r["I"]
        R["IN"][k], R["S"][k], R["P"][k], R["Q"][k] = r["I_N"], r["S_in_kVA"], r["P_in_kW"], r["Q_in_kvar"]
        R["loss_tx"][k], R["loss_line"][k], R["loss_n"][k] = r["loss_tx_kW"], r["loss_line_kW"], r["loss_neutral_kW"]
        R["VUF"][k], R["theta_o"][k], R["theta_h"][k] = r["VUF_pct"], th_o, th_h
        R["src_pu"][k], R["evt_kw"][k], R["I_fault"][k] = self.scn["src_pu"][k], self.scn["evt_kw"][k].sum(), r["I_fault_A"]
        vp = r["V_pu"]
        live = vp[vp > 0.3]
        R["vmin"][k] = live.min() if live.size else 0
        R["vmax"][k] = live.max() if live.size else 0
        self.ageing_rate[k] = v
        st = self.status.copy()
        st[dead[self.phase] & (st != TRANSFER)] = DEAD
        self.rec_status[k] = st
        self.rec_phase[k] = self.phase
        self.rec_served[k] = served
        bus_idx = node_rows(self.eng, self.nodes)
        self.rec_vnode[k] = vp[bus_idx, self.phase]
        self.dead = dead
        # advance break-before-make transfers
        for j in np.nonzero(self.status == TRANSFER)[0]:
            self.transfer_left[j] -= dt
            if self.transfer_left[j] <= 0:
                self.status[j] = ON
                self.phase[j] = self.pending_phase[j]
        return r


class DirectInterface:
    """Part 1: the controller reads exact simulated values and its commands are applied immediately."""
    mode = "P1"

    def __init__(self, plant):
        self.plant = plant
        self.events = []
        self.stats = {}

    def observe(self, k):
        p = self.plant
        r = p.res
        last = getattr(self, "_last_kw", None)
        if last is None:
            last = np.array([n["kw"] for n in p.nodes]) * 0.5
        on = p.served > 0
        last = np.where(on, p.served, last)
        self._last_kw = last
        return Observation(t=p.scn["t"][k], I_pu=r["I"] / p.i_rated, V_pu=r["V_pu"][0], I_N_A=r["I_N"],
                           node_kw=last.copy(), node_age_s=np.zeros(p.N), status=p.status.copy(),
                           phase=p.phase.copy(), pending=np.zeros(p.N, bool), ambient_C=p.scn["ambient"][k])

    def send(self, k, cmds, obs):
        for c in cmds:
            ok = self.plant.apply(c["node"], c["action"], c.get("to"), t=obs.t)
            self.events.append({"t_s": obs.t, "node": self.plant.nodes[c["node"]]["id"], "action": c["action"],
                                "to": c.get("to", ""), "reason": c.get("reason", ""), "executed": ok,
                                "I_A": round(obs.I_pu[0], 3), "I_B": round(obs.I_pu[1], 3), "I_C": round(obs.I_pu[2], 3)})

    def tick(self, k):
        pass


def run(cfg, scn, controller, interface_factory, engine="auto", progress=False):
    plant = Plant(cfg, scn, engine)
    iface = interface_factory(plant)
    if hasattr(controller, "attach"):
        controller.attach(iface)
    n = len(scn["t"])
    t0 = time.perf_counter()
    for k in range(n):
        plant.step(k)
        iface.tick(k)
        obs = iface.observe(k)
        cmds = controller.step(obs)
        if iface.mode == "P2":
            iface.send(k, cmds, obs, controller)
        elif cmds:
            iface.send(k, cmds, obs)
    wall = time.perf_counter() - t0
    return plant, iface, wall
