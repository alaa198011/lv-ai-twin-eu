"""Part 2 cyber-physical layer (virtual, in-process).

- Virtual ESP32-S3 nodes (Tier 2): meter their own power and voltage, publish one measurement per second,
  validate commands (expiry, eligibility, interlock, duplicates), drive the load relay and the
  break-before-make phase selector, enter a safe local mode when Tier 1 heartbeats stop.
- Virtual MQTT broker: topics lv/<node>/measurement|status|command/load|command/phase|acknowledgement,
  lv/tier1/state. Every message carries device id, sequence number, simulation-time timestamp, scenario id,
  validity flag and (commands) an expiry time. Delay (exponential), loss, duplicates, broker outage and node
  restarts are seeded, with separate random streams so Level 1-P2, 2-R and 2 see identical disturbances.
- Tier 1 transformer-side measurements (CTs, VTs at the Raspberry Pi) are local, with noise and bias, and
  dropout / wrong readings in case 12.

This is a simulation of the architecture, not real MQTT traffic: no broker process and no network sockets
are used. Message counts and sizes are recorded so traffic can be estimated.
"""
import numpy as np

from .controllers import ON, DEFERRED, SHED, TRANSFER, Observation
from .sim import node_rows

MSG_BYTES = {"measurement": 140, "command": 160, "ack": 90, "heartbeat": 60}
RING = 128


class CyberInterface:
    mode = "P2"

    def __init__(self, plant, cfg, scn, level):
        self.plant, self.cfg, self.scn, self.level = plant, cfg, scn, level
        p2 = scn["p2"]
        self.d = d = p2["defaults"]
        N = plant.N
        self.N = N
        self.rng_ct = np.random.default_rng(p2["meas_rng_seed"] + [0])
        self.rng_meter = np.random.default_rng(p2["meas_rng_seed"] + [1])
        self.rng_mqtt = np.random.default_rng(p2["comm_rng_seed"] + [0])
        self.rng_cmd = np.random.default_rng(p2["comm_rng_seed"] + [1])
        # pre-drawn switching outcomes so the k-th attempt at node j fails identically at every level
        self.sw_draw = np.random.default_rng(p2["switch_rng_seed"]).random((N, 400, 2))
        self.sw_count = np.zeros(N, int)
        self.sf = p2.get("switch_fail", {"fail_open": 0.0, "fail_close": 0.0, "relay_fail": 0.0})
        self.ct_bias = np.array(p2["ct_bias"])
        self.outage = p2.get("broker_outage")
        self.restarts = p2.get("restarts", [])
        self.ct_dropout = p2.get("ct_dropout")
        self.ct_wrong = p2.get("ct_wrong")
        if self.ct_wrong is not None:
            self.ct_wrong = dict(self.ct_wrong, phase=int(np.argmax(scn["peaks"])))
        self.stuck = p2.get("stuck_meters")
        self.stuck_val = {}
        # ring buffer of in-flight measurement messages
        self.r_kw = np.zeros((RING, N)); self.r_st = np.zeros((RING, N), int); self.r_ph = np.zeros((RING, N), int)
        self.r_v = np.zeros((RING, N)); self.r_ts = np.full((RING, N), -1.0)
        # Tier 1 view
        self.kw_last_on = np.array([n["kw"] for n in plant.nodes]) * 0.5
        self.kw_last = self.kw_last_on.copy()
        self.st_seen = np.full(N, ON); self.ph_seen = plant.phase.copy(); self.v_seen = np.ones(N)
        self.ts_seen = np.zeros(N)
        self.pending = np.zeros(N, bool)
        self.pending_until = np.zeros(N)
        # node side
        self.node_last_hb = np.zeros(N)
        self.node_seq_seen = [set() for _ in range(N)]
        self.inflight = []      # commands
        self.acks = []          # (deliver_t, node, cmd_seq, ok, sent_t)
        self.seq = 0
        self.events = []
        self.cmd_lat = []
        self.n_msgs = {"measurement": 0, "command": 0, "ack": 0, "heartbeat": 0}
        self.n_lost = 0; self.n_dup = 0; self.n_expired = 0; self.n_rejected_node = 0
        self.safe_mode_node_s = 0.0
        self.oracle_records = []

    # ------------------------------------------------------------------ helpers
    def _broker_up(self, t):
        return not (self.outage and self.outage["t0"] <= t < self.outage["t1"])

    def _node_up(self, j, t):
        return not any(r["node"] == j and r["t"] <= t < r["t"] + r["down_s"] for r in self.restarts)

    def _delay(self, rng, size=None):
        return rng.exponential(self.d["delay_mean_s"], size)

    # ------------------------------------------------------------------ per step: messages
    def tick(self, k):
        p = self.plant
        t = float(self.scn["t"][k])
        dt = p.dt
        up = self._broker_up(t)
        # Tier 1 heartbeat -> nodes
        self.n_msgs["heartbeat"] += 1
        if up:
            for j in range(self.N):
                if self._node_up(j, t):
                    self.node_last_hb[j] = t
        safe = (t - self.node_last_hb) > self.d["node_timeout_s"]
        self.safe_mode_node_s += float(safe.sum() * dt)
        self.node_safe = safe
        # node measurements (24 draws every step from dedicated streams -> identical across levels)
        noise = 1 + self.rng_meter.standard_normal(self.N) * self.d["meter_noise_pct"] / 100
        delay = self._delay(self.rng_mqtt, self.N)
        lost = self.rng_mqtt.random(self.N) < self.d["loss"]
        dup = self.rng_mqtt.random(self.N) < self.d["duplicate"]
        kw = p.served * noise
        if self.stuck and t >= self.stuck["t0"]:
            for j in self.stuck["nodes"]:
                self.stuck_val.setdefault(j, kw[j])
                kw[j] = self.stuck_val[j]
        bus_idx = node_rows(p.eng, p.nodes)
        vnode = p.res["V_pu"][bus_idx, p.phase]
        for j in range(self.N):
            self.n_msgs["measurement"] += 1
            if not up or not self._node_up(j, t) or lost[j]:
                self.n_lost += 1
                continue
            if dup[j]:
                self.n_dup += 1
            off = int(delay[j] // dt)
            if off >= RING:
                self.n_lost += 1
                continue
            s = (k + off) % RING
            self.r_kw[s, j], self.r_st[s, j], self.r_ph[s, j] = kw[j], p.status[j], p.phase[j]
            self.r_v[s, j], self.r_ts[s, j] = vnode[j], t
        # deliver measurements due now
        s = k % RING
        m = self.r_ts[s] > self.ts_seen
        self.ts_seen[m] = self.r_ts[s][m]
        self.kw_last[m] = self.r_kw[s][m]
        self.st_seen[m] = self.r_st[s][m]
        self.ph_seen[m] = self.r_ph[s][m]
        self.v_seen[m] = self.r_v[s][m]
        on = m & (self.r_st[s] == ON) & (self.r_kw[s] > 0)
        self.kw_last_on[on] = self.r_kw[s][on]
        self.r_ts[s] = -1.0
        # commands
        keep = []
        for c in self.inflight:
            if c["deliver_t"] > t:
                keep.append(c)
                continue
            j = c["node"]
            if not up or not self._node_up(j, t):
                c["deliver_t"] = t + 2.0          # QoS 1: client retransmits
                if t <= c["expiry"]:
                    keep.append(c)
                else:
                    self._finish(c, False, "expired_undelivered", t)
                continue
            self._node_execute(c, t, safe[j])
        self.inflight = keep
        # acks to Tier 1
        rest = []
        for a in self.acks:
            if a[0] <= t and up:
                self.pending[a[1]] = False
                self.cmd_lat.append(a[0] - a[4])
            elif a[0] <= t and not up:
                rest.append((t + 2.0,) + a[1:])
            else:
                rest.append(a)
        self.acks = rest
        self.pending &= ~(t > self.pending_until)

    def _finish(self, c, ok, why, t):
        c["ev"]["executed"] = ok
        c["ev"]["node_result"] = why
        c["ev"]["t_exec"] = t

    def _node_execute(self, c, t, safe_mode):
        j = c["node"]
        p = self.plant
        if c["seq"] in self.node_seq_seen[j]:
            return
        self.node_seq_seen[j].add(c["seq"])
        ok, why = False, "ok"
        if t > c["expiry"]:
            why = "expired"
            self.n_expired += 1
        elif c["action"] == "move" and (safe_mode or p.nodes[j]["supply"] != "3ph" or p.status[j] != ON):
            why = "rejected_by_node(safe_mode/eligibility/interlock)"
            self.n_rejected_node += 1
        else:
            if c["action"] in ("move", "restore"):
                reference = self.oracle(dict(c, input_t=t), t, check_pending=False)
                c["ev"]["actual_unsafe_at_execution"] = reference["actual_unsafe"]
                c["ev"]["actual_reason_at_execution"] = reference["actual_reason"]
            i = min(self.sw_count[j], 399)
            self.sw_count[j] += 1
            u = self.sw_draw[j, i]
            if c["action"] == "move":
                if u[0] < self.sf["fail_open"]:
                    why = "switch_failed_to_open"
                elif u[1] < self.sf["fail_close"]:
                    p.apply(j, "transfer_fail_close", 5.0, t=t)
                    why = "switch_failed_to_close(retry_old_phase_5s)"
                else:
                    ok = p.apply(j, "move", c["to"], t=t)
                    why = "ok" if ok else "not_applicable"
            else:
                if u[0] < self.sf["relay_fail"]:
                    why = "relay_failed"
                else:
                    ok = p.apply(j, c["action"], None, t=t)
                    why = "ok" if ok else "not_applicable"
        self._finish(c, ok, why, t)
        self.n_msgs["ack"] += 1
        self.acks.append((t + self._delay(self.rng_cmd), j, c["seq"], ok, c["sent_t"]))

    # ------------------------------------------------------------------ Tier 1 observation
    def observe(self, k):
        p = self.plant
        t = float(self.scn["t"][k])
        r = p.res
        e = self.rng_ct.standard_normal(5)
        i = r["I"] / p.i_rated * (1 + self.ct_bias + e[:3] * self.d["ct_noise_pct"] / 100)
        if self.ct_dropout and self.ct_dropout["t0"] <= t < self.ct_dropout["t1"]:
            i[self.ct_dropout["phase"]] = np.nan
        if self.ct_wrong and self.ct_wrong["t0"] <= t < self.ct_wrong["t1"]:
            i[self.ct_wrong["phase"]] *= self.ct_wrong["scale"]
        v = r["V_pu"][0] * (1 + e[3] * 0.002)
        i_n = r["I_N"] * (1 + e[4] * self.d["ct_noise_pct"] / 100)
        age = t - self.ts_seen
        fresh = age <= 5
        return Observation(t=t, I_pu=i, V_pu=v, I_N_A=i_n, node_kw=self.kw_last_on.copy(), node_age_s=age,
                           status=self.st_seen.copy(), phase=self.ph_seen.copy(), pending=self.pending.copy(),
                           ambient_C=float(self.scn["ambient"][k]), comm_ok=bool(fresh.mean() >= 0.5))

    def node_voltage_seen(self):
        return self.v_seen.copy()

    def send(self, k, cmds, obs, controller=None):
        t = obs.t
        if controller is not None and hasattr(controller, "take_gate_records"):
            batch = set()
            for rec in controller.take_gate_records():
                original = self.oracle(dict(rec, to=rec.get("original_to", rec.get("to"))), t, batch)
                dispatched = self.oracle(rec, t, batch) if rec["decision"] == "modify" else original
                rec.update(dispatched)
                rec["original_unsafe"] = original["actual_unsafe"]
                rec["original_reason"] = original["actual_reason"]
                if rec["decision"] in ("approve", "modify"):
                    batch.add(rec["node"])
                self.oracle_records.append(rec)
        for c in cmds:
            j = c["node"]
            self.seq += 1
            ev = {"t_s": t, "node": self.plant.nodes[j]["id"], "action": c["action"], "to": c.get("to", ""),
                  "reason": c.get("reason", ""), "executed": False, "src": c.get("src", ""),
                  "candidate_id": c.get("candidate_id"),
                  "I_A": round(float(obs.I_pu[0]), 3), "I_B": round(float(obs.I_pu[1]), 3), "I_C": round(float(obs.I_pu[2]), 3)}
            self.events.append(ev)
            first_lost = self.rng_cmd.random() < self.d["loss"]
            delay = self._delay(self.rng_cmd) + (2.0 if first_lost else 0.0)
            self.inflight.append({"node": j, "action": c["action"], "to": c.get("to"), "seq": self.seq, "sent_t": t,
                                  "expiry": t + self.d["cmd_expiry_s"], "deliver_t": t + delay, "ev": ev})
            self.n_msgs["command"] += 1
            self.pending[j] = True
            self.pending_until[j] = t + self.d["cmd_expiry_s"] + self.d["ack_timeout_s"]

    # ------------------------------------------------------------------ evaluation only (never used by the gate)
    def oracle(self, rec, t, batch=(), *, check_pending=True):
        """Ground truth for a gate decision: solve the OpenDSS plant with the action applied to the present
        demand, and check the hard limits and switching rules against the real state."""
        p = self.plant
        lim = self.cfg["limits"]
        j, act, to = rec["node"], rec["action"], rec.get("to")
        eng = p.eng
        base_kw = np.zeros(len(eng.slots))
        for jj in range(p.N):
            if p.served[jj] > 0 and (check_pending or p.status[jj] == ON):
                base_kw[eng.slot_index[(jj, int(p.phase[jj]))]] = p.served[jj]
        for q in range(3):
            if not p.dead[q]:
                base_kw[eng.slot_index[("evt", q)]] = p.scn["evt_kw"][min(len(p.scn["evt_kw"]) - 1, int(t / p.dt)), q]
        kw = base_kw.copy()
        dem = p.scn["demand"][min(len(p.scn["demand"]) - 1, int(t / p.dt)), j]
        cur_ph = int(p.phase[j])
        rule_bad = []
        if act == "move":
            if p.nodes[j]["supply"] != "3ph":
                rule_bad.append("ineligible_node")
            elif p.status[j] != ON:
                rule_bad.append("interlock_or_state")
            elif to is None or not 0 <= to < 3 or to == cur_ph:
                rule_bad.append("invalid_target")
            else:
                kw[eng.slot_index[(j, cur_ph)]] = 0
                kw[eng.slot_index[(j, to)]] = p.served[j]
        elif act == "restore":
            if p.status[j] not in (DEFERRED, SHED):
                rule_bad.append("not_off")
            else:
                extra = self.cfg["level1"]["flex_recovery_extra_frac"] if p.status[j] == DEFERRED and p.backlog[j] > 0 else 0
                kw[eng.slot_index[(j, cur_ph)]] = dem + extra * p.nodes[j]["kw"]
        elif act in ("shed", "defer"):
            if p.nodes[j]["priority"] == "critical":
                rule_bad.append("critical_load")
            if p.status[j] == ON:
                kw[eng.slot_index[(j, cur_ph)]] = 0
        if p.dead.any() and act in ("move", "restore"):
            rule_bad.append("active_fault")
        if t - rec.get("input_t", t) > 5:
            rule_bad.append("stale_data")
        if j in batch or (check_pending and self.pending[j]) or p.status[j] == TRANSFER:
            rule_bad.append("interlock_uncertain")
        if act == "move":
            pc = self.cfg["phase_change"]
            mv = [a[0] for a in p.action_log if a[1] == j and a[2] == "move"]
            if mv and t - mv[-1] < pc["min_dwell_s"]:
                rule_bad.append("dwell")
            if len([x for x in mv if t - x < 3600]) >= pc["max_changes_per_node_per_h"]:
                rule_bad.append("frequency")
        if p.tx_out:
            return {"actual_unsafe": bool(rule_bad or act in ("move", "restore")), "actual_reason": ";".join(rule_bad)}
        try:
            r0 = p.res if check_pending else eng.solve(base_kw)
            r1 = eng.solve(kw)
        except RuntimeError:
            return {"actual_unsafe": True if rule_bad else None,
                    "actual_reason": ";".join([*rule_bad, "power_flow_unavailable"])}
        i0, i1 = r0["I"] / p.i_rated, r1["I"] / p.i_rated
        elec_bad = []
        if act in ("move", "restore"):
            if i1.max() > lim["phase_current_max_pu"] and i1.max() > i0.max() + 1e-4:
                elec_bad.append("phase_current")
            if r1["I_N"] > lim["neutral_current_max_A"] and r1["I_N"] > r0["I_N"] + 0.1:
                elec_bad.append("neutral_current")
            v0 = r0["V_pu"][r0["V_pu"] > 0.3].min() if (r0["V_pu"] > 0.3).any() else 1
            v1 = r1["V_pu"][r1["V_pu"] > 0.3].min() if (r1["V_pu"] > 0.3).any() else 1
            if v1 < lim["v_min_pu"] and v1 < v0 - 1e-4:
                elec_bad.append("voltage")
        bad = rule_bad + elec_bad
        return {"actual_unsafe": bool(bad), "actual_reason": ";".join(bad),
                "actual_I_post": i1.tolist(), "actual_IN_post": float(r1["I_N"]),
                "actual_I_pre": i0.tolist()}

    @property
    def stats(self):
        lat = np.array(self.cmd_lat) if self.cmd_lat else np.array([np.nan])
        return {"msgs_total": int(sum(self.n_msgs.values())), "msgs_per_s": sum(self.n_msgs.values()) / (len(self.scn["t"]) * self.plant.dt),
                "traffic_kB_per_s": sum(self.n_msgs[k] * MSG_BYTES[k] for k in self.n_msgs) / 1024 / (len(self.scn["t"]) * self.plant.dt),
                "msgs_lost": self.n_lost, "msgs_dup": self.n_dup, "cmds_expired": self.n_expired,
                "cmds_rejected_by_node": self.n_rejected_node, "cmd_ack_latency_mean_s": float(np.nanmean(lat)) if np.isfinite(lat).any() else np.nan,
                "cmd_ack_latency_p95_s": float(np.nanpercentile(lat, 95)) if np.isfinite(lat).any() else np.nan,
                "node_safe_mode_s": self.safe_mode_node_s,
                "cmds_failed": int(sum(1 for e in self.events if not e.get("executed")))}
