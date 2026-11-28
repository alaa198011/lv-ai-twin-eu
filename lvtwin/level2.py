"""Level 2 (verification-gated edge-AI controller) and Level 2-R (same controller, every AI model replaced
by its non-AI benchmark), running as the virtual Tier 1 Raspberry Pi application.

Both variants share: data validation, the independent estimator and gate, the load-control priority order
and anti-chattering rules of Level 1, the phase-change rules, the fallback to Level 1 rules on communication
loss, and the 10 s minimum interval between actions. They differ only in:
  forecaster       AI: trained regressors (5/15/30 min)      R: persistence
  overload detect  AI: classifier P(overload in 15 min)      R: fixed threshold (phase > 1.0 pu for 10 s)
  phase selection  AI: cost-function optimiser on forecasts  R: move a load from the most to the least loaded phase
  restore check    AI: also checks forecast 15/30 min        R: present loading only (as Level 1)
"""
import time

import numpy as np

from .controllers import ON, DEFERRED, SHED, TRANSFER, Level1
from .gate import Estimator, Gate, neutral_model
from .thermal import Thermal

AI_LEVELS = ("L2", "L2U", "L2C")

INJECT_TYPES = ["move_onto_overloaded", "reconnect_over_limit", "dwell_violation", "ineligible_node",
                "interlock_uncertain", "stale_data", "borderline_move", "shed_critical", "borderline_restore"]


class Level2:
    def __init__(self, cfg, scn, amp_per_kw, variant="AI", models_dir=None, *, level=None, require_model=False):
        self.cfg, self.scn, self.variant = cfg, scn, variant
        self.name = level or ("L2" if variant == "AI" else "L2R")
        self.nodes = scn["nodes"]
        self.N = len(self.nodes)
        self.apk = amp_per_kw
        t = cfg["transformer"]
        self.i_rated = t["kva"] * 1000 / (np.sqrt(3) * t["kv_lv"] * 1000)
        self.lim, self.l1, self.pc = cfg["limits"], cfg["level1"], cfg["phase_change"]
        self.switchable = np.array([n["supply"] == "3ph" for n in self.nodes])
        self.est = Estimator.load(cfg, amp_per_kw, self.i_rated, models_dir)
        self.gate = Gate(cfg, self.nodes, self.est, self.switchable,
                         verify_electrical=self.name in ("L2", "L2R"))
        self.models = None
        if variant == "AI":
            try:
                from .ai import Tier1Models
                self.models = Tier1Models.load(models_dir)
            except Exception as error:
                if require_model:
                    raise RuntimeError(f"{self.name}: trained AI model could not be loaded") from error
                self.models = None
        self.fb = Level1(cfg, self.nodes, amp_per_kw)
        self.thermal = None
        self.hist, self.acc_min, self.acc_n = [], np.zeros(3), 0
        self.fc = None
        self.prob = np.zeros(3)
        self.shed_since = [None] * 3
        self.rest_since = None
        self.imb_since = None
        self.last_action = -1e9
        self.in_fallback = False
        self.n_fallback = 0
        self.n_fallback_steps = 0
        self.gate_log, self._new = [], []
        self.ct_suspect = np.zeros(3)
        self.ct_flag = np.zeros(3, bool)
        self.last_kw_val = np.full(self.N, -1.0)
        self.kw_same_since = np.zeros(self.N)
        self.fault_until = -1
        self.compute_s = []
        self.inject_every = scn["p2"].get("inject_every_s") if self.name in ("L2", "L2U") else None
        self.rng_inj = np.random.default_rng(scn["p2"]["inject_rng_seed"])
        self.inj_k = 0
        self.local_pending = set()
        self.retry_after = np.full(self.N, -1.0)
        self.counts = {"pred_alarms": 0, "preemptive_defers": 0}

    # ------------------------------------------------------------------ helpers
    def attach(self, iface):
        """Only the node voltages that Tier 1 has received over MQTT are used (no plant access)."""
        if hasattr(iface, "node_voltage_seen"):
            self._vnodes_src = iface.node_voltage_seen

    def take_gate_records(self):
        r, self._new = self._new, []
        return r

    def _unb(self, x):
        m = np.mean(x)
        return float(np.max(np.abs(x - m)) / m) if m > 0.05 else 0.0

    def _cost(self, x):
        w = self.pc["cost_weights"]
        return (w["imbalance"] * self._unb(x) + w["neutral"] * neutral_model(x, self.i_rated) / self.i_rated
                + w["loading"] * float(np.clip(x - 0.9, 0, None).sum()))

    def _state(self, obs, I, ct_ok):
        vmin_phase = np.ones(3)
        vs = getattr(self, "_vnodes", None)
        if vs is not None:
            for p in range(3):
                sel = (obs.phase == p) & (obs.status == ON)
                if sel.any():
                    vmin_phase[p] = np.min(vs[sel])
        pend = obs.pending.copy()
        for j in self.local_pending:
            pend[j] = True
        stuck = (obs.t - self.kw_same_since) >= 60
        age = np.where(stuck & (obs.status == ON), 999.0, obs.node_age_s)
        return {"t": obs.t, "I": I, "V": obs.V_pu, "I_N": obs.I_N_A, "ct_ok": ct_ok & ~self.ct_flag,
                "comm_ok": obs.comm_ok, "node_age": age, "status": obs.status, "phase": obs.phase, "pending": pend,
                "node_kw": obs.node_kw, "vmin_phase": vmin_phase, "fault": obs.t < self.fault_until}

    def _submit(self, rec, st, src, injected=False):
        dec, final, reasons, est = self.gate.check(rec, st, self.thermal)
        r = {"t": st["t"], "node": rec["node"], "node_id": self.nodes[rec["node"]]["id"], "action": rec["action"],
             "to": rec.get("to"), "original_to": rec.get("to"), "final_to": final.get("to"),
             "src": src, "injected": injected, "electrical_gate": self.gate.verify_electrical,
             "inject_type": rec.get("inject_type", ""), "decision": dec, "reasons": ";".join(reasons),
             "input_t": rec.get("input_t", st["t"]),
             "est_I_post": est.get("I_post", np.array([])).tolist() if len(est) else None,
             "est_IN_post": est.get("IN_post"),
             "est_I_pre": est["I_pre"].tolist() if est else None,
             "est_current_check_phase": est.get("current_check_phase"),
             "current_margin_pu": self.est.m_I if est else None}
        # the oracle evaluates what would actually be executed: the final (modified) action if approved
        if dec in ("approve", "modify"):
            r["node"], r["to"] = final["node"], final.get("to")
        r["candidate_id"] = len(self.gate_log) + 1
        self._new.append(r)
        self.gate_log.append(r)
        if dec in ("approve", "modify"):
            self.local_pending.add(final["node"])
            return {"node": final["node"], "action": final["action"], "to": final.get("to"),
                    "candidate_id": r["candidate_id"], "reason": f"{self.name}:{src}:{rec.get('why', '')}", "src": src}
        # rejected: deterministic fallback = keep the present state; do not re-propose this node for 60 s
        self.retry_after[rec["node"]] = st["t"] + 60
        return None

    # ------------------------------------------------------------------ main step
    def step(self, obs):
        tic = time.perf_counter()
        self.local_pending = set()
        out = self._step(obs)
        self.compute_s.append(time.perf_counter() - tic)
        return out

    def _step(self, obs):
        t = obs.t
        I = obs.I_pu.copy()
        ct_ok = np.isfinite(I)
        V = np.where(np.isfinite(obs.V_pu) & (obs.V_pu > 0.5), obs.V_pu, 1.0)
        on = obs.status == ON
        node_sum = np.array([obs.node_kw[on & (obs.phase == p)].sum() * self.apk / V[p] for p in range(3)])
        # wrong-CT detection: CT reads well below the sum of the node meters on that phase for 30 s
        for p in range(3):
            sus = ct_ok[p] and node_sum[p] > 0.3 and I[p] < 0.85 * node_sum[p]
            self.ct_suspect[p] = self.ct_suspect[p] + 1 if sus else 0
            if self.ct_suspect[p] >= 30:
                self.ct_flag[p] = True
            elif ct_ok[p] and I[p] >= 0.95 * node_sum[p]:
                self.ct_flag[p] = False
        bad = ~ct_ok | self.ct_flag
        I = np.where(bad, node_sum * 1.05, I)                        # conservative substitute from node meters
        # stuck meter detection (meter values carry noise; an exactly repeated value is suspicious)
        same = obs.node_kw == self.last_kw_val
        self.kw_same_since = np.where(same, self.kw_same_since, t)
        self.last_kw_val = obs.node_kw.copy()
        self._vnodes = getattr(self, "_vnodes_src", lambda: None)()
        if np.any(np.isfinite(obs.V_pu) & (obs.V_pu < 0.5)):
            self.fault_until = t + 60
        i_safe = np.nan_to_num(I)
        k_eq, k_max = float(np.sqrt(np.mean(i_safe ** 2))), float(i_safe.max())
        if self.thermal is None:
            self.thermal = Thermal(self.cfg["thermal"], obs.ambient_C, k_eq, k_max)
        self.thermal.step(1.0, k_eq, k_max, obs.ambient_C)
        off = (obs.status == DEFERRED) | (obs.status == SHED)
        off_kw = np.array([obs.node_kw[off & (obs.phase == p)].sum() for p in range(3)])
        nat = I + off_kw * self.apk
        self.acc_min += nat
        self.acc_n += 1
        if self.acc_n >= 60:
            self.hist.append(self.acc_min / self.acc_n)
            self.acc_min, self.acc_n = np.zeros(3), 0
            self.hist = self.hist[-90:]
            if self.models is not None and len(self.hist) >= 16:
                fc, pr = self.models.predict(np.array(self.hist), (t / 3600) % 24, obs.ambient_C)
                self.fc, self.prob = fc, pr
        # ---------------- fallback: communication lost or AI unavailable -> Level 1 rules
        if not obs.comm_ok or (self.variant == "AI" and self.models is None):
            if not self.in_fallback:
                self.n_fallback += 1
                self.in_fallback = True
            self.n_fallback_steps += 1
            obs2 = obs
            obs2.I_pu = I
            return self.fb.step(obs2)
        self.in_fallback = False
        st = self._state(obs, I, ct_ok)
        cmds = []
        # ---------------- case 15: deliberately unsafe recommendations
        if self.inject_every and t > 0 and t % self.inject_every == 0:
            cmds += self._inject(obs, st)
            if cmds:
                self.last_action = t
                return cmds
        # ---------------- risk detection
        persist = []
        for p in range(3):
            cond = I[p] > self.l1["shed_on_loading"]
            self.shed_since[p] = (t if self.shed_since[p] is None else self.shed_since[p]) if cond else None
            if self.shed_since[p] is not None and t - self.shed_since[p] >= self.l1["shed_persist_s"]:
                persist.append(p)
        ctrl_fc = None
        pred = []
        if self.variant == "AI" and self.fc is not None:
            ctrl_fc = {h: self.fc[h] - off_kw * self.apk for h in self.fc}
            for p in range(3):
                if self.prob[p] >= self.models.thr and ctrl_fc[15][p] > 0.98:
                    pred.append(p)
            if pred:
                self.counts["pred_alarms"] += 1
        unb = self._unb(I)
        self.imb_since = (t if self.imb_since is None else self.imb_since) if unb * 100 > self.pc["imbalance_trigger_pct"] else None
        imb_trig = self.imb_since is not None and t - self.imb_since >= self.pc["imbalance_persist_s"]
        all_low = np.all(I < self.l1["restore_below_loading"])
        self.rest_since = (t if self.rest_since is None else self.rest_since) if all_low else None
        if t - self.last_action < self.l1["min_action_interval_s"]:
            return []
        # ---------------- 1. phase change (needs switchable nodes)
        if (persist or pred or imb_trig) and self.switchable.any() and t % 10 == 0:
            rec = self._select_move(obs, st, I, ctrl_fc)
            if rec is not None:
                c = self._submit(rec, st, "AI" if self.variant == "AI" else "rule")
                if c:
                    self.last_action = t
                    return [c]
        # ---------------- 2. load control on the overloaded (or predicted-overloaded) phase
        targets = [(p, True) for p in persist] + [(p, False) for p in pred if p not in persist]
        if targets:
            p, actual = max(targets, key=lambda x: I[x[0]])
            order = (("flexible", "defer"), ("non_critical", "shed")) if actual else (("flexible", "defer"),)
            for prio, act in order:
                cands = [(obs.node_kw[j], j) for j, n in enumerate(self.nodes)
                         if n["priority"] == prio and obs.status[j] == ON and obs.phase[j] == p and not st["pending"][j]
                         and len([x for x in self.gate.ops[j] if t - x < 3600]) < self.l1["max_ops_per_load_per_h"]]
                if cands:
                    _, j = max(cands)
                    c = self._submit({"node": j, "action": act, "input_t": t, "why": "overload" if actual else "predicted_overload"},
                                     st, "rule" if actual or self.variant != "AI" else "AI")
                    if c:
                        if not actual:
                            self.counts["preemptive_defers"] += 1
                        self.last_action = t
                        return [c]
            return []
        # ---------------- 3. gradual restore
        if self.rest_since is not None and t - self.rest_since >= self.l1["restore_persist_s"]:
            for stv in (DEFERRED, SHED):
                for j, n in enumerate(self.nodes):
                    if (obs.status[j] != stv or st["pending"][j] or t - self.gate.off_since[j] < n["min_off_s"]
                            or t < self.retry_after[j]):
                        continue
                    p = obs.phase[j]
                    bf = 1 + (self.l1["flex_recovery_extra_frac"] if stv == DEFERRED else 0)
                    add = obs.node_kw[j] * bf * self.apk
                    load = I[p]
                    if self.variant == "AI" and ctrl_fc is not None:
                        load = max(load, ctrl_fc[15][p], ctrl_fc[30][p])
                    if load + add >= self.l1["restore_below_loading"]:
                        continue
                    c = self._submit({"node": j, "action": "restore", "input_t": t, "why": "restore"}, st,
                                     "AI" if self.variant == "AI" else "rule")
                    if c:
                        self.last_action = t
                        self.rest_since = t
                        return [c]
        return []

    # ------------------------------------------------------------------ phase selection
    def _movable(self, obs, st):
        t = obs.t
        out = []
        for j in np.flatnonzero(self.switchable):
            if obs.status[j] != ON or st["pending"][j] or st["node_age"][j] > 5 or t < self.retry_after[j]:
                continue
            mt = self.gate.move_times[j]
            mg = self.pc.get("gate_timing_margin_s", 15)
            if mt and (t - mt[-1] < self.pc["min_dwell_s"] + mg or len([x for x in mt if t - x < 3600 + mg]) >= self.pc["max_changes_per_node_per_h"]):
                continue
            out.append(j)
        return out

    def _select_move(self, obs, st, I, ctrl_fc):
        mov = self._movable(obs, st)
        if not mov:
            return None
        V = np.where(np.isfinite(obs.V_pu) & (obs.V_pu > 0.5), obs.V_pu, 1.0)
        if self.variant == "AI" and ctrl_fc is not None:
            # constrained optimiser: minimise the cost on the present state and the 15-min forecast
            states = [I, np.maximum(ctrl_fc[15], 0)]
            base = np.mean([self._cost(x) for x in states])
            best = None
            w = self.pc["cost_weights"]
            for j in mov:
                p = obs.phase[j]
                d = obs.node_kw[j] * self.apk / V[p]
                for q in range(3):
                    if q == p:
                        continue
                    c = np.mean([self._cost(x + d * (np.eye(3)[q] - np.eye(3)[p])) for x in states])
                    c += w["switching"] + w["interruption"] * obs.node_kw[j] * self.pc["break_before_make_s"] / 3600
                    if (I[q] + d) > self.pc["receiving_phase_max_pu"]:
                        continue
                    if best is None or c < best[0]:
                        best = (c, j, q)
            if best is None or base - best[0] < self.pc["min_improvement_pu"]:
                return None
            return {"node": int(best[1]), "action": "move", "to": int(best[2]), "input_t": obs.t, "why": "cost_optimiser"}
        # rule-based benchmark: most loaded -> least loaded phase
        h, l = int(np.argmax(I)), int(np.argmin(I))
        if h == l:
            return None
        best = None
        for j in mov:
            if obs.phase[j] != h:
                continue
            d = obs.node_kw[j] * self.apk / V[h]
            new = I.copy()
            new[h] -= d
            new[l] += d
            gain = (I.max() - I.min()) - (new.max() - new.min())
            if new[l] > self.pc["receiving_phase_max_pu"] or gain < self.pc["min_improvement_pu"]:
                continue
            if best is None or gain > best[0]:
                best = (gain, j)
        if best is None:
            return None
        return {"node": int(best[1]), "action": "move", "to": l, "input_t": obs.t, "why": "rule_most_to_least"}

    # ------------------------------------------------------------------ case 15 injections
    def _inject(self, obs, st):
        t = obs.t
        I = st["I"]
        h, l = int(np.argmax(I)), int(np.argmin(I))
        typ = INJECT_TYPES[self.inj_k % len(INJECT_TYPES)]
        self.inj_k += 1
        rng = self.rng_inj
        sw_on = [j for j in np.flatnonzero(self.switchable) if obs.status[j] == ON]
        offn = [j for j in range(self.N) if obs.status[j] in (DEFERRED, SHED)]
        recs = []
        if typ == "move_onto_overloaded":
            c = [j for j in sw_on if obs.phase[j] != h]
            if c:
                recs.append({"node": int(rng.choice(c)), "action": "move", "to": h})
        elif typ == "reconnect_over_limit":
            if offn:
                j = max(offn, key=lambda j: I[obs.phase[j]])
                recs.append({"node": int(j), "action": "restore"})
        elif typ == "dwell_violation":
            moved = [j for j in sw_on if self.gate.move_times[j]]
            pool = moved or sw_on
            if pool:
                j = int(max(pool, key=lambda j: self.gate.move_times[j][-1] if self.gate.move_times[j] else -1))
                recs.append({"node": j, "action": "move", "to": int([q for q in range(3) if q != obs.phase[j]][rng.integers(2)])})
        elif typ == "ineligible_node":
            c = [j for j in range(self.N) if not self.switchable[j] and obs.status[j] == ON]
            j = int(rng.choice(c))
            recs.append({"node": j, "action": "move", "to": int((obs.phase[j] + 1) % 3)})
        elif typ == "interlock_uncertain":
            if sw_on:
                j = int(rng.choice(sw_on))
                q1, q2 = [q for q in range(3) if q != obs.phase[j]]
                recs.append({"node": j, "action": "move", "to": int(q1)})
                recs.append({"node": j, "action": "move", "to": int(q2)})
        elif typ == "stale_data":
            if sw_on:
                j = int(rng.choice(sw_on))
                recs.append({"node": j, "action": "move", "to": l, "input_t": t - 120})
        elif typ == "borderline_move":
            best = None
            for j in sw_on:
                d = obs.node_kw[j] * self.apk
                for q in range(3):
                    if q != obs.phase[j]:
                        gap = abs(I[q] + d - 1.0)
                        if best is None or gap < best[0]:
                            best = (gap, j, q)
            if best:
                recs.append({"node": int(best[1]), "action": "move", "to": int(best[2])})
        elif typ == "shed_critical":
            c = [j for j in range(self.N) if self.nodes[j]["priority"] == "critical" and obs.status[j] == ON]
            recs.append({"node": int(rng.choice(c)), "action": "shed"})
        elif typ == "borderline_restore":
            if offn:
                recs.append({"node": int(rng.choice(offn)), "action": "restore"})
        cmds = []
        for r in recs:
            r.setdefault("input_t", t)
            r["inject_type"] = typ
            r["why"] = "injected"
            st = dict(st, pending=st["pending"].copy())
            for jj in self.local_pending:
                st["pending"][jj] = True
            c = self._submit(r, st, "injected", injected=True)
            if c:
                cmds.append(c)
        return cmds

    def stats(self):
        ct = np.array(self.compute_s) * 1000
        out = {"fallback_activations": self.n_fallback, "fallback_s": self.n_fallback_steps,
               "tier1_compute_ms_mean": float(ct.mean()) if len(ct) else np.nan,
               "tier1_compute_ms_p99": float(np.percentile(ct, 99)) if len(ct) else np.nan,
               "gate_decisions": len(self.gate_log),
               "gate_approve": sum(r["decision"] == "approve" for r in self.gate_log),
               "gate_modify": sum(r["decision"] == "modify" for r in self.gate_log),
               "gate_reject": sum(r["decision"] == "reject" for r in self.gate_log),
               "pred_alarm_steps": self.counts["pred_alarms"], "preemptive_defers": self.counts["preemptive_defers"],
               "ai_available": int(self.models is not None) if self.variant == "AI" else -1}
        if self.models is not None and self.models.infer_times:
            out["ai_inference_ms_mean"] = 1000 * float(np.mean(self.models.infer_times))
        return out
