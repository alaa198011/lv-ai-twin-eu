"""Independent Tier 1 estimator and deterministic verification gate (objectives P2.5, roadmap §13).

The estimator never sees the OpenDSS plant. It uses only Tier 1 measurements (noisy CT currents, transformer
voltages, node meter readings and voltages received over MQTT) and a linear sensitivity model whose two
coefficients and error margins were calibrated offline from OpenDSS on TRAINING scenarios (a 'lookup table
calibrated from OpenDSS', which the roadmap allows). Margins are conservative by design.
"""
import json
from pathlib import Path

import numpy as np

from .controllers import ON, DEFERRED, SHED, TRANSFER

ROT = np.exp(-2j * np.pi / 3 * np.arange(3))


def neutral_model(i_pu, i_rated):
    return abs(np.sum(np.nan_to_num(i_pu) * ROT)) * i_rated


def current_limit_reasons(action, phase, pre, post, margin, cfg):
    """Apply the gate's phase-current criteria to a post-action vector."""
    reasons = []
    if action == "move":
        if post[phase] + margin > cfg["phase_change"]["receiving_phase_max_pu"]:
            reasons.append("receiving_phase_limit")
        if post.max() + margin > cfg["limits"]["phase_current_max_pu"] and post.max() >= pre.max():
            reasons.append("phase_current_limit")
    elif action == "restore" and post[phase] + margin >= cfg["level1"]["restore_below_loading"]:
        reasons.append("restore_threshold")
    return reasons


class Estimator:
    def __init__(self, cfg, amp_per_kw, i_rated, calib=None):
        self.cfg, self.apk, self.i_rated = cfg, amp_per_kw, i_rated
        c = calib or {}
        self.c_I = c.get("c_I", 1.0)
        self.c_V = c.get("c_V", 0.08)
        self.m_I = c.get("margin_I_pu", 0.05)
        self.m_N = c.get("margin_N_A", 8.0)
        self.m_V = c.get("margin_V_pu", 0.01)

    @classmethod
    def load(cls, cfg, amp_per_kw, i_rated, models_dir):
        f = Path(models_dir) / "estimator_calibration.json" if models_dir else None
        calib = json.loads(f.read_text()) if f and f.exists() else None
        return cls(cfg, amp_per_kw, i_rated, calib)

    def delta_p(self, action, j, kw, phase, to, status, backlog_factor):
        """Change of phase power (kW) per phase caused by an action."""
        d = np.zeros(3)
        if action == "move":
            d[phase] -= kw
            d[to] += kw
        elif action == "restore":
            d[phase] += kw * backlog_factor
        elif action in ("shed", "defer"):
            d[phase] -= kw
        return d

    def post_state(self, i_pu, v_pu, i_n, vmin_phase, dP):
        v = np.where(np.isfinite(v_pu) & (v_pu > 0.5), v_pu, 1.0)
        di = self.c_I * dP * self.apk / np.maximum(v, 0.85)
        i_post = i_pu + di
        i_n_post = i_n + neutral_model(i_post, self.i_rated) - neutral_model(i_pu, self.i_rated)
        v_post = vmin_phase - self.c_V * di
        return i_post, max(i_n_post, 0.0), v_post


class Gate:
    """Approve / modify / reject. Every decision is logged with its estimate."""

    def __init__(self, cfg, nodes, estimator, switchable, *, verify_electrical=True):
        self.cfg, self.nodes, self.est = cfg, nodes, estimator
        self.lim, self.pc, self.l1 = cfg["limits"], cfg["phase_change"], cfg["level1"]
        self.switchable = switchable
        self.verify_electrical = verify_electrical
        self.move_times = [[] for _ in nodes]
        self.ops = [[] for _ in nodes]
        self.off_since = np.full(len(nodes), -1e9)

    def check(self, rec, st, thermal):
        """rec: recommendation dict (node, action, to, input_t, ...). st: Tier 1 state dict.
        Returns (decision, final_rec, reasons, estimate)."""
        t = st["t"]
        j, act = rec["node"], rec["action"]
        n = self.nodes[j]
        reasons = []
        # 1. input data validity and age
        if t - rec.get("input_t", t) > 5:
            reasons.append("stale_input_data")
        if not st["comm_ok"]:
            reasons.append("communication_lost")
        if not np.all(st["ct_ok"]):
            if act in ("move", "restore"):
                reasons.append("invalid_ct_data")
        if act in ("move", "restore") and st["node_age"][j] > 5:
            reasons.append("stale_node_data")
        # 2. switching / priority / interlock rules
        if st["fault"] and act in ("move", "restore"):
            reasons.append("active_fault")
        if st["pending"][j] or st["status"][j] == TRANSFER:
            reasons.append("interlock_or_command_pending")
        if act in ("shed", "defer") and n["priority"] == "critical":
            reasons.append("critical_load")
        if act in ("shed", "defer") and st["status"][j] != ON:
            reasons.append("not_on")
        if act == "restore":
            if st["status"][j] not in (DEFERRED, SHED):
                reasons.append("not_off")
            if t - self.off_since[j] < n["min_off_s"]:
                reasons.append("min_off_time")
        if act in ("shed", "defer", "restore"):
            self.ops[j] = [x for x in self.ops[j] if t - x < 3600]
            if len(self.ops[j]) >= self.l1["max_ops_per_load_per_h"]:
                reasons.append("max_load_ops_per_hour")
        if act == "move":
            if not self.switchable[j]:
                reasons.append("node_not_switchable")
            if st["status"][j] != ON:
                reasons.append("interlock_or_state")
            mg = self.pc.get("gate_timing_margin_s", 15)
            self.move_times[j] = [x for x in self.move_times[j] if t - x < 3600 + mg]
            if self.move_times[j] and t - self.move_times[j][-1] < self.pc["min_dwell_s"] + mg:
                reasons.append("phase_change_dwell")
            if len(self.move_times[j]) >= self.pc["max_changes_per_node_per_h"]:
                reasons.append("max_phase_changes_per_hour")
            if rec.get("to") is None or rec["to"] == st["phase"][j] or not 0 <= rec["to"] < 3:
                reasons.append("invalid_target")
        hard = list(reasons)
        estimate = {}
        final = dict(rec)
        decision = "reject" if hard else "approve"
        if self.verify_electrical and not hard and act in ("move", "restore"):
            ok, estimate, why = self._electrical(final, st, thermal)
            if not ok and act == "move":
                alt = [q for q in range(3) if q not in (st["phase"][j], rec["to"])]
                for q in alt:
                    trial = dict(rec, to=q)
                    ok2, est2, why2 = self._electrical(trial, st, thermal)
                    if ok2 and est2["I_post"].max() < estimate["I_post"].max():
                        final, estimate, ok, decision = trial, est2, True, "modify"
                        reasons.append(f"target_changed_{'ABC'[rec['to']]}->{'ABC'[q]}")
                        break
            if not ok:
                decision = "reject"
                reasons += why
        if decision in ("approve", "modify"):
            if act == "move":
                self.move_times[j].append(t)
            elif act in ("shed", "defer", "restore"):
                self.ops[j].append(t)
                if act != "restore":
                    self.off_since[j] = t
        return decision, final, reasons, estimate

    def _electrical(self, rec, st, thermal):
        j, act = rec["node"], rec["action"]
        e = self.est
        ph = int(st["phase"][j])
        kw = st["node_kw"][j]
        bf = 1 + (self.l1["flex_recovery_extra_frac"] if (act == "restore" and st["status"][j] == DEFERRED) else 0)
        dP = e.delta_p(act, j, kw, ph, rec.get("to"), st["status"][j], bf)
        i_post, n_post, v_post = e.post_state(st["I"], st["V"], st["I_N"], st["vmin_phase"], dP)
        phase = rec["to"] if act == "move" else ph
        est = {"I_pre": st["I"], "I_post": i_post, "IN_post": n_post,
               "Vmin_post": np.round(v_post, 4), "current_check_phase": phase}
        why = current_limit_reasons(act, phase, st["I"], i_post, e.m_I, self.cfg)
        changed = np.flatnonzero(dP > 0)
        if n_post + e.m_N > self.lim["neutral_current_max_A"] and n_post > st["I_N"]:
            why.append("neutral_limit")
        for q in changed:
            if v_post[q] - e.m_V < self.lim["v_min_pu"]:
                why.append("voltage_limit")
        if thermal is not None:
            k_eq = float(np.sqrt(np.mean(i_post ** 2)))
            hs = thermal.predict_hotspot(k_eq, float(i_post.max()) + e.m_I, 1800)
            est["hotspot_30min"] = round(hs, 1)
            if hs > self.lim["hotspot_max_C"]:
                why.append("hotspot_limit")
        return not why, est, why
