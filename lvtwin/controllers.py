"""Level 0 and Level 1 controllers.

Both see an Observation (Tier 1 view of the system) and return a list of Command dicts:
  {"node": j, "action": "defer"|"shed"|"restore"|"move", "to": phase (move only), "reason": str}
In Part 1 the observation holds exact simulated values and commands apply directly.
In Part 2 (Level 1-P2) the SAME Level1 class receives noisy, delayed, possibly missing measurements built by
the virtual Tier 1 from MQTT messages, and its commands travel over the virtual MQTT bus. Rules are unchanged.
"""
from dataclasses import dataclass, field

import numpy as np

ON, DEFERRED, SHED, TRANSFER, DEAD = 0, 1, 2, 3, 4
STATUS_NAME = {ON: "on", DEFERRED: "deferred", SHED: "shed", TRANSFER: "transfer", DEAD: "dead"}


@dataclass
class Observation:
    t: float
    I_pu: np.ndarray            # transformer phase currents, pu (NaN = missing)
    V_pu: np.ndarray            # transformer-side phase voltages, pu (NaN = missing)
    I_N_A: float
    node_kw: np.ndarray         # last metered kW while on (kept while the node is off)
    node_age_s: np.ndarray      # age of the last node message
    status: np.ndarray          # believed node status codes
    phase: np.ndarray           # believed node phases
    pending: np.ndarray         # command outstanding (no ack yet)
    ambient_C: float = 25.0
    comm_ok: bool = True
    ct_valid: np.ndarray = field(default_factory=lambda: np.ones(3, bool))


class Level0:
    name = "L0"

    def __init__(self, *a, **k):
        self.events = []

    def step(self, obs):
        return []


class Level1:
    """Fixed-threshold, fixed-priority load control: defer flexible, then shed non-critical, on the
    overloaded phase; hysteresis, minimum on/off times, max operations per load per hour, gradual restore.
    Never moves a load between phases, never touches critical loads, never restores onto a dead phase."""
    name = "L1"

    def __init__(self, cfg, nodes, amp_per_kw):
        self.c = cfg["level1"]
        self.nodes = nodes
        self.amp_per_kw = amp_per_kw          # pu phase current per kW (fixed nameplate conversion)
        self.events = []
        self.last_action = -1e9
        self.shed_since = None
        self.rest_since = None
        self.ops = [[] for _ in nodes]        # times of shed/defer/restore per node
        self.off_since = np.full(len(nodes), -1e9)
        self.on_since = np.full(len(nodes), -1e9)

    @staticmethod
    def _persist(since, cond, t):
        return (t if since is None else since) if cond else None

    def _ops_ok(self, j, t):
        self.ops[j] = [x for x in self.ops[j] if t - x < 3600]
        return len(self.ops[j]) < self.c["max_ops_per_load_per_h"]

    def _record(self, j, t, act):
        self.ops[j].append(t)
        self.last_action = t
        if act == "restore":
            self.on_since[j] = t
        else:
            self.off_since[j] = t

    def load_control(self, obs, tag="L1", phase_override=None):
        """One application of rules 1-3. Returns a list with at most one command."""
        c, t = self.c, obs.t
        i = np.where(np.isnan(obs.I_pu), -np.inf, obs.I_pu)   # missing CT: that phase cannot trigger
        imax = float(np.max(i))
        dead = obs.V_pu < 0.5                                   # faulted / de-energised phase (NaN -> False)
        self.shed_since = self._persist(self.shed_since, imax > c["shed_on_loading"], t)
        all_valid = np.all(np.isfinite(obs.I_pu))
        self.rest_since = self._persist(self.rest_since, all_valid and imax < c["restore_below_loading"], t)
        if t - self.last_action < c["min_action_interval_s"]:
            return []
        if self.shed_since is not None and t - self.shed_since >= c["shed_persist_s"]:
            h = int(np.argmax(i)) if phase_override is None else phase_override
            for prio, act in (("flexible", "defer"), ("non_critical", "shed")):
                cands = [(obs.node_kw[j], j) for j, n in enumerate(self.nodes)
                         if n["priority"] == prio and obs.status[j] == ON and obs.phase[j] == h
                         and not obs.pending[j] and self._ops_ok(j, t)
                         and t - self.on_since[j] >= n["min_on_s"]]
                if cands:
                    _, j = max(cands)
                    self._record(j, t, act)
                    return [{"node": j, "action": act, "reason": f"{tag}: I_{'ABC'[h]}>{c['shed_on_loading']:.2f}pu"}]
            return []
        if self.rest_since is not None and t - self.rest_since >= c["restore_persist_s"]:
            for st in (DEFERRED, SHED):
                for j, n in enumerate(self.nodes):
                    if obs.status[j] != st or obs.pending[j] or t - self.off_since[j] < n["min_off_s"]:
                        continue
                    p = obs.phase[j]
                    if dead[p] or not self._ops_ok(j, t):
                        continue
                    est = obs.node_kw[j] * (1 + (c["flex_recovery_extra_frac"] if st == DEFERRED else 0))
                    if i[p] + est * self.amp_per_kw < c["restore_below_loading"]:
                        self._record(j, t, "restore")
                        self.rest_since = t
                        return [{"node": j, "action": "restore", "reason": f"{tag}: loading below restore threshold"}]
        return []

    def step(self, obs):
        return self.load_control(obs)
