"""Central feeder-wide phase-selection benchmark using received telemetry."""
import numpy as np

from .controllers import ON
from .engine_np import Engine
from .level2 import Level2


class Centralized(Level2):
    """Rank eligible single-node transfers using a private power-flow model.

    Uses the same observation and communication interface as L2. The model
    has no access to the plant, oracle, or future measurements.
    """

    def __init__(self, cfg, scn, amp_per_kw, models_dir):
        super().__init__(cfg, scn, amp_per_kw, models_dir=models_dir, level="L2C", require_model=True)
        self.model = Engine(cfg, self.nodes)

    def _select_move(self, obs, st, I, ctrl_fc):
        movable = self._movable(obs, st)
        if not movable or st["fault"]:
            return None
        model = self.model
        loads = np.zeros(len(model.slots))
        for j in np.flatnonzero(obs.status == ON):
            slot = model.slot_index.get((int(j), int(obs.phase[j])))
            if slot is not None:
                loads[slot] = max(0.0, obs.node_kw[j])
        current = model.solve(loads)["I"] / self.i_rated
        base = self._cost(current)
        best = None
        for j in movable:
            phase = int(obs.phase[j])
            source = model.slot_index[(int(j), phase)]
            for target in range(3):
                if target == phase:
                    continue
                trial = loads.copy()
                trial[model.slot_index[(int(j), target)]] = loads[source]
                trial[source] = 0.0
                predicted = model.solve(trial)["I"] / self.i_rated
                if predicted[target] > self.pc["receiving_phase_max_pu"]:
                    continue
                cost = self._cost(predicted) + self.pc["cost_weights"]["switching"]
                cost += self.pc["cost_weights"]["interruption"] * loads[source] * self.pc["break_before_make_s"] / 3600
                if best is None or cost < best[0]:
                    best = (cost, int(j), target)
        if best is None or base - best[0] < self.pc["min_improvement_pu"]:
            return None
        return {"node": best[1], "action": "move", "to": best[2],
                "input_t": obs.t, "why": "central_power_flow_search"}
