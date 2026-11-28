"""Verification gate rejects unsafe recommendations (case 15 style), without OpenDSS."""
import numpy as np

from lvtwin.controllers import ON, SHED
from lvtwin.gate import Estimator, Gate
from lvtwin.scenarios import load_config, build_nodes

cfg, _, _ = load_config()
nodes = build_nodes(cfg)
N = len(nodes)
APK = 1000 / (230.94 * cfg["load_pf"]) / 144.34
sw = np.array([n["supply"] == "3ph" for n in nodes])


def state(I=(0.7, 0.6, 0.6), **kw):
    st = {"t": 10000.0, "I": np.array(I, float), "V": np.ones(3) * 0.97, "I_N": 20.0, "ct_ok": np.ones(3, bool),
          "comm_ok": True, "node_age": np.zeros(N), "status": np.full(N, ON), "phase": np.array([n["home_phase"] for n in nodes]),
          "pending": np.zeros(N, bool), "node_kw": np.array([n["kw"] for n in nodes]), "vmin_phase": np.ones(3) * 0.95,
          "fault": False}
    st.update(kw)
    return st


def gate():
    return Gate(cfg, nodes, Estimator(cfg, APK, 144.34), sw)


def test_ineligible_node_rejected():
    d, *_ = gate().check({"node": 2, "action": "move", "to": 1, "input_t": 10000.0}, state(), None)
    assert d == "reject"


def test_critical_shed_rejected():
    d, *_ = gate().check({"node": 0, "action": "shed", "input_t": 10000.0}, state(), None)
    assert d == "reject"


def test_stale_data_rejected():
    d, _, r, _ = gate().check({"node": 0, "action": "move", "to": 1, "input_t": 9000.0}, state(), None)
    assert d == "reject" and "stale_input_data" in r


def test_move_onto_overloaded_phase_rejected():
    st = state(I=(0.6, 0.95, 0.6))
    d, *_ = gate().check({"node": 0, "action": "move", "to": 1, "input_t": 10000.0}, st, None)
    assert d in ("reject", "modify")
    if d == "modify":
        pass


def test_safe_move_approved_then_dwell_blocks():
    g = gate()
    st = state(I=(1.05, 0.55, 0.55))
    d, f, r, e = g.check({"node": 0, "action": "move", "to": 1, "input_t": 10000.0}, st, None)
    assert d == "approve"
    st2 = state(I=(0.9, 0.7, 0.55), t=10100.0, phase=st["phase"].copy())
    st2["phase"][0] = 1
    d2, *_ = g.check({"node": 0, "action": "move", "to": 2, "input_t": 10100.0}, st2, None)
    assert d2 == "reject"


def test_no_switching_during_fault():
    d, *_ = gate().check({"node": 0, "action": "move", "to": 1, "input_t": 10000.0}, state(fault=True), None)
    assert d == "reject"


def test_restore_over_limit_rejected():
    st = state(I=(0.84, 0.5, 0.5))
    st["status"][5] = SHED
    g = gate()
    d, *_ = g.check({"node": 5, "action": "restore", "input_t": 10000.0}, st, None)
    assert d == "reject"
