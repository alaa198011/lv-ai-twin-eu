"""Level 0 / Level 1 acceptance (roadmap §9.5) and reproducibility."""
import numpy as np

from lvtwin.controllers import Level0, Level1, SHED, DEFERRED
from lvtwin.metrics import compute
from lvtwin.scenarios import load_config, generate
from lvtwin.sim import run, DirectInterface

cfg, cc, study = load_config()


def _run(level, case, seed=123, dt=10, dur=24):
    scn = generate(cc, cfg, case, seed, dt_s=dt, duration_h=dur)
    apk = 1000 / (230.94 * cfg["load_pf"]) / 144.34
    ctrl = Level0() if level == 0 else Level1(cfg, scn["nodes"], apk)
    plant, iface, _ = run(cfg, scn, ctrl, DirectInterface, engine="numpy")
    return plant, iface, compute(plant, iface.events, cfg)


def test_deterministic():
    a = _run(1, 4)[2]
    b = _run(1, 4)[2]
    for k in ("I_N_mean_A", "overload_s", "hotspot_peak_C", "service_cost", "n_load_actions"):
        assert a[k] == b[k]


def test_level0_and_level1_same_scenario():
    s1 = generate(cc, cfg, 5, 77, dt_s=10)
    s2 = generate(cc, cfg, 5, 77, dt_s=10)
    assert np.array_equal(s1["demand"], s2["demand"])


def test_level1_rules():
    plant, iface, m = _run(1, 4)
    assert m["n_phase_changes"] == 0
    assert m["critical_min_lost_control"] == 0
    assert m["n_load_actions"] > 0
    assert m["overload_s"] < _run(0, 4)[2]["overload_s"]
    # max operations per load per hour
    ev = iface.events
    for node in {e["node"] for e in ev}:
        ts = sorted(e["t_s"] for e in ev if e["node"] == node)
        for t in ts:
            assert sum(1 for x in ts if t <= x < t + 3600) <= cfg["level1"]["max_ops_per_load_per_h"]


def test_no_restore_onto_faulted_phase():
    plant, iface, m = _run(1, 11)
    assert m["unsafe_fault_actions"] == 0
    assert m["protection_events"] >= 3


def test_part2_streams_do_not_change_part1():
    a = generate(cc, cfg, 12, 999, dt_s=10)
    b = generate(cc, cfg, a["base_case"], 999, dt_s=10)
    # case 12 reuses the base pattern; only the Part 2 disturbance settings differ
    assert a["p2"].get("ct_wrong") is not None and b["p2"].get("ct_wrong") is None
