"""Part 2 cyber layer: identical disturbances across levels, node safe mode, no network use."""
import numpy as np
import pytest

from lvtwin.controllers import Level1
from lvtwin.cyber import CyberInterface
from lvtwin.level2 import Level2
from lvtwin.metrics import compute
from lvtwin.scenarios import load_config, generate
from lvtwin.sim import run

cfg, cc, study = load_config()
APK = 1000 / (230.94 * cfg["load_pf"]) / 144.34


def _p2(level, case=13, seed=4242, dur=24):
    scn = generate(cc, cfg, case, seed, dt_s=1, duration_h=dur)
    ctrl = Level1(cfg, scn["nodes"], APK) if level == "L1P2" else Level2(cfg, scn, APK, variant="R", models_dir=None)
    plant, iface, _ = run(cfg, scn, ctrl, lambda p: CyberInterface(p, cfg, scn, level), engine="numpy")
    return plant, iface, ctrl


@pytest.fixture(scope="module")
def runs():
    return _p2("L1P2"), _p2("L2R")


def test_same_measurement_disturbances(runs):
    (_, a, _), (_, b, _) = runs
    assert a.n_msgs["measurement"] == b.n_msgs["measurement"]


def test_safe_mode_during_outage(runs):
    (_, a, _), _ = runs
    assert a.safe_mode_node_s > 0


def test_level2_fallback_on_comm_loss(runs):
    _, (_, _, ctrl) = runs
    assert ctrl.n_fallback >= 1


