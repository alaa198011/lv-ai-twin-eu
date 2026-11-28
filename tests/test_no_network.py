"""No cloud dependency: a Level 2 run completes with all socket creation blocked."""
import socket

from lvtwin.cyber import CyberInterface
from lvtwin.level2 import Level2
from lvtwin.scenarios import load_config, generate
from lvtwin.sim import run

cfg, cc, study = load_config()
APK = 1000 / (230.94 * cfg["load_pf"]) / 144.34


def test_no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    scn = generate(cc, cfg, 4, 11, dt_s=1, duration_h=2)
    ctrl = Level2(cfg, scn, APK, variant="R", models_dir=None)
    run(cfg, scn, ctrl, lambda p: CyberInterface(p, cfg, scn, "L2R"), engine="numpy")
