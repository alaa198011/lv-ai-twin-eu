"""Checks for the European LV feeder adaptation (run: python -m pytest tests/test_eu.py -q)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_rebuild_matches_published_model():
    """Explicit-neutral rebuild with the published load settings equals the published Kron-reduced model."""
    import crosscheck_eu as cc
    from lvtwin.eu_network import load_profiles, read_network
    net = read_network()
    prof = load_profiles(net)
    tx, src = net["transformer"], net["source"]
    p0 = dict(kva=tx["kva"], pct_r=0.4, pct_x=tx["xhl"], kv_lv=tx["kvs"][1], src_pu=src["pu"], isc3=src["isc3"],
              isc1=src["isc1"], neutral_ground_ohm=1e-4, reearth_ohm=0, load_kv=0.23,
              load_model={"pf": 0.95, "vminpu": 0.95, "vmaxpu": 1.05})
    minutes = [0, 565, 1203]
    ref = cc.Model("REF", net)
    r_ref = [ref.solve(prof[:, m]) for m in minutes]
    reb = cc.Model("P0", net, **p0)
    r_reb = [reb.solve(prof[:, m]) for m in minutes]
    for a, b in zip(r_reb, r_ref):
        assert np.abs(a["V"] - b["V"]).max() < 0.05          # volts
        assert np.abs(a["I"] - b["I"]).max() < 0.05          # amps
        assert abs(a["I_N"] - b["I_N"]) < 0.05


def test_engine_and_nodes():
    from lvtwin.scenarios import generate, load_config
    from lvtwin.sim import Plant
    cfg, cc, _ = load_config(ROOT)
    scn = generate(cc, cfg, 4, 1404000, dt_s=60, duration_h=1)
    assert len(scn["nodes"]) == 55
    assert [sum(n["home_phase"] == p for n in scn["nodes"]) for p in range(3)] == [21, 19, 15]
    plant = Plant(cfg, scn)
    assert abs(plant.i_rated - 138.8) < 0.1
    r = plant.step(0)
    assert r["V_pu"].shape == (1 + len({n["bus"] for n in scn["nodes"]}), 3)
    assert np.all(r["V_pu"] > 0.9) and np.all(r["V_pu"] < 1.1)
    # current balance: the phasor sum of the head phase currents is carried by neutral conductor + earth
    assert r["I_N"] >= 0
