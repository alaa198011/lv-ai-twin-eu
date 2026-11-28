"""Hand calculations and engine cross-check (roadmap §7.3)."""
import numpy as np
import pytest

from lvtwin.scenarios import load_config, build_nodes
from lvtwin import engine_np

cfg, cases_cfg, study = load_config()
nodes = build_nodes(cfg)


def engines():
    out = [engine_np.Engine(cfg, nodes)]
    try:
        from lvtwin import engine_dss
        out.append(engine_dss.Engine(cfg, nodes))
    except ImportError:
        pass
    return out


def kw_vec(eng, per_node):
    kw = np.zeros(len(eng.slots))
    for i, (key, _, p) in enumerate(eng.slots):
        if key[0] != "evt" and nodes[key[0]]["home_phase"] == p:
            kw[i] = per_node[key[0]]
    return kw


def test_rated_current():
    e = engine_np.Engine(cfg, nodes)
    assert abs(e.i_rated - 144.34) < 0.05


@pytest.mark.parametrize("eng", engines(), ids=lambda e: e.name)
def test_single_load_current(eng):
    per = np.zeros(len(nodes))
    per[0] = 10.0
    r = eng.solve(kw_vec(eng, per))
    v = r["V_pu"][0, 0] * eng.v_ph   # bus b1 is where N01 sits
    expect = 10000 / (v * cfg["load_pf"])
    assert abs(r["I"][0] - expect) / expect < 0.02
    assert abs(r["I_N"] - r["I"][0]) / r["I"][0] < 0.03       # the neutral carries it back


@pytest.mark.parametrize("eng", engines(), ids=lambda e: e.name)
def test_balanced_neutral_small(eng):
    per = np.array([n["kw"] for n in nodes]) * 0.8
    r = eng.solve(kw_vec(eng, per))
    assert r["I_N"] < 3.0


@pytest.mark.parametrize("eng", engines(), ids=lambda e: e.name)
def test_neutral_follows_imbalance(eng):
    per = np.array([n["kw"] * (1.2 if n["home_phase"] == 0 else 0.6) for n in nodes])
    r = eng.solve(kw_vec(eng, per))
    i = r["I"]
    expect = abs(np.sum(i * np.exp(-2j * np.pi / 3 * np.arange(3))))
    assert abs(r["I_N"] - expect) / expect < 0.10


def test_numpy_matches_opendss():
    es = engines()
    if len(es) < 2:
        pytest.skip("OpenDSS not installed")
    per = np.array([n["kw"] * (1.3 if n["home_phase"] == 1 else 0.7) for n in nodes])
    r1, r2 = (e.solve(kw_vec(e, per)) for e in es)
    assert np.allclose(r1["I"], r2["I"], rtol=0.01)
    assert abs(r1["I_N"] - r2["I_N"]) / r2["I_N"] < 0.02
    assert abs(r1["loss_line_kW"] - r2["loss_line_kW"]) / r2["loss_line_kW"] < 0.02
