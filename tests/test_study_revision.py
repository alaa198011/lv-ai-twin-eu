"""Regression checks for the revised comparison and study integrity."""
import builtins
import importlib
from pathlib import Path
import sys

import pandas as pd
import pytest

from lvtwin.evaluation import centralized_equivalence, execution_summary, paired_case15, paired_service_ok
from lvtwin.runner import build_controller, gate_metrics
from lvtwin.scenarios import ROOT, generate, load_config
from lvtwin.study_run import settings_for, study_identity, test_jobs as planned_jobs, validate_rows

from test_gate import gate as make_gate, state


def test_numpy_fallback_has_no_opendss_import(monkeypatch):
    import lvtwin.sim as sim

    real_import = builtins.__import__

    def without_dss(name, *args, **kwargs):
        if name == "opendssdirect":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_dss)
    monkeypatch.delitem(sys.modules, "lvtwin.engine_np", raising=False)
    importlib.import_module("lvtwin.engine_np")
    cfg, cases, _ = load_config()
    scn = generate(cases, cfg, 4, 4, duration_h=0.1)
    assert sim.Plant(cfg, scn, engine="numpy").eng.name == "numpy"


def test_gate_ablation_skips_electrical_check_preserving_eligibility():
    gate, st = make_gate(), state(I=(1.05, 0.55, 0.55))
    gated = gate.check({"node": 0, "action": "move", "to": 1}, st, None)
    assert gated[0] == "approve"

    gate, st = make_gate(), state(I=(1.05, 0.55, 0.55))
    gate.verify_electrical = False

    def unexpected(*args):
        pytest.fail("electrical screening must be skipped in the ablation")

    gate._electrical = unexpected
    assert gate.check({"node": 0, "action": "move", "to": 1}, st, None)[0] == "approve"
    assert gate.check({"node": 0, "action": "move", "to": 2}, st, None)[0] == "reject"
    assert gate.check({"node": 2, "action": "move", "to": 1}, st, None)[0] == "reject"


@pytest.mark.parametrize("level", ["L2", "L2U", "L2C"])
def test_ai_label_requires_model(tmp_path, level):
    cfg, cases, _ = load_config()
    scenario = generate(cases, cfg, 4, 4, duration_h=0.1)
    with pytest.raises(RuntimeError, match="trained AI model"):
        build_controller(level, cfg, scenario, 0.03, tmp_path)


def test_matrix_and_frozen_configuration(tmp_path):
    _, _, study = load_config()
    settings = settings_for(study, "full")
    ident, manifest, _ = study_identity(tmp_path, ROOT, "numpy", "full", "1", study, settings)
    jobs = planned_jobs(manifest, "all")
    assert len(jobs) == 92 * study["final_seeds_per_case"] + 2 * study["final_case15_seeds"]
    assert {lv for lv, c, _, _ in jobs if c == 15} == {"L2", "L2U"}
    assert ident["engine"] == "numpy"
    wrong = dict(settings, n_test=settings["n_test"] + 1)
    with pytest.raises(RuntimeError, match="Study inputs changed"):
        study_identity(tmp_path, ROOT, "numpy", "full", "2", study, wrong)


def test_partial_results_and_model_availability_are_checked():
    identity = {"engine": "numpy", "settings": {"duration_h": 24}}
    common = {"case": 1, "seed": 42, "engine": "numpy", "split": "test", "dt_s": 1, "duration_h": 24,
              "service_cost": 0, "I_N_mean_A": 1, "violations_s": 0, "VUF_mean_pct": 1, "overload_s": 0}
    frame = pd.DataFrame([dict(common, level="L0", ai_available=0)])
    matrix = [("L0", 1, 42, True), ("L2", 1, 42, True)]
    with pytest.raises(RuntimeError, match="1 missing"):
        validate_rows(frame, matrix, identity)
    assert len(validate_rows(frame, matrix, identity, allow_incomplete=True)) == 1
    model_missing = pd.DataFrame([dict(common, level="L0"), dict(common, level="L2", ai_available=0)])
    with pytest.raises(RuntimeError, match="no trained AI"):
        validate_rows(model_missing, matrix, identity)
    duplicated = pd.concat([frame, frame])
    with pytest.raises(RuntimeError, match="duplicate"):
        validate_rows(duplicated, matrix, identity, allow_incomplete=True)


def test_reference_labels_and_episode_bounds():
    counts = gate_metrics([
        {"injected": True, "decision": "modify", "original_unsafe": True, "actual_unsafe": False},
        {"injected": True, "decision": "approve", "original_unsafe": None, "actual_unsafe": None},
        {"injected": True, "decision": "approve", "original_unsafe": True, "actual_unsafe": True},
    ])
    assert counts["gate_injected_unsafe_n"] == 2
    assert counts["gate_injected_false_safe"] == 1
    assert counts["gate_injected_unknown_n"] == 1
    df = pd.DataFrame([
        {"level": lv, "case": 15, "seed": seed, "assessed_executed_n": 1,
         "unsafe_executed_n": int(lv == "L2U"), "unknown_executed_n": int(seed == 2 and lv == "L2")}
        for lv in ["L2", "L2U"] for seed in [1, 2]
    ])
    result = execution_summary(df, 0.10).set_index("level")
    assert result.at["L2", "additional_episodes_with_unknown"] == 1
    assert not result.at["L2", "configured_limit_met"]
    paired = paired_case15(df)
    assert paired["ungated_only"] == 1 and paired["pairs_with_unknown"] == 1


def test_pending_limits_and_equivalence():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [1.1, 2.1, 3.1]})
    assert paired_service_ok(frame, None) is None
    assert paired_service_ok(frame, 0.2)
    assert not paired_service_ok(frame, 0.0)
    data = pd.DataFrame([{"case": case, "seed": seed, "level": lv, "VUF_mean_pct": value,
                          "n_phase_changes": 1}
                         for lv, value in [("L2U", 1.0), ("L2C", 1.03)]
                         for case in [4, 5] for seed in [1, 2, 3]])
    assert centralized_equivalence(data, 0.05)[0]["met"]
    assert centralized_equivalence(data, None)[0]["met"] is None
    data["n_phase_changes"] = 0
    assert centralized_equivalence(data, 0.05)[0]["met"] is None


def test_reference_labels_non_switchable_node_without_missing_slot():
    from lvtwin.cyber import CyberInterface
    from lvtwin.sim import Plant

    cfg, cases, _ = load_config()
    scenario = generate(cases, cfg, 15, 15, duration_h=0.1)
    plant = Plant(cfg, scenario, engine="numpy")
    plant.step(0)
    iface = CyberInterface(plant, cfg, scenario, "L2U")
    request = {"node": 2, "action": "move", "to": 1, "input_t": 0}
    label = iface.oracle(request, 0)
    assert label["actual_unsafe"] is True
    assert "ineligible_node" in label["actual_reason"]
