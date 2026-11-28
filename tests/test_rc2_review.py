"""Regression tests for the RC1 review fixes."""
import json

import numpy as np
import pandas as pd
import pytest

from lvtwin.ai import event_metrics
from lvtwin.decision_audit import decision_audit
from lvtwin.scenarios import ROOT, load_config
from lvtwin.stats import compare, holm_adjust
from lvtwin.study_run import settings_for, study_identity, test_jobs as planned_jobs


def test_alarm_from_previous_overload_cannot_match_next_onset():
    over = np.zeros(58, dtype=bool)
    over[19:26] = True
    over[36:45] = True
    minutes = np.arange(10, 51)
    alarms = np.isin(minutes, [16, 24, 34])
    assert event_metrics(alarms, over, minutes, lookback=15) == (1, 1, [2])
    assert event_metrics(minutes == 24, over, minutes, lookback=15) == (1, 0, [])


def test_lead_windows_use_absolute_minute_and_exclude_left_censoring():
    over = np.zeros(100, dtype=bool)
    over[15:20] = True
    over[70:80] = True
    minutes = np.arange(40, 91)
    assert event_metrics(minutes == 62, over, minutes) == (1, 1, [8])


def test_paired_ratio_interval_respects_zero_candidate_numerator():
    result = compare([1, 10, 100], [0, 0, 0])
    assert result["rel_ci_lo"] == result["rel_ci_hi"] == -100
    result = compare([0, 10, 100], [2, 2, 2])
    assert np.isnan(result["rel_ci_hi"])
    assert holm_adjust([0.01, None, 0.03, 0.08]) == pytest.approx([0.04, None, 0.09, 0.16], abs=1e-12)


def test_full_manifest_preserves_all_case15_seed_pairs(tmp_path):
    _, _, study = load_config()
    settings = settings_for(study, "full")
    _, manifest, _ = study_identity(tmp_path, ROOT, "numpy", "full", "1", study, settings)
    assert len(planned_jobs(manifest, "all")) == 1960
    assert len(manifest["cases"]["15"]) == 60
    assert len({(level, seed) for level, case, seed, _ in planned_jobs(manifest, 2) if case == 15}) == 120
    study["final_case15_seeds"] = 20
    with pytest.raises(ValueError, match="even with zero events"):
        settings_for(study, "full")


def test_decision_audit_separates_scopes_and_checks_approvals(tmp_path):
    cfg, _, _ = load_config()
    logs = tmp_path / "logs" / "L2"
    logs.mkdir(parents=True)
    safe = {"original_unsafe": False, "actual_unsafe": False, "candidate_id": 1, "injected": False}
    approved = {**safe, "action": "restore", "decision": "approve", "est_I_post": [0.6, 0.5, 0.5],
                "est_I_pre": [0.5, 0.5, 0.5], "actual_I_post": [0.8, 0.5, 0.5],
                "current_margin_pu": 0.1, "est_current_check_phase": 0}
    rejected = {**safe, "decision": "reject", "action": "move"}
    for case, decision in ((4, approved), (15, rejected)):
        (logs / f"c{case:02d}_s1.json").write_text(json.dumps({"gate": [decision]}))
    df = pd.DataFrame([{"case": c, "seed": 1, "level": "L2", "gate_normal_n": 1, "gate_injected_n": 0}
                       for c in (4, 15)])
    gates, margins = decision_audit(tmp_path, df, cfg)
    assert dict(zip(gates.scope, gates.safe_rejected)) == {"case 15": 1, "cases 1–14": 0}
    assert margins.iloc[0].max_abs_error_pu == pytest.approx(0.2)
    assert margins.iloc[0].upper_error_coverage_pct == 0
    assert margins.iloc[0].current_screen_would_reject == 1
