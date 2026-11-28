"""Tests for the merged Debian package: fixed limits, runner, final check and launchers."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from lvtwin.scenarios import ROOT, load_config
from lvtwin.study_run import STAT_LIMITS, planned_manifest, settings_for, study_identity

sys.path.insert(0, str(ROOT))
import run_study  # noqa: E402

LAUNCHERS = ("1_setup.sh", "2_quick_check.sh", "3_full_study.sh", "4_resume.sh")


def test_decision_limits_and_margin_floor_are_fixed():
    _, _, study = load_config()
    limits = study["decision_limits"]
    assert all(limits[name] is not None for name in STAT_LIMITS)
    assert limits["service_noninferiority_margin_kWh"] == 0.5
    assert limits["central_equivalence_margin_vuf_pp"] == 0.10
    assert limits["unsafe_episode_rate_upper_limit"] == 0.05
    assert study["multiplicity"] == {"method": "holm", "alpha": 0.05}
    assert study["estimator_current_margin_floor_pu"] == 0.0
    text = (ROOT / "DECISION_LIMITS.md").read_text(encoding="utf-8")
    assert "`estimator_current_margin_floor_pu` | **0.0 pu**" in text and "0.5 kWh" in text


def test_runner_counts_match_rc2_design():
    test, pilot = run_study._expected_counts("full")
    assert test == 1960
    assert pilot == 2 * 11 * 4 + 4 * (14 + 14)
    _, _, study = load_config()
    manifest = planned_manifest(study, settings_for(study, "full"))
    assert len(manifest["cases"]["15"]) == 60 and len(manifest["cases"]["1"]) == 20


def test_new_output_folder_accepts_runner_helper_files(tmp_path):
    _, _, study = load_config()
    settings = settings_for(study, "smoke")
    (tmp_path / "run_log.txt").write_text("log\n")
    (tmp_path / ".runner.pid").write_text("1\n")
    _, manifest, _ = study_identity(tmp_path, ROOT, "numpy", "smoke", "1", study, settings)
    assert manifest == planned_manifest(study, settings)
    other = tmp_path / "other"
    other.mkdir()
    (other / "stray.csv").write_text("x\n")
    with pytest.raises(RuntimeError, match="without a study manifest"):
        study_identity(other, ROOT, "numpy", "smoke", "1", study, settings)


def test_progress_parser_reads_runner_lines():
    progress = run_study.Progress(100)
    progress.feed("[Part 2 test] 40 runs to do (10 already done), 4 workers\n")
    progress.feed("[Part 2 test] 7/40 done, 1.0 min elapsed, ~5 min left\n")
    assert progress.done() == (7, 7)
    resumed = run_study.Progress(100, already_done=30)
    resumed.feed("[Part 2 test] 4/40 done, 1.0 min elapsed, ~5 min left\n")
    assert resumed.done() == (34, 4)


def test_saved_rows_are_counted_on_resume(tmp_path):
    (tmp_path / "pilot").mkdir()
    (tmp_path / "runs.csv").write_text("level,case\nL0,1\nL1,1\n")
    (tmp_path / "pilot" / "runs_p2.csv").write_text("level,case\nL2,4\n")
    assert run_study._rows_saved(tmp_path) == 3


def test_final_check_reports_failure_on_empty_folder(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "check_results.py"), "smoke", "--out", str(tmp_path)],
                            capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 1
    assert "PASS  Decision limits are set (not pending)" in result.stdout
    assert "FAIL  File present: REPORT.md" in result.stdout
    assert (tmp_path / "CHECK_RESULTS.txt").is_file()


@pytest.mark.parametrize("name", LAUNCHERS)
def test_launchers_are_valid_bash_and_executable(name):
    path = ROOT / name
    assert os.access(path, os.X_OK)
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
    assert path.read_text().startswith("#!/usr/bin/env bash")


def test_launcher_without_venv_explains_setup(tmp_path):
    for name in ("_common.sh", "2_quick_check.sh"):
        (tmp_path / name).write_text((ROOT / name).read_text())
    result = subprocess.run(["bash", str(tmp_path / "2_quick_check.sh")], capture_output=True, text=True)
    assert result.returncode == 1 and "1_setup.sh" in result.stdout


def test_no_windows_launchers_left():
    assert not list(ROOT.glob("*.bat"))
