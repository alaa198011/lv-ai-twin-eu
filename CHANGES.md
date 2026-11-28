# What this package is: rc2 study design + v2 runner, for Debian 13

Date: 27 November 2026. This package merges two earlier packages that both started from release candidate 1 (rc1):

- **rc2** (`lv_ai_twin`, STUDY_PROTOCOL.md): the better study design.
- **v2** (`lv_ai_twin_final_study`): the one-command runner, final-check script and fixed decision limits, written
  for Windows.

## Taken from rc2 (unchanged)

All of `lvtwin/` and `run_all.py` come from rc2, so the study design is rc2's:

- **60 paired seeds for case 15** (unsafe-request challenge), 20 per case for cases 1–14: **1,960 test runs**.
- **Holm correction built into the analysis** (C1 family per group; the two equivalence strata).
- **Equivalence tests per stratum**: L2-C vs L2-U, cases 4–5 and cases 12–14 separately, Holm-adjusted TOST.
- **Estimator-margin coverage check** (`decision_audit.py` → `estimator_margin_coverage.csv`) and the
  `estimator_current_margin_floor_pu` setting.
- Service and violation guardrails per group (`service_guardrails.csv`), matched switching counts
  (`switching_checks.csv`), the rc2 lead-time matching and ratio-of-means relative CIs.
- rc2's 40 tests.

**Physics, controllers and seeds are not changed**: `sim.py`, `metrics.py`, `controllers.py`, `scenarios.py`,
`thermal.py`, `engine_*.py`, `cyber.py`, `gate.py`, `level2.py`, `central.py`, `runner.py`, `stage2.py`, `ai.py`,
`config/feeder.yaml`, `config/cases.yaml` and the seed bases are byte-identical to rc2.

## Taken from v2 (adapted to rc2)

| File | Change needed for rc2 |
|---|---|
| `run_study.py` (one command: all stages, progress with time left, log, lock clean-up, final check, results zip) | Run counts now include the 60 case-15 seeds (1,960 test runs + 200 pilot runs) |
| `check_results.py` (final check, writes `CHECK_RESULTS.txt`) | Checks rc2's output files (`estimator_margin_coverage.csv`, `service_guardrails.csv`, `switching_checks.csv`), the 60 case-15 seeds, and that the gate margin used the fixed floor |
| `DECISION_LIMITS.md` | Rewritten for rc2's limits plus the estimator floor |
| `lvtwin/study_run.py` | Two small additions: a new output folder may already hold the runner's `run_log.txt` / `.runner.pid`; the seed list is built by one shared function (`planned_manifest`) used by the runner and the final check. Same seeds as rc2. |
| `lvtwin/report.py`, `lvtwin/final_report.py` | Reports written explicitly as UTF-8 (from v2) |

v2's own analysis changes (its `gate_audit.py`, its Holm/lead-time/ratio code) are **not** used, because rc2 covers
the same review points in its own way.

## New for Debian

- `1_setup.sh`, `2_quick_check.sh`, `3_full_study.sh`, `4_resume.sh` (+ shared `_common.sh`) replace the Windows
  `.bat` files. They use a `python3 -m venv` environment in `.venv`, block suspend with `systemd-inhibit` while
  running, and accept `--workers N` and `--background`.
- `README.md` rewritten for Debian 13 (apt packages: `python3 python3-venv unzip`).
- `tests/test_merged_package.py`: 12 tests for the fixed limits, the run counts, the runner's helper files and
  progress parsing, the final check and the launchers.

## Decision limits (see DECISION_LIMITS.md)

| Setting | rc2 | This package |
|---|---|---|
| Service non-inferiority margin | 0.0 kWh | **0.5 kWh** |
| Estimator current-margin floor | 0.0 pu, to be set by hand from a pilot | **0.0 pu**, now fixed with pilot evidence (no manual pilot needed) |
| Centralized equivalence margin | 0.10 pp VUF | 0.10 pp VUF (kept) |
| Case-15 unsafe-episode limit | 0.05 | 0.05 (kept) |
| Multiplicity | Holm, α = 0.05 | Holm, α = 0.05 (kept) |

## Validation of this package

Run on 27 Nov 2026 on a 4-core Linux cloud machine, Python 3.13.18, pinned requirements, OpenDSS.

**Tested**

- `1_setup.sh` on a fresh copy: created `.venv`, installed the pinned packages, loaded OpenDSS, **51 of 51 tests
  passed**. After the last small runner change the suite was run again: **52 of 52 pass** (rc2's 40 + 12 new).
- **Planning pilot** (`run_all.py --mode full --stage pilot`, 1,400,000-series seeds, 376 runs, 64 min): used to fix
  the estimator floor and the run-time estimate. Summary files are in `planning_pilot/`.
- **Quick check through the launcher** (`2_quick_check.sh --background`): 104 runs, all seven levels, both reports,
  **final check: ALL CHECKS PASSED**. About 22 min of running on 4 workers.
- **Hard stop and resume:** the quick check was killed with `kill -9` during Part 2 (simulating a power cut). The
  left-over lock was removed automatically, `4_resume.sh quick` continued, finished runs were skipped and the final
  check passed. Runs that had not yet been saved (results are saved in batches of 20) were simply run again.
- After the quick check, the progress counter was changed to also count runs saved before a resume (cosmetic; the
  new unit tests cover it).

**Not tested**

- **The full study (1,960 runs) was not run here**: about 26 CPU-hours, too long for the test machine. Its pieces
  (full-mode training, calibration and every Part 2 level on 24-hour episodes) all ran in the pilot.
- Debian 13 itself and the ZBook: tested on another Linux with the same Python 3.13. `systemd-inhibit` (sleep
  blocking) could not be used on the test machine, so the launchers fell back to their warning; on a Debian desktop it
  should work.
- Hardware (Raspberry Pi, ESP32-S3), real MQTT and switching transients remain lab work.
