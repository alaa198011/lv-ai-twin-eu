# LV AI Twin: second-network study on the IEEE European LV Test Feeder

This repository is a copy of the final-study LV AI Twin package, adapted to run the same controller comparison on a
second network, the published IEEE European LV Test Feeder (906 buses, 55 customers). Code, configuration and the
full study results (`results/`) are included as used. Start with `EU_STUDY.md`.

**Read this before using the results:**

- **6 paired seeds per case** (12 for case 15; the main study used 20 and 60), 216 test runs in total.
- **The transformer is 100 kVA, not the published 800 kVA unit.** The published unit is about 14 times this feeder's
  peak load, so no case could load it; all other transformer parameters are kept (see `config/feeder.yaml`).
- **15 of about 19,600 approved actions were unsafe when executed** (cases 1 to 14). The gate blocked all 1,910
  deliberately unsafe requests in case 15, but "no unsafe executions" did not hold exactly on this feeder.
- This study **supports the direction of the main study but does not prove it**, and as a simulation it
  **does not replace hardware tests**.

Licence: MIT (see `LICENSE`).

---

> **This copy is the European LV feeder study (second network), not the final-study package.**
> Read `EU_STUDY.md`. Run it with `crosscheck_eu.py`, `run_eu_study.py`, `eu_ai_eval.py` and `eu_report.py`
> (see EU_STUDY.md section 5). The numbered `.sh` launchers and `run_study.py` below belong to the original
> 3-bus study and are not meant for this configuration. For the final study, use `lv_ai_twin_final_merged.zip` unchanged.

# LV AI Twin: final study package (merged, Debian 13)

This folder runs the complete final simulation study (Part 1 and Part 2, seven controller levels, **1,960 paired
test runs**) and writes the final report. It is set up for Debian 13 with Python 3.13 (for example an HP ZBook with
an Intel i7). You do not need to edit any code or run a pilot by hand.

- What this package is and what changed: `CHANGES.md`
- The verdict limits fixed before the run, and why: `DECISION_LIMITS.md`
- The study design and statistics: `STUDY_PROTOCOL.md`

---

## Quick summary

```bash
sudo apt install python3 python3-venv unzip      # once
unzip lv_ai_twin_final_merged.zip && cd lv_ai_twin_final_merged
./1_setup.sh                                     # once, about 5–10 min, ends with "passed"
./2_quick_check.sh                               # about 15–30 min, ends with "ALL CHECKS PASSED"
./3_full_study.sh --background                   # the final study, about 3.5–7 h (see the time table)
```

Then send back `results_to_send_full.zip`.

---

## Step 0. Before you start

- **Debian packages.** Only these are needed:

  ```bash
  sudo apt update
  sudo apt install python3 python3-venv unzip
  ```

  Debian 13 ships Python 3.13, which is what the package was tested with. All Python packages (NumPy, pandas,
  SciPy, scikit-learn, matplotlib, PyYAML, pytest and the OpenDSS solver `opendssdirect.py`) are installed as
  ready-made wheels into a private `.venv` folder by `1_setup.sh`, so no compiler and no system-wide `pip` is used.
  You need an internet connection for that step only.
  Optional: `sudo apt install tmux` if you prefer to watch the run in a terminal that survives logging out.
- **Power.** Plug in the charger. The launchers ask the system not to suspend while the study runs (through
  `systemd-inhibit`). If they print a note that this was not possible, set *Settings → Power → Automatic Suspend* to
  off while plugged in.
- **Disk space.** About 3 GB free (Python packages plus results).
- **Folder.** Unzip somewhere in your home folder, for example `~/study/`. Avoid folders synced to a cloud drive.

## Step 1. Set up (once, about 5–10 min)

```bash
./1_setup.sh
```

It checks Python, creates `.venv`, installs the exact package versions in `requirements.txt` (including OpenDSS),
checks that OpenDSS loads, and runs the automatic tests. The last lines should say **`passed`** with no failures.

If a script says "Permission denied", run `chmod +x *.sh` once.

## Step 2. Quick check (about 15–30 min)

```bash
./2_quick_check.sh
```

This runs 9 cases × 2 seeds through all seven levels, trains small AI models, and writes both reports to
`results/quick_check/`. Its numbers are only a workflow check, not results. At the end you should see
**`RESULT: ALL CHECKS PASSED`**. If not, stop and send `results/quick_check/run_log.txt`.

## Step 3. The full study

```bash
./3_full_study.sh --background
```

`--background` keeps the study running after you close the terminal. It prints how to follow it:

```bash
tail -f run_study_full.out        # Ctrl+C stops watching, not the study
```

(Without `--background` it runs in the terminal window; closing the window then stops it.)

This one command runs everything in order: Part 1 pilot and test runs, estimator calibration and AI training (on
training and validation seeds only), offline AI evaluation, Part 2 pilot, Part 2 test runs for all five Part 2
levels, the final report, the final check, and the results package.

**Expected time.** The work is 1,960 test runs plus 200 pilot runs and model training: about **26 CPU-hours**
of single-core simulation, measured on this package's own pilot and quick check on a 4-core cloud machine (24-hour
episodes take about 22 s for Level 0/1 and 35–58 s for the Part 2 levels per run):

| Parallel workers | Typical laptop | Expected time |
|---|---|---|
| 4 | 4-core laptop | about 6–7 h |
| 6 | 6–8 core laptop | about 4.5–5 h |
| 8 (default on an i7 ZBook G11) | 8+ cores / 16+ threads | about 3.5–4 h |

A newer laptop CPU may be faster per core than the test machine; the progress line gives the real estimate after
about 15 minutes. Starting it in the evening and letting it run overnight is the simplest plan.

By default the runner uses (CPU threads − 2) workers, at most 8. Each worker needs about 0.3 GB of memory. To choose
yourself, add for example `--workers 6`. Using more workers than performance cores gives little extra speed.

**Progress.** Every minute a line like this appears:

```
[progress] 640/2160 episode runs (30 %) [#########                     ] elapsed 52 min, ~124 min left
```

The time estimate settles after 10–20 minutes. Model training (a few minutes) is not in the count. Everything is
also written to `results/final_study/run_log.txt`.

## If the run is interrupted

```bash
./4_resume.sh --background        # continues the full study
./4_resume.sh quick               # continues the quick check
```

Finished runs are kept and skipped, and trained models are reused. Results are saved in batches of 20, so a
hard stop loses at most the last batch (under 20 runs, a few minutes of work on 4+ workers).

- Safe after **Ctrl + C**, `kill <process>`, a closed terminal, a crash, a power cut or a restart.
- A lock left by a stopped run is removed automatically. If it says another run is still active, a study is really
  still running: check with `pgrep -af run_study`.
- **Do not edit `config/` or `lvtwin/` between start and finish.** The runner fingerprints the code and settings and
  refuses to continue in the same folder if they changed, which protects the fixed protocol. If you deliberately
  change something, start a new folder: `.venv/bin/python run_study.py full --out results/final_study_v2`.
- Changing the number of workers between restarts is fine.

## Where the results appear

All in `results/final_study/`:

| File | What it is |
|---|---|
| **`REPORT.md`** | Final report: claims C1–C4 with verdicts (Holm-adjusted), targets from objectives §10, conclusions |
| **`PART1_REPORT.md`** | Part 1 baseline report (Level 0 vs Level 1) |
| `CHECK_RESULTS.txt` | Final check: every planned run finished and every expected output exists |
| `runs.csv`, `results_test_runs.csv` | One row per controller–episode, all metrics |
| `service_guardrails.csv` | Service and violation guardrails per case group (uses the 0.5 kWh margin) |
| `central_equivalence.json` | L2-C vs L2-U equivalence per stratum (cases 4–5 and 12–14), Holm-adjusted TOST |
| `gate_decisions_summary.csv`, `switching_checks.csv` | Gate decisions by scope, action and source; matched switching counts |
| `estimator_margin_coverage.csv` | Closed-loop estimator error against the gate margin (coverage, worst case) |
| `execution_safety.csv`, `case15_paired_safety.json` | Execution-time safety and the paired case-15 test (60 pairs) |
| `ai_eval_forecast.csv`, `ai_eval_overload.csv` | Offline AI evaluation on the held-out scenarios |
| `pilot/` | Pilot variance and sample-size estimates (provenance only) |
| `figures/`, `logs/`, `timeseries/` | Plots, per-decision logs and 1-minute traces (large) |

`.md` files open in any text editor. To repeat only the final check:

```bash
.venv/bin/python check_results.py full
```

## Sending the results back

When the run finishes, two files appear next to this README:

1. **`results_to_send_full.zip`** (a few MB): reports, tables, figures, pilot files and manifests. **Send this one.**
2. `results_logs_full.zip` (about 30–80 MB): the per-decision logs behind the gate and estimator tables. Send it too
   if the upload allows, or keep it.

The 1-minute traces and the model binary stay on the laptop. If the run stopped with an error, send
`results/final_study/run_log.txt` and any `*_errors.json` file from `results/final_study/` instead.

## Commands without the launchers

The `.sh` files are thin wrappers. The same steps by hand:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python run_study.py quick
.venv/bin/python run_study.py full --workers 6
```

`run_all.py` remains available for single stages (`--stage 1|2|3|pilot`).

## Study matrix

| Level | Policy and interface | Cases |
| --- | --- | --- |
| L0 | No control, direct ideal measurements | 1–11 |
| L1 | Conventional shedding, deferral and restoration, direct ideal measurements | 1–11 |
| L1-P2 | L1 with noisy measurements and simulated communication | 1–14 |
| L2-R | Heuristic phase switching with the calibrated electrical gate | 1–14 |
| L2 | AI-assisted phase switching with the calibrated electrical gate | 1–15 |
| L2-U | L2 candidate policy with electrical verification disabled (eligibility, interlocks, timing still active) | 1–15 |
| L2-C | Centralized reference: feeder-wide power-flow ranking of single-node transfers, electrical verification disabled | 1–14 |

Full mode: 24-hour episodes, 1 s steps, 20 test seeds per case for cases 1–14 and 60 paired seeds for case 15.
All paired levels use the same case and seed. Test seeds are the 1,900,000 series, independent of the archived
900,000-series study and of the 1,400,000-series pilot.

## Limits of what the simulation shows

The gate is a calibrated sensitivity model checked against a one-second plant simulation. It does not model
switching transients or certify safety. Raspberry Pi and ESP32-S3 timing, memory and power, real MQTT behaviour and
hardware fallback remain laboratory work. `DEVELOPMENT_NOTES.md` is kept for provenance.
