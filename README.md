# LV AI Twin: second-network study on the IEEE European LV Test Feeder

This repository runs the same controller comparison as the main LV AI Twin study on a second, published network: the IEEE European LV Test Feeder (906 buses, 55 customers). Code, configuration and the full study results (`results/`) are included as used. Start with `EU_STUDY.md`.

- **Main study:** https://github.com/alaa198011/lv-ai-twin
- **Author:** Alaa A. Mashkor
- **Licence:** MIT (see `LICENSE`)

## Read this before using the results

- **6 paired seeds per case** (12 for case 15; the main study used 20 and 60), 216 test runs in total.
- **The transformer is 100 kVA, not the published 800 kVA unit.** The published unit is about 14 times this feeder's peak load, so no case could load it. All other transformer parameters are kept (see `config/feeder.yaml`).
- **15 of about 19,600 approved actions were unsafe when executed** (cases 1 to 14). The gate blocked all 1,910 deliberately unsafe requests in case 15, but "no unsafe executions" did not hold exactly on this feeder.
- This study **supports the direction of the main study but does not prove it**, and as a simulation it **does not replace hardware tests**.

## What this repository is

A copy of the main study package, adapted to the European feeder. It is **not** the final-study package: the numbered `.sh` launchers and `run_study.py` belong to the original 3-bus study. To run the final study, use the main repository.

- New code: `lvtwin/eu_network.py` and `lvtwin/engine_eu.py`. Small hooks were added in `scenarios.py`, `sim.py`, `cyber.py` and `stage2.py`.
- Network data in `network/european_lv/` are the published IEEE PES European LV Test Feeder files (OpenDSS version, 100 load profiles).
- Everything that was retuned for this feeder is marked `# RETUNED` in `config/feeder.yaml` and listed in `EU_STUDY.md` section 2.
- The original `tests/` are written for the 3-bus feeder and fail on this configuration by design. They pass with the original config restored (`config/feeder_original_100kVA_3bus.yaml.txt`).

---

## Quick summary

```bash
sudo apt install python3 python3-venv git         # once
git clone https://github.com/alaa198011/lv-ai-twin-eu.git && cd lv-ai-twin-eu
./1_setup.sh                                      # once, about 5-10 min, ends with "passed"
.venv/bin/python crosscheck_eu.py                 # electrical cross-check, about 1 min
.venv/bin/python run_eu_study.py --workers 4      # the study, about 2 h on 4 cores, resumable
.venv/bin/python eu_ai_eval.py                    # offline AI check, about 3 min
.venv/bin/python eu_report.py                     # tables
```

## Step 0. Before you start

- **Debian packages.** `sudo apt update && sudo apt install python3 python3-venv git`. Debian 13 ships Python 3.13, which the package was tested with. All Python packages (NumPy, pandas, SciPy, scikit-learn, matplotlib, PyYAML, pytest and the OpenDSS solver `opendssdirect.py`) are installed as wheels into a private `.venv` folder by `1_setup.sh`. You need an internet connection for that step only. `pandapower` is optional and only used for an extra cross-check (`pip install pandapower`).
- **Power.** Plug in the charger and keep the computer from suspending while the study runs.
- **Disk space.** About 3 GB free (Python packages plus results).
- **Folder.** Clone somewhere in your home folder. Avoid folders synced to a cloud drive.

## Step 1. Set up (once)

```bash
./1_setup.sh
```

It creates `.venv`, installs the versions in `requirements.txt`, checks that OpenDSS loads and runs `tests/test_eu.py`. The last lines should say **`passed`**. If a script says "Permission denied", run `chmod +x *.sh` once.

## Step 2. Cross-check against the published feeder (about 1 min)

```bash
.venv/bin/python crosscheck_eu.py
```

Runs all 1,440 minutes of the published load day through this package's model and through the published OpenDSS model, and compares voltages and currents. Output: `results/eu_crosscheck/`.

## Step 3. The study

```bash
.venv/bin/python run_eu_study.py --workers 4
```

Runs the pilot check, estimator calibration, AI training (training and validation seeds only) and the 216 test runs. It takes about 2 h on 4 cores (the recorded run took 1.9 h). `--workers N` sets the number of parallel workers; each needs about 0.3 GB of memory, and more workers than performance cores gives little extra speed. For a quick pipeline check, `--smoke` runs 0.5-hour episodes with 1 seed in about 2 minutes.

Then:

```bash
.venv/bin/python eu_ai_eval.py     # offline AI evaluation, about 3 min
.venv/bin/python eu_report.py      # tables
.venv/bin/python -m pytest tests/test_eu.py   # 2 checks for this adaptation
```

## If the run is interrupted

Run the same command again. Finished runs are kept and skipped, and trained models are reused. It is safe after Ctrl+C, a closed terminal, a crash or a restart. **Do not edit `config/`, `network/` or `lvtwin/` between start and finish.** The code, configuration, network files and test-seed list are fingerprinted in `results/eu_study/frozen_fingerprint.json`. To start over with changes, use a new output folder. Changing the number of workers between restarts is fine.

## Where the results are

| Path | What it is |
|---|---|
| `results/eu_crosscheck/` | Cross-check against the published feeder: `crosscheck_summary.json`, `crosscheck_day.csv`, `crosscheck_pandapower.csv` |
| `results/eu_study/EU_STUDY_RESULTS.md` | Full result tables with 95 % bootstrap CIs and p-values |
| `results/eu_study/runs.csv` | One row per controller and episode, all metrics |
| `results/eu_study/ai_eval_forecast.csv`, `ai_eval_overload.csv`, `ai_eval_summary.txt` | Offline AI evaluation |
| `results/eu_study/tables/` | Summary tables from `eu_report.py` |
| `results/eu_study/frozen_fingerprint.json`, `test_manifest.json` | What was frozen before the test runs |
| `results/eu_study/logs/`, `timeseries/`, `models/` | Per-decision logs, 1-minute traces and trained models |
| `results/eu_study_run.log` | Log of the recorded run |

The models folder contains Python pickle files. Only load pickles you trust.

## What was adapted (summary)

| Item | Original feeder | European study |
|---|---|---|
| Network | 3 x 100 m, 4 buses | Published 906 buses, explicit neutral |
| Transformer | 100 kVA, 11/0.4 kV | **100 kVA**, 11/0.416 kV (published 800 kVA unit too large) |
| Customers | 24 | 55 on their published buses and phases |
| Demand | Smooth synthetic day | Published 1-minute household profiles |
| Neutral earthing | One 10 ohm earth at the feeder end | 10 ohm at each customer |
| Seeds | 20 per case (60 for case 15) | 6 per case (12 for case 15) |

All Level 1 thresholds, the phase-change rules, the gate and its cost weights, the thermal model, the metric definitions and the AI model design were **not** changed. The full table with reasons is in `EU_STUDY.md` section 2.

## Study matrix

| Level | Policy and interface | Cases run here |
|---|---|---|
| L0 | No control, direct ideal measurements | 1, 4, 5, 8, 9 |
| L1 | Conventional shedding, deferral and restoration, direct ideal measurements | 1, 4, 5, 8, 9 |
| L1-P2 | L1 with noisy measurements and simulated communication | 1, 4, 5, 8, 9, 12, 13, 14 |
| L2-R | Heuristic phase switching with the calibrated electrical gate | 1, 4, 5, 8, 9, 12, 13, 14 |
| L2 | AI-assisted phase switching with the calibrated electrical gate | 1, 4, 5, 8, 9, 12, 13, 14, 15 |

Case 11 is not run because its fault buses exist only on the original feeder. All paired levels use the same case and seed.

## Results in brief

Paired means over 6 seeds per case, exploratory and not adjusted for multiplicity. Details in `EU_STUDY.md` section 3.

| Claim | European feeder | Holds? |
|---|---|---|
| Electrical model matches the published feeder | Within 0.013 V and 0.014 A over a full day | Yes |
| L1 cuts overload time vs L0 | -65 % to -78 % | Yes |
| L2-R cuts neutral current vs L1-P2 | -29 % to -45 % (original feeder: about -80 %) | Yes, but smaller |
| L2-R cuts limit-violation time vs L1-P2 | -44 % to -79 % | Yes |
| L2 (AI) at least as good as L2-R | Neutral current +43 % to +61 % worse | No |
| Gate blocks deliberately unsafe requests | 0 of 1,910 dispatched | Yes |
| No unsafe executions with the gate | 15 of about 19,600 approved actions unsafe (L1-P2: 115 of 2,156) | No |

The unsafe executions came mostly from restoring a house whose demand had risen while it was off. The gate estimated it from the last metered demand. A margin for restored demand is a design change that was not tried here, so the study stays as frozen.

## Limits

One additional feeder, simulated only, with 6 seeds per case and no multiplicity correction. The transformer, the choice of three-phase customers and the demand scaling are this study's assumptions, not part of the published feeder. The gate is a calibrated sensitivity model checked against a one-second plant simulation; it does not model switching transients or certify safety. Hardware timing, real communication and fallback behaviour remain laboratory work. `DEVELOPMENT_NOTES.md` is kept for provenance.
