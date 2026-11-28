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

A copy of the main study package, adapted to the European feeder. It is not the final-study package: the numbered `.sh` launchers and `run_study.py` belong to the original 3-bus study. To run the final study, use the main repository.

New code: `lvtwin/eu_network.py` and `lvtwin/engine_eu.py`. Small hooks were added in `scenarios.py`, `sim.py`, `cyber.py` and `stage2.py`. Network data in `network/european_lv/` are the published IEEE PES European LV Test Feeder files (OpenDSS version, 100 load profiles).

## How to rerun (Debian 13, Python 3.13)

```bash
sudo apt install python3 python3-venv git
git clone https://github.com/alaa198011/lv-ai-twin-eu.git && cd lv-ai-twin-eu
./1_setup.sh                                  # environment, plus tests/test_eu.py
.venv/bin/python crosscheck_eu.py             # electrical cross-check, about 1 min
.venv/bin/python run_eu_study.py --workers 4  # study runs, about 2 h on 4 cores, resumable
.venv/bin/python eu_ai_eval.py                # offline AI check, about 3 min
.venv/bin/python eu_report.py                 # tables
.venv/bin/python -m pytest tests/test_eu.py   # 2 checks for this adaptation
```

If a script says "Permission denied", run `chmod +x *.sh` once. The original `tests/` are written for the 3-bus feeder and fail on this configuration by design.

## Results

Saved in `results/eu_crosscheck/` and `results/eu_study/`. Main findings (details in `EU_STUDY.md`):

- The electrical model matches the published feeder to within 0.013 V.
- Rule-based gated switching cut neutral current by 29 to 45 %, less than the about 80 % on the original feeder.
- The AI level did not hold up on this feeder under stress.

## Limits

The gate is a calibrated sensitivity model checked against a one-second plant simulation. It does not model switching transients or certify safety. Hardware timing, real communication and fallback behaviour remain laboratory work. `DEVELOPMENT_NOTES.md` is kept for provenance.
