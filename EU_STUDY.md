# Second-network study: IEEE European LV Test Feeder

27 November 2026. This is a copy of `lv_ai_twin_final_merged`, adapted to a second network. The merged package
itself was not changed and should still be used as is for the final study.

## Bottom line

- **The electrical model checks out against the published feeder.** Rebuilt in this package's explicit-neutral style,
  the European feeder matches the published OpenDSS model to within 0.013 V and 0.014 A over a full day of published loads.
- **Gated phase switching with fixed rules (Level 2-R) still works.** Against Level 1-P2 it gave lower neutral
  current, lower unbalance and less limit-violation time in every group and in almost every seed. The gain is
  smaller than on the original feeder, though: neutral current fell by **29–45 %**, not about 80 %.
- **The AI version (Level 2) did not hold up on this feeder.** It was about as good as Level 2-R in the balanced
  case. Under phase imbalance, overload and failures it was clearly worse than Level 2-R, and no better than
  Level 1-P2 on overload time and violations. The AI forecasts were much less accurate on real household profiles.
- **"No unsafe executions" did not hold exactly.** The gate blocked all 1,910 deliberately unsafe requests in case 15.
  But 15 of about 19,600 normal actions that it approved in cases 1–14 turned out unsafe when executed
  (L2: 11, L2-R: 4, in 13 of 96 episodes). Level 1-P2 had 115 unsafe executions out of 2,156. The cause was found:
  restoring a house whose demand had risen while it was off.

This supports the main study's direction but is **not proof of correctness**. It is one more simulated feeder with
6 paired seeds per case, and it **does not replace hardware tests**.

## 1. Electrical cross-check (`crosscheck_eu.py`)

All 1,440 minutes of the published load day were run through each model. Differences are against the published
model (REF) at the 55 customer connection points and at the feeder head.

| Model | Max voltage diff | Max phase-current diff | Max neutral-current diff |
|---|---|---|---|
| P0: rebuild, published load settings, neutral earthed at transformer only | 0.013 V | 0.014 A | 0.016 A |
| P1L: + this package's load model (constant P down to 0.7 pu, 240 V base) | 0.40 V | 4.7 A (3.0 % of peak) | 2.6 A |
| P1: + 0.01 Ω transformer earth and 10 Ω re-earthing at every customer (used in the study) | 0.87 V | 4.7 A | 18.8 A |

- P0 is algebraically the same model as REF, so this checks that the rebuild is correct. A neutral of
  Zn = (Z0 − Z1)/3 and phase conductors of Z1 reproduce the published Kron-reduced lines exactly.
- The P1L difference comes from the published loads, not from the rebuild. They switch to constant impedance above
  1.05 pu of 230 V, and the published feeder runs at about 1.09 pu. Our loads stay constant power.
- With re-earthing, about 15 % of the return current goes through earth instead of the neutral conductor. That is
  why the neutral-conductor current reads up to 19 A lower, while the total return current matches the model
  without re-earthing (104.4 A against 104.5 A at the peak). The study's neutral-current metric is the conductor current, as in the main study.
- **Independent solver check (pandapower 3.5.6, same feeder, 3 published snapshots):** P1L agrees with pandapower to
  within 0.07 V and 0.2 A at minute 1 and 0.23 V and 0.8 A at minute 1440. At the peak (minute 566) the gap is
  1.75 V and 7.9 A (about 5 % of the peak phase current). The published OpenDSS model itself is 1.84 V and 8.5 A
  away from pandapower at the peak. This is a difference between the two tools, not between this package and the reference.

## 2. What was adapted (all fixed before any test run)

All 216 test runs used one frozen configuration: config, network files, code and the test-seed list are
fingerprinted in `results/eu_study/frozen_fingerprint.json`. Before that, pilot seeds (1400000 series) were used only
to check that the engine runs and to time it. Every retuned value is marked `# RETUNED` in `config/feeder.yaml`.

| Item | Original feeder | European study | Why |
|---|---|---|---|
| Network | 3 × 100 m, 4 buses | Published 906 buses, 905 lines, 10 cable types, explicit neutral | The point of the study |
| Transformer | 100 kVA, 11/0.4 kV | **100 kVA**, 11/0.416 kV, same %R, %X and losses | The published 800 kVA unit is about 14 times this feeder's peak, so no case could load it |
| Rated phase current | 144.3 A | 138.8 A | Follows from 0.416 kV |
| Source | 1.0 pu, 100 MVA | Published 1.05 pu, 3,000 A | Published values |
| Neutral earthing | One 10 Ω earth at the feeder end | 10 Ω at each of the 55 customers | Usual European (PME) practice on a feeder this size |
| Customers | 24 (8/8/8) | 55 on their published buses and phases (21/19/15) | Published |
| Classes | 2 three-phase, 3 critical, 2 flexible, 1 non-critical per phase | Same 8-slot pattern cycled in load order: 15 three-phase (27 %), 21 critical, 14 flexible, 5 non-critical | Keeps the original mix. The published loads are single-phase, so treating 15 houses as having a three-phase supply with a phase selector is an assumption |
| Demand | Smooth synthetic day ± 6 % noise | Published 1-min household profiles (each seed draws 55 of 100, ±20 min shift, same noise). Each phase is scaled so its 15-min peak equals the case multiplier × 31.6 kW | Real profiles. Their 1-min peaks are about 1.4 × the 15-min peak, so short spikes are much larger than on the original feeder |
| Neutral current limit | 72.0 A | 69.4 A | Same rule: 50 % of rated phase current |
| Voltage limits | 0.90–1.10 pu of 230.9 V | 0.862–1.053 pu of 240.2 V (207–253 V) | EN 50160 limits kept in volts |
| Cases run | 1–15 | Part 1: 1, 4, 5, 8, 9. Part 2: the same plus 12, 13, 14. Case 15 on Level 2 only | Reduced set. Case 11 is not run because its fault buses exist only on the original feeder |
| Seeds | 20 per case (60 for case 15) | 6 per case (12 for case 15), same seed formula | Time: 216 runs took 1.9 h on 4 cores |
| Training | Cases 1–11, 14 train + 3 validation per case | Cases 1–10, same counts | No case 11 |

**Not changed:** all Level 1 thresholds, the phase-change rules, the gate and its cost weights, the thermal model,
the Part 2 measurement and communication settings, the metric definitions and the AI model design.

One small code fix carries over: the estimator's neutral-current margin used the fixed 144.3 A. It now takes the
rated current from the config, which gives the same value on the original feeder. With the original config restored,
all 52 original tests still pass on this copy's code.

## 3. Results: what holds and what does not

Values are paired means over 6 seeds per case. "Seeds" counts how many paired seeds moved in the better direction.
The full tables with 95 % bootstrap CIs and p-values are in `results/eu_study/EU_STUDY_RESULTS.md`. These numbers are
exploratory and not adjusted for multiplicity. The original-feeder figures in brackets come from the merged package's
quick check, which used only 2 seeds per case.

| Claim | Group | European feeder | Holds? |
|---|---|---|---|
| L1 cuts overload time vs L0 | cases 1 / 4–5 / 8–9 | −65 % / −78 % / −75 %, at 13–118 kWh service cost per day | **Yes** |
| L2-R cuts neutral current vs L1-P2 | 1 / 4–5 / 8–9 / 12–14 | −29 % / −45 % / −33 % / −44 % (every seed) [original 4–5: −77 %, 12–14: −80 %] | **Yes, but smaller** |
| L2-R cuts limit-violation time vs L1-P2 | 1 / 4–5 / 8–9 / 12–14 | −44 % / −79 % / −55 % / −79 % | **Yes** |
| L2-R service no worse than L1-P2 | 4–5 / 8–9 / 12–14 | −24 / +4.5 (CI −6.5 to +16.5) / −13 kWh | Yes in 4–5 and 12–14. Not shown in 8–9 |
| L2 (AI) cuts neutral current vs L1-P2 | 1 / 4–5 / 8–9 / 12–14 | −31 % / −12 % / −3 % / −11 % (CIs include 0 except case 1) [original: −78 % / −80 %] | **Only in the balanced case** |
| L2 (AI) at least as good as L2-R | 4–5 / 8–9 / 12–14 | Neutral current +61 % / +43 % / +57 %, violation time 2.8–4.8 times as long | **No** |
| AI forecasts beat persistence | Part 1 test seeds | 15-min WAPE 27 % against 33 %; overload alarm precision 0.30 [original: WAPE 3.3 % against 4.6 %, precision 0.96] | Beats persistence, but far less accurate |
| Gate blocks deliberately unsafe requests | case 15 | 0 of 1,910 unsafe injected requests dispatched | **Yes** |
| No unsafe executions with the gate | cases 1–14 (and 15) | L2: 11 of 9,850 executions (10 of 48 episodes). L2-R: 4 of 9,738 (3 of 48). Case 15: 3 in 2 of 12. L1-P2: 115 of 2,156 [original: 0 for L2 and L2-R] | **No.** 50–130 times fewer per action than L1-P2, but not zero |

**Why the unsafe executions happened.** The logs show the cause. 17 of the 18 were restores that the gate approved
with an estimated post-restore phase current of 0.6–0.8 pu. The actual current was 0.9–1.5 pu, or the neutral rose
above 69.4 A. The gate estimates a restored house from its last metered demand before it was switched off. With real
household profiles, that house's demand can be several kW higher when it comes back. The 18th was a phase move that
pushed the neutral to 73.8 A against an estimate of 68.6 A. On the smooth synthetic loads of the original feeder this
error does not arise. On real loads, the gate needs a margin for restored demand, or a short post-restore check. That
is a design change and was not tried here, so the study stays as frozen.

**Why the AI level lost ground.** The forecasting models were trained on this feeder's training seeds, but phase
loading is much harder to predict when it is made of real household spikes. The forecast error was about 8 times
higher than on the original feeder. The overload classifier raised about 2.4 false alarms per true alarm. Level 2
made more AI-driven restores than Level 2-R made rule restores (for example 38 against 26 per day in case 5), and
these were followed by more overload.

**Other honest notes.**
- Both phase-switching levels moved loads often on this feeder: 100–270 moves a day across 15 switchable houses,
  against about 2–13 a day in the original quick check. Real profiles keep unbalance above the 15 % trigger most of the time.
  Each move is a 1 s interruption for one house, and it counts in service cost.
- Even Level 0 at moderate load (case 1) has some voltage and neutral-limit seconds. These come from neutral shift
  under real unbalance on long cables. No level removes them all.

## 4. Limits of this study

One additional feeder, simulated only, with 6 seeds per case and no multiplicity correction. The transformer, the
choice of three-phase customers and the demand scaling are this study's assumptions, not part of the published feeder.
Cases 2, 3, 6, 7 and 10 were used only for training, and case 11 was not run. Nothing here replaces hardware or
field tests.

## 5. Files and how to rerun

```bash
./1_setup.sh                                  # same environment as the merged package; runs tests/test_eu.py
.venv/bin/python crosscheck_eu.py            # step 1, about 1 min (pandapower is optional: pip install pandapower)
.venv/bin/python run_eu_study.py --workers 4 # steps 2-3, about 2 h on 4 cores, resumable
.venv/bin/python eu_ai_eval.py               # offline AI check, about 3 min
.venv/bin/python eu_report.py                # tables
.venv/bin/python -m pytest tests/test_eu.py  # 2 checks for this adaptation
```

The original `tests/` are written for the 3-bus feeder and fail on this config by design. They pass with the
original config restored (`config/feeder_original_100kVA_3bus.yaml.txt`). New code: `lvtwin/eu_network.py` and
`lvtwin/engine_eu.py`. Small hooks were added in `scenarios.py`, `sim.py`, `cyber.py` and `stage2.py`. Network data
in `network/european_lv/` are the published IEEE PES European LV Test Feeder files (OpenDSS version, with all 100
load profiles). Results are in `results/eu_crosscheck/` and `results/eu_study/`.
