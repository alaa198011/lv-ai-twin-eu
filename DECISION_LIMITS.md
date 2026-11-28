# Decision limits: fixed BEFORE the final run

**Status: fixed on 27 November 2026, before any final-study result exists.** No value was chosen by looking at
results from the final test seeds (1,900,000 series). The sources are the objectives (section 10), the operational
thresholds already in `config/study.yaml`, the archived 1,300-run study (900,000-series seeds) and a planning pilot
run for this package on the separate 1,400,000-series pilot seeds (files in `planning_pilot/`).

You do **not** need to run a pilot or set anything by hand. You may still change a value, **but only before you
start the full study.** The runner fingerprints `config/study.yaml`; if it changes afterwards, the runner refuses to
continue in that output folder, so limits cannot be moved after seeing results.

| Setting (`config/study.yaml`) | Value | rc2 value | Used for |
|---|---|---|---|
| `service_noninferiority_margin_kWh` | **0.5 kWh** per 24 h episode | 0.0 | C1 "no worse consumer service than Level 1-P2", per case group |
| `central_equivalence_margin_vuf_pp` | **0.10** pp of mean VUF | 0.10 | L2-C vs L2-U equivalence, strata cases 4–5 and 12–14 |
| `unsafe_episode_rate_upper_limit` | **0.05** | 0.05 | C3 case-15 bound (60 episodes) |
| `multiplicity` | **Holm, α = 0.05** | same | C1 family per group; the two equivalence strata |
| `estimator_current_margin_floor_pu` | **0.0 pu** (active gate margin = training-calibrated 0.077 pu) | 0.0, "set from a pilot" | Gate current margin |

## 1. Service non-inferiority margin: 0.5 kWh (changed from rc2's 0.0)

- **Why not 0.0.** The test passes when the upper one-sided bound of (Level 2 − Level 1-P2) service cost is at or
  below the margin. With 0.0 that bound must be at or below zero, which in practice means Level 2 must be
  *significantly better*, not "no worse". That is a different, stronger claim than the objective states.
- **Why 0.5.** It is the smallest service-cost difference the study already treats as operationally relevant
  (`primary_metrics.service_cost.min_abs = 0.5` kWh). A difference smaller than that cannot count as an improvement
  under the study's own rule, so it should not count as a loss either.
- **Scale.** Level 1-P2 service cost is about 0–160 kWh per episode depending on the group (archived study; pilot
  mean 105 kWh), so 0.5 kWh is still strict, under 1 % of a typical episode.
- **Does the choice matter?** In the archived study and in the pilot, group-level differences between Level 2 and
  Level 1-P2 are tens of kWh in one direction or the other, or exactly zero (case 11). The verdict would be the same
  with 0.0 or 0.5 in every group there. The margin only matters for a group where the difference is close to zero.

## 2. Estimator current-margin floor: 0.0 pu (no extra enlargement)

rc2 asked for this to be set by hand after a pilot. The pilot was run here instead (full training settings,
4 seeds per case, all Part 2 levels, opendss, 1,400,000-series seeds, 288 runs) and gave:

- **Calibrated margin:** 0.0775 pu (training residuals). The full study uses the same training seeds, so it will
  calibrate the same value.
- **Move decisions:** largest closed-loop current error 0.041 pu, so the margin covered **100 %** of moves.
- **Restore decisions** (16,564 assessed): the estimator mostly *over*-estimates. The dangerous direction
  (under-estimation) was covered in 98.4–100 % of decisions; its 99th / 99.9th percentile / maximum were
  0.070 / 0.095 / 0.103 pu.
- **Outcome:** of 247 approved restores (L2 and L2-R), one ended above the 0.85 pu restore threshold (0.868 pu),
  still far below the 1.0 pu phase limit. **Zero unsafe executions** for L2 and L2-R in cases 1–14 and for L2 in
  case 15 (L2-U, without the gate, had unsafe executions in all 4 case-15 episodes).
- **Cost of a higher floor:** approved restores sit just under the margin (estimated post-restore current around
  0.772 pu = 0.85 − 0.0775). A floor of 0.08 pu would have removed 30 % of approved restores, 0.09 pu 81 %, 0.10 pu
  91 %. That would materially change how Level 2 restores load, which is a controller change, and would worsen
  consumer service, to remove one deadband exceedance of 0.018 pu.

So the floor stays at 0.0 and the active margin is the training-calibrated one. The final report's
`estimator_margin_coverage.csv` will show coverage on the test seeds; report it as a finding. If it differs a lot
from the pilot, recalibrate only in a later study with fresh seeds.

## 3. Centralized equivalence margin: 0.10 pp of mean VUF (kept)

- L2-C minus L2-U (both without post-selection verification), two strata: cases 4–5 and cases 12–14, Holm-adjusted
  TOST. Unexposed strata get no verdict.
- 0.10 pp is about 16 % of the archived phase-switching effect on mean VUF (0.63 pp) and 5 % of the 2 % EN 50160
  VUF limit. In the pilot, the L2-C − L2-U differences were −0.000001 pp and −0.005 pp (90 % intervals within
  ±0.013 pp), so the test has ample precision. Note that in cases 4–5, 7 of 8 pilot pairs had identical VUF: the
  two methods mostly choose the same transfer there.

## 4. Case-15 unsafe-episode upper limit: 0.05 with 60 episodes (kept)

- Objective C3: zero unsafe executions in case 15. With 60 independent episodes and zero unsafe or unknown
  executions, the exact one-sided 95 % upper bound is 4.87 %, so 0.05 passes only with zero events. One event gives
  7.7 % and fails.
- Passing shows zero observed events and a per-episode risk below 5 % at 95 % confidence. It does not prove the risk
  is zero.

## 5. Multiplicity: Holm at α = 0.05 (kept)

C1 uses six primary metrics across six fixed groups, Holm-adjusted together. The equivalence family has two strata,
Holm-adjusted. Service and violation guardrails use one-sided Bonferroni bounds across both guardrails and all six
groups. Unadjusted p-values are shown alongside.

## Other targets from objectives section 10 (unchanged, already in the code)

| Target | Rule used |
|---|---|
| Neutral current ≥ 30 % lower than Level 0 | upper end of the relative 95 % CI below −30 % |
| Overload duration ≥ 30 % shorter than Level 1-P2 | relative change ≤ −30 % and p < 0.05 |
| Phase-current unbalance < 10 % | every case mean in cases 1–5 below 10 % |
| Hot-spot never above limit | maximum in cases 1–9 at or below 120 °C |
| Overload prediction | event recall ≥ 90 %, false-alarm share < 10 %, lead ≥ 15 min |
| 15-min forecast | WAPE < 10 % and better than persistence |
