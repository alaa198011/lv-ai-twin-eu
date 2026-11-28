# Final simulation protocol | RC2 design, merged Debian package

RC2 incorporates the 27 November 2026 RC1 review. The feeder, thermal model, scenarios, and seven controller implementations carry forward from RC1. This release changes the design and analysis of the comparison. It starts a new study output directory and uses the 1,900,000-series test seeds. Planning uses the independently seeded pilot. The earlier archive remains historical evidence.

## Fixed pre-run criteria

These values are fixed before the held-out matrix is opened. The reasoning is in `DECISION_LIMITS.md`.

| Criterion | Fixed value | Note |
| --- | ---: | --- |
| Service noninferiority | **0.5 kWh** per episode | rc2 proposed 0.0 kWh; see `DECISION_LIMITS.md`. Each scenario group has its own service bound. |
| Phase-selection equivalence | **±0.10 percentage points of VUF** | Absolute tolerance, equivalent to 0.001 in the voltage-sequence ratio. |
| Case-15 upper episode risk | **5%** | At 60 paired seeds, zero events or unknowns gives an exact one-sided 95% upper bound of 4.87% for an arm. |
| Error control | **Holm at 0.05** | The C1 family contains six metrics across six fixed scenario groups. The phase-selection equivalence family contains two fixed strata. Service and violation guardrails use separate one-sided Bonferroni bounds across both guardrails and all six groups. |
| Estimator current-margin floor | **0.0 pu** (active margin = training-calibrated 0.077 pu) | Fixed from the closed-loop errors of the disjoint planning pilot; see below and `DECISION_LIMITS.md`. |

The default is 20 seeds per case for cases 1–14 and 60 pairs for case 15, yielding **1,960 test rows** at the default controller coverage. This budgets the desired case-15 zero-event precision and provides 20 repeats for other cases. Use the pilot estimates to assess precision for the thesis endpoints. The configured count does not establish attained power.

## Comparisons

- **Primary C1:** L2 versus L1-P2, within each scenario group. A directional endpoint must meet its engineering effect threshold, have a Holm-adjusted Wilcoxon p below 0.05, and have a paired 95% difference interval excluding zero. A group also needs service and violation guardrails. The service guardrail uses the upper bound from a paired t calculation. The violation guardrail uses the upper paired bootstrap bound with a zero-increase margin.
- **Phase-selection equivalence:** L2-C minus L2-U on episode-mean VUF. Both arms have post-selection electrical verification disabled. The strata are imbalance (cases 4–5) and disturbances (cases 12–14), and TOST p-values are Holm-adjusted over these two planned tests. Report pair counts, how many pairs switched in both arms, and how many had exactly equal VUF. Unexposed strata have no verdict. The ordinary 90% interval is descriptive alongside the adjusted decision.
- **Gate effectiveness:** L2 versus L2-U. Report ordinary cases 1–14 together and keep case 15 separate. Break out move and restore decisions and retain the number of original safe, original unsafe and uncertain labels. At execution, the exact case-15 bound treats episodes with an unsafe or unknown execution as affected. The known-pair test compares unsafe executions and reports unknown-pair exclusions. These are separate endpoints with different denominators.
- **Other performance tables:** L0 versus L1, the AI contrast, secondary metrics, and detector scores are contextual or descriptive. For relative intervals, resample pairs and recompute the ratio of means on each draw. Report the absolute difference when a near-zero baseline makes a relative interval unavailable.

## Overload alarm matching

The classifier predicts overload within 15 minutes. Event scoring keeps the common 30-minute lookback and five-minute merge rule for both detectors. Match the first eligible alarm in the available lookback after the preceding merged overload ends, through the next onset. Alarms during the preceding overload are ineligible for the next onset. Omit left-censored onsets without the full scoring lookback. The reported mean lead time is conditional on detected events. Minute-wise recall and false-alarm share use the separately defined prediction labels.

## Estimator calibration and coverage

The default gate still calibrates the current margin using training-only residuals with its existing measurement allowance. The simulator now reports the closed-loop margin coverage by scope, level, action, and decision in `estimator_margin_coverage.csv`. It includes absolute and one-sided coverage, the worst observed error with its case, seed, and candidate ID, and the number of dispatched decisions that would fail the phase-current check if the modeled post-action current replaced the estimate.

The current-margin floor was set from the independent planning pilot (1,400,000-series seeds), run before this package was released; see `DECISION_LIMITS.md`. The active margin is the larger of the train-calibrated margin and the floor. Coverage on assessed decisions does not establish coverage on rejected candidates without estimates, nor does it guarantee hardware safety.
