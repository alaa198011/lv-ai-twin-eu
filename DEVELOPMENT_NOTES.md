# Development notes (disclosure)

- Level 1, Level 1-P2, Level 2-R and Level 2 were written by the same developer, before the full test run.
- Level 2 design values (cost weights, phase-change limits, gate margins, 15-min forecast horizon, decision
  thresholds) are in `config/feeder.yaml`. The classifier threshold and the model choice were set on the
  validation set. The estimator margins were calibrated on training scenarios.
- **Seeds used during development.** Debug runs used seeds 900004 and 900015 and validation seeds (5xxxxx).
  Test seeds are 9xx000 to 9xx019 for case xx (`config/study.yaml`), so 900004 and 900015 are not in the frozen
  test manifest. One fix came from those debug runs: the gate measured the phase-change dwell time from the approval
  time, not from execution, and approved a move 1 s inside the 600 s dwell. The gate now adds a 15 s timing margin
  (`phase_change.gate_timing_margin_s`). This makes the gate stricter; it is not a performance tweak.
- Bug fixed before the Part 2 test runs: the plant record missed the 1 s break-before-make interruption state, so
  phase-change interruptions were not counted in the consumer metrics. Part 1 was not affected (no phase changes).
- All other development runs used training or validation seeds.
