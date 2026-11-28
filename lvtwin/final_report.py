"""Final report (REPORT.md): Levels 0, 1, 1-P2, 2-R and 2; cases 1-15; §9.1 parameters; claims C1-C4;
conclusions rule. All statements are computed from the result tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

from .decision_audit import decision_audit
from .evaluation import centralized_equivalence, execution_summary, paired_case15, paired_interval
from .ai import ALARM_LOOKBACK_MIN
from .runner import P1_LEVELS, P2_LEVELS
from .study_run import write_json
from .plots import case_timeseries, metric_by_case, LEVEL_LABEL
from .report import LABEL, comparison_table, fmt, md_table
from .stats import REPORT_GROUPS, bootstrap_ci, compare, holm_adjust, paired_frame

GROUPS_C1 = ["Normal (1-3)", "Phase imbalance (4-5)", "Overload (6-9)", "Abnormal voltage (10)",
             "Electrical faults (11)", "Measurement/comm/switching failures (12-14)"]


def _grp(df, g):
    return df[df.case.isin(REPORT_GROUPS[g])]


def claim_c1(df, prim, service_margin, alpha=0.05, b="L2", a="L1P2"):
    rows = []
    for group in GROUPS_C1:
        sub = _grp(df, group)
        for metric, spec in prim.items():
            frame = paired_frame(sub, metric, a, b)
            result = compare(frame.a.values, frame.b.values, spec)
            rows.append({"Group": group, "Metric": LABEL.get(metric, metric), "n": result["n"],
                         LEVEL_LABEL[a]: result["mean_a"], LEVEL_LABEL[b]: result["mean_b"],
                         "Diff": result["diff"], "95% CI": f"[{fmt(result['ci_lo'])}, {fmt(result['ci_hi'])}]",
                         "Rel. %": result["rel_pct"],
                         "95% relative CI": f"[{fmt(result['rel_ci_lo'])}, {fmt(result['rel_ci_hi'])}]",
                         "p_raw": result["p"] if result["n"] >= 2 else None,
                         "r_rb": result["effect_r"], "Threshold": result["threshold"],
                         "Verdict": result["verdict"], "_metric": metric})
    for row, adjusted in zip(rows, holm_adjust([row["p_raw"] for row in rows])):
        row["p_holm"] = adjusted
        if row["n"] < 2:
            row["Verdict"] = "insufficient pairs"
        elif adjusted is None or adjusted >= alpha:
            row["Verdict"] = "insufficient evidence after Holm"
    verdicts, guard_rows = {}, []
    guard_alpha = alpha / (2 * len(GROUPS_C1))
    for group in GROUPS_C1:
        sub = _grp(df, group)
        eligible = [r for r in rows if r["Group"] == group and r["n"] > 0]
        if not eligible:
            continue
        imp = [r["_metric"] for r in eligible if r["Verdict"] == "improvement"]
        worse = [r["_metric"] for r in eligible if r["Verdict"] == "worse"]
        sc = paired_frame(sub, "service_cost", a, b)
        service_ci = paired_interval(sc.b - sc.a, confidence=1 - 2 * guard_alpha)
        upper_sc = service_ci[1] if service_ci is not None else None
        service_ok = None if upper_sc is None or service_margin is None else upper_sc <= service_margin
        vi = paired_frame(sub, "violations_s", a, b)
        _, hi = bootstrap_ci(vi.b - vi.a, alpha=2 * guard_alpha)
        upper_vi = float(hi) if np.isfinite(hi) else None
        viol_ok = None if upper_vi is None else upper_vi <= 0
        supported = None if service_ok is None or viol_ok is None else bool(imp and not worse and service_ok and viol_ok)
        verdicts[group] = {"improved": imp, "worse": worse, "service_no_worse": service_ok,
                           "violations_no_more": viol_ok, "supported": supported}
        guard_rows.append({"group": group, "n_service": len(sc),
                           "service_mean_difference_kWh": float((sc.b - sc.a).mean()) if len(sc) else None,
                           "service_upper_kWh": upper_sc, "service_margin_kWh": service_margin,
                           "service_met": service_ok, "n_violations": len(vi),
                           "violations_upper_s": upper_vi, "violations_met": viol_ok})
    table = pd.DataFrame([row for row in rows if row["n"] > 0]).drop(columns="_metric", errors="ignore")
    return table, verdicts, pd.DataFrame(guard_rows)


def final_report(out, cfg, study, mode, identity):
    out = Path(out)
    df = pd.read_csv(out / "runs.csv")
    df = df[df.split == "test"]
    prim = study["primary_metrics"]
    limits = study["decision_limits"]
    service_margin = limits["service_noninferiority_margin_kWh"]
    rc = json.loads((out / "run_count.json").read_text())
    n = identity["settings"]["n_test"]
    n15 = identity["settings"]["n_case15"]
    # Use every seed in the validated manifest, including the additional case-15 pairs.
    man = json.loads((out / "test_manifest.json").read_text())
    keep = {(int(c), s) for c, ss in man["cases"].items() for s in ss}
    df = df[[(c, s) in keep for c, s in zip(df.case, df.seed)]]
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    L = []
    W = L.append
    calib = json.loads((out / "models" / "estimator_calibration.json").read_text()) if (out / "models" / "estimator_calibration.json").exists() else {}
    reg = json.loads((out / "models" / "model_registry.json").read_text()) if (out / "models" / "model_registry.json").exists() else {}
    W("# Virtual-environment results: does verification-gated edge AI outperform conventional control?")
    W("")
    W(f"Mode: **{mode}**. Generated automatically from `runs.csv` ({len(df)} test runs); no conclusion in this file is written by hand.")
    W("")
    W("## Conditions (every conclusion below holds only under these)")
    W("")
    sw = df[df.level == "L2"].switchable_share.mean() if (df.level == "L2").any() else np.nan
    W(f"- Transformer {cfg['transformer']['kva']} kVA, {cfg['transformer']['kv_hv']}/{cfg['transformer']['kv_lv']} kV Dyn, "
      f"3-phase 4-wire feeder 3 × {cfg['feeder']['segment_length_m']} m with full-size neutral; 24 consumer nodes (8 per phase).")
    W(f"- Switchable (three-phase-capable) nodes: {fmt(sw*100 if np.isfinite(sw) else 25)} % (switching-enabled Level 2 variants). "
      f"Sheddable / deferrable share of nominal demand: 33 % (11 % non-critical, 22 % flexible).")
    W(f"- Every case: {identity['settings']['duration_h']:g} h at a 1 s step, lockstep mode, engine: {', '.join(sorted(df.engine.unique()))}. "
      f"{n} frozen held-out test seeds per case for cases 1–14 and {n15} for case 15, paired across eligible levels. Temperatures are IEC 60076-7 **estimates**.")
    W(f"- Part 2 disturbances (Level 1-P2, 2-R, 2 alike): CT noise 1 % + fixed bias (σ 0.5 %), meter noise 2 %, MQTT delay "
      f"exponential (mean 0.3 s), 1 % loss, 0.5 % duplicates; case 12 CT dropout / wrong CT / stuck meters; case 13 broker outage "
      f"20–40 min, 5 % loss, 2 s mean delay, node restarts; case 14 switch fail-to-open 20 %, fail-to-close 10 %, relay failure 10 %.")
    W("- **Simulated, not real:** the Raspberry Pi (Tier 1) software and ESP32-S3 nodes run as Python objects in the same "
      "process; MQTT is an in-process message model (no broker, no sockets). Hardware accuracy, real switching transients, "
      "real MQTT timing, device power and real transformer ageing are **not** measured here (objectives P2.7, P2.8 remain "
      "laboratory work; see README).")
    W("")
    W("## How verdicts are decided (fixed before the test run, `config/study.yaml`)")
    W("")
    W("Primary metrics for C1: " + ", ".join(LABEL.get(m, m) for m in prim) + ". A difference is an *improvement* only "
      "if the Holm-adjusted paired Wilcoxon p < 0.05, the 95 % bootstrap CI of the mean difference excludes zero, and the difference "
      "exceeds the operational threshold (" + "; ".join(f"{LABEL.get(m,m)}: ≥ {s['min_abs']} and ≥ {int(s['min_rel']*100)} %" for m, s in prim.items()) + ").")
    W("")
    W(f"Configured count: {n} episodes per case for cases 1–14, {n15} for case 15. Pilot maxima, where available: "
      f"Part 1 {rc.get('pilot_part1_max_estimate', 'unavailable')}, "
      f"Part 2 {rc.get('pilot_part2_max_estimate', 'unavailable')}.")
    W(f"Service noninferiority margin: {service_margin} kWh per episode. The upper paired t bound for each "
      "group must meet it. The corresponding upper paired bootstrap bound for violation time must be at or below zero. "
      "Both use one-sided Bonferroni bounds across the two guardrails and six groups.")
    W("Holm controls the C1 family of six metrics across six groups. A separate Holm family covers the two "
      "centralized VUF equivalence tests. Other performance comparisons are descriptive and use unadjusted evidence. "
      "Relative intervals use paired resampling with the baseline mean recomputed on each draw. A zero baseline in "
      "any draw leaves the relative interval unavailable.")
    if mode != "full":
        W("This reduced profile is a workflow check. Its results are exploratory.")
    W("")
    # ---------------- C1
    W("## Claim C1: Level 2 outperforms conventional control (main test: Level 2 vs Level 1-P2)")
    W("")
    c1, v1, guards = claim_c1(df, prim, service_margin, alpha=study["multiplicity"]["alpha"])
    for g, v in v1.items():
        status = {True: "supported", False: "not supported", None: "pending service criterion or data"}[v["supported"]]
        service_status = {True: "yes", False: "no", None: "pending"}[v["service_no_worse"]]
        violation_status = {True: "yes", False: "no", None: "pending"}[v["violations_no_more"]]
        W(f"- **{g}: {status}.** Improved: "
          f"{', '.join(LABEL.get(m, m) for m in v['improved']) or 'none'}; worse: {', '.join(LABEL.get(m, m) for m in v['worse']) or 'none'}; "
          f"consumer service no worse: {service_status}; no more limit violations: {violation_status}.")
    W("")
    W(md_table(c1))
    W("")
    W("### Service and violation guardrails by scenario group")
    W("")
    guards.to_csv(out / "service_guardrails.csv", index=False)
    W(md_table(guards))
    W("")
    W("### Context: Level 2 against Level 0 and Part 1 Level 1")
    W("")
    ctx = []
    for a in ("L0", "L1"):
        t = comparison_table(df[df.case <= 11], a, "L2", list(prim), prim, by="group")
        t.insert(0, "Against", LEVEL_LABEL[a])
        t = t.rename(columns={LEVEL_LABEL[a]: "Baseline"})
        ctx.append(t)
    W(md_table(pd.concat(ctx)[["Against", "Scope", "Metric", "n", "Baseline", "Level 2", "Diff", "95% CI", "Rel. %", "p", "Verdict"]]))
    W("")
    # ---------------- C2
    W("## Claim C2: AI adds value beyond simple rules")
    W("")
    fc_f, ov_f = out / "ai_eval_forecast.csv", out / "ai_eval_overload.csv"
    c2_rows = []
    if fc_f.exists():
        fc = pd.read_csv(fc_f)
        W("### 4a Load forecasting (transformer phase loading, held-out test scenarios, Level 0 natural loading)")
        W("")
        rows = []
        for h, g in fc.groupby("horizon_min"):
            r = compare(g.WAPE_persistence.values, g.WAPE_AI.values, {"better": "lower", "min_abs": 0.0, "min_rel": 0.0})
            rows.append({"Horizon (min)": h, "n scenarios": len(g), "WAPE AI (%)": g.WAPE_AI.mean(),
                         "WAPE persistence (%)": g.WAPE_persistence.mean(), "WAPE moving avg (%)": g.WAPE_movavg.mean(),
                         "RMSE AI (pu)": g.RMSE_AI.mean(), "RMSE persistence (pu)": g.RMSE_persistence.mean(),
                         "Peak error AI (pu)": g.peak_err_AI.mean(), "Peak error persistence (pu)": g.peak_err_persistence.mean(),
                         "p (AI vs persistence)": r["p"], "AI better?": "yes" if r["verdict"] == "improvement" else ("worse" if r["verdict"] == "worse" else "no")})
            c2_rows.append(("forecast", h, r["verdict"]))
        W(md_table(pd.DataFrame(rows)))
        sel = reg.get("selection", {})
        W("")
        W("Model chosen on the validation set: " + ", ".join(f"{k}: {v.get('chosen')}" for k, v in sel.items()) + ".")
        W("")
    if ov_f.exists():
        ov = pd.read_csv(ov_f)
        W("### 4b Overload prediction (P(phase > 1.0 pu within 15 min)) vs fixed-threshold detection")
        W("")
        rows = []
        for d, g in ov.groupby("detector"):
            tp, fp, fn, tn = g.tp.sum(), g.fp.sum(), g.fn.sum(), g.tn.sum()
            rows.append({"Detector": d, "Minute recall": tp / max(tp + fn, 1), "False-positive rate": fp / max(fp + tn, 1),
                         "False-alarm share of alarms": fp / max(tp + fp, 1), "Events": int(g.events.sum()),
                         f"Event recall (alarm ≤ {ALARM_LOOKBACK_MIN} min before onset)": g.detected.sum() / g.events.sum() if g.events.sum() else np.nan,
                         "Mean lead time (min)": g.lead_sum_min.sum() / g.lead_n.sum() if g.lead_n.sum() else np.nan})
        W(md_table(pd.DataFrame(rows)))
        W("")
        W(f"The AI decision threshold ({fmt(reg.get('selection', {}).get('overload_classifier', {}).get('threshold', np.nan), 3)}) was set on the validation set "
          "for minute-level recall ≥ 0.9. Event matching uses the first alarm after the preceding merged overload ended "
          f"and within {ALARM_LOOKBACK_MIN} minutes before or at the next onset. Onsets without a complete scored "
          "lookback are omitted. Lead time is conditional on a matched event.")
        W("")
    W("### Level 2 vs Level 2-R (same controller and gate; AI replaced by benchmarks)")
    W("")
    t = comparison_table(df[df.case <= 14], "L2R", "L2", list(prim), prim, by="group")
    W(md_table(t))
    W("")
    W("### Combined contribution of phase switching and verification: Level 2-R vs Level 1-P2")
    W("")
    t2 = comparison_table(df[df.case <= 14], "L1P2", "L2R", list(prim), prim, by="group")
    W(md_table(t2))
    W("")
    W("## Centralized versus heuristic phase selection")
    W("")
    eq = centralized_equivalence(df, limits["central_equivalence_margin_vuf_pp"], alpha=study["multiplicity"]["alpha"])
    W("The paired difference is L2-C minus L2-U mean voltage-unbalance factor, in percentage points. Both arms "
      "have the post-selection electrical gate disabled. The two strata are cases 4–5 (imbalance) and 12–14 "
      "(disturbances). TOST is Holm-adjusted across the two strata. Ordinary 90% intervals are descriptive; "
      "the adjusted p-value determines equivalence. Strata without both arms switching in any common episode "
      "or without the complete intended case set have no equivalence verdict. All paired episodes in each stratum "
      "remain in its estimate.")
    W(md_table(pd.DataFrame([{**row, "cases": ", ".join(map(str, row["cases"])),
                              "verdict": {True: "equivalent", False: "not established",
                                          None: "not evaluable"}[row["met"]]} for row in eq])))
    write_json(out / "central_equivalence.json", eq)
    W("")
    W("## Claim C3: contribution of electrical verification (Level 2 vs Level 2-U)")
    W("")
    W("Both arms use the same candidate policy, measurement and communication model, local interlocks, "
      "fault checks and timing rules. Level 2-U skips electrical verification and phase correction. "
      "Case 15 pairs runs by scenario seed and injection schedule. Closed-loop states and realized commands may differ.")
    W("")
    gates, estimator = decision_audit(out, df, cfg)
    gates.to_csv(out / "gate_decisions_summary.csv", index=False)
    estimator.to_csv(out / "estimator_margin_coverage.csv", index=False)
    W("Gate decisions are stratified by matched ordinary cases 1–14 versus case 15, recommendation source, "
      "and action (including move and restore). Safe rejection uses original safe candidates as denominator.")
    if not gates.empty:
        W(md_table(gates))
    W("")
    if calib:
        W(f"Estimator calibration: {calib['n_samples']} training phase-residual rows ({calib['engine']}). "
          f"Applied current margin: {calib['margin_I_pu']:.4f} pu.")
    W("Estimator coverage is a closed-loop diagnostic on decisions with an estimate and an available reference. "
      "It reports absolute and one-sided underestimation coverage, worst cases, and approvals for which the "
      "phase-current check would reject after substituting the modeled post-action current. The substitution "
      "keeps the gate's other inputs and thresholds fixed. Coverage is conditional on the displayed action and decision.")
    if not estimator.empty:
        W(md_table(estimator))
    W("")
    W("Decision-time labels use the simulated plant independently of the controller. Original proposals "
      "and modified dispatches are recorded separately. The reference checks selected phase-current, neutral-current, "
      "low-voltage and operating-rule criteria.")
    W("")
    safety = execution_summary(df, limits["unsafe_episode_rate_upper_limit"])
    safety.to_csv(out / "execution_safety.csv", index=False)
    W(md_table(safety))
    W("")
    W("Execution labels cover successful initiations of move and restore commands, using the plant state "
      "at application time. This measure does not certify completion of a physical transfer. "
      "Episode bounds count episodes with a known unsafe execution or an unknown execution, conservatively, "
      "and use one observation per independently seeded episode. No exposure leaves the target pending.")
    paired = paired_case15(df)
    write_json(out / "case15_paired_safety.json", paired)
    W(f"Case 15 paired execution comparison: {json.dumps(paired)}. "
      "The directional counts and exact paired test use pairs with known execution outcomes.")
    W("")
    # ---------------- C4
    W("## Claim C4: the edge design works without the cloud (virtual evidence only)")
    W("")
    l2 = df[df.level == "L2"]
    if len(l2):
        c13 = df[(df.case == 13)]
        W(f"- Tier 1 compute per 1 s step on this computer: mean {fmt(l2.tier1_compute_ms_mean.mean(), 3)} ms, "
          f"mean of episode p99 values {fmt(l2.tier1_compute_ms_p99.mean(), 3)} ms. AI inference per call: "
          f"{fmt(l2.get('ai_inference_ms_mean', pd.Series([np.nan])).mean(), 3)} ms. Model files: "
          f"{fmt(reg.get('model_size_bytes', {}).get('total', np.nan) / 1024 if reg else np.nan)} kB. These are desktop timings, "
          f"not Raspberry Pi measurements.")
        W(f"- Simulated command latency (send to acknowledgement, incl. MQTT model delay and retransmission): mean "
          f"{fmt(l2.cmd_ack_latency_mean_s.mean())} s, mean of episode p95 values {fmt(l2.cmd_ack_latency_p95_s.mean())} s. Estimated MQTT traffic: "
          f"{fmt(l2.msgs_per_s.mean())} messages/s, {fmt(l2.traffic_kB_per_s.mean())} kB/s for 24 nodes.")
        if len(c13):
            for lv in ("L1P2", "L2R", "L2"):
                s = c13[c13.level == lv]
                if len(s):
                    W(f"- Case 13 (communication loss), {LEVEL_LABEL[lv]}: limit-violation time {fmt(s.violations_s.mean())} s, "
                      f"fallback activations {fmt(s.get('fallback_activations', pd.Series([np.nan])).mean())}, node safe-mode time "
                      f"{fmt(s.node_safe_mode_s.mean())} node·s, unsafe actions on faulted phases {int(s.unsafe_fault_actions.sum())}.")
        W("- Cloud calls: none. The package contains no network client; every model, the estimator, the gate and storage run locally "
          "(checked by `tests/test_no_network.py`).")
        W("- **Not tested here:** Raspberry Pi / ESP32-S3 CPU, RAM, flash, power and real end-to-end latency. C4 can only be "
          "confirmed by the laboratory steps in README.")
    W("")
    # ---------------- all parameters
    W("## All results parameters (§9.1), mean per level and case group")
    W("")
    params = ["unbalance_mean_pct", "VUF_mean_pct", "I_N_mean_A", "I_N_peak_A", "spare_capacity_at_peak_pct", "loading_peak_pct",
              "S_peak_kVA", "overload_peak_pu", "overload_s", "overload_events", "topoil_peak_C", "hotspot_peak_C", "ageing_h",
              "violations_s", "loss_total_kWh", "loss_neutral_kWh", "loss_pct_delivered", "tx_efficiency_pct", "E_demand_kWh",
              "E_served_kWh", "ENS_control_kWh", "E_delayed_kWh", "ENS_fault_kWh", "interruptions_n", "interruption_min",
              "max_interruption_min_one_consumer", "critical_min_lost", "v_out_of_limits_s", "fairness_top3_share",
              "n_load_actions", "n_phase_changes", "max_phase_changes_node_h", "phase_change_interruption_s", "response_s",
              "restoration_s", "fallback_activations"]
    for g, cases in REPORT_GROUPS.items():
        sub = df[df.case.isin(cases)]
        if not len(sub):
            continue
        levels = [lv for lv in (P1_LEVELS + P2_LEVELS) if (sub.level == lv).any()]
        tab = pd.DataFrame({"Parameter": [LABEL.get(p, p) for p in params]})
        for lv in levels:
            s = sub[sub.level == lv]
            tab[LEVEL_LABEL[lv]] = [s[p].mean() if p in s and s[p].notna().any() else np.nan for p in params]
        W(f"### {g}")
        W("")
        W(md_table(tab))
        W("")
    W("Losses per kWh delivered are shown next to absolute losses because shedding lowers losses by serving less energy; "
      "that is not an efficiency gain. Peak and overload reductions above must be read together with the energy not served "
      "and delayed that paid for them.")
    W("")
    # ---------------- measurement effect on Level 1
    W("## Effect of measurement and communication on the rule-based controller (Level 1 vs Level 1-P2)")
    W("")
    W(md_table(comparison_table(df[df.case <= 11], "L1", "L1P2", list(prim), prim, by="group")))
    W("")
    # ---------------- safety checks
    W("## Switching and limit checks by matched case set")
    W("")
    switching = []
    for scope, levels, cases in (("Part 1 cases 1–11", ["L1"], range(1, 12)),
                                 ("Part 2 matched cases 1–14", P2_LEVELS, range(1, 15)),
                                 ("Case 15 challenge", ["L2", "L2U"], [15])):
        for lv in levels:
            group = df[df.level.eq(lv) & df.case.isin(cases)]
            if group.empty:
                continue
            switching.append({"scope": scope, "level": lv, "episodes": len(group),
                              "moves": int(group.n_phase_changes.sum()), "moves_per_episode": group.n_phase_changes.mean(),
                              "max_moves_node_hour": int(group.max_phase_changes_node_h.max()),
                              "critical_load_minutes_lost": group.critical_min_lost_control.sum(),
                              "actions_onto_faulted_phase": int(group.unsafe_fault_actions.sum()),
                              "episodes_without_violations": int(group.within_limits.sum())})
    switching = pd.DataFrame(switching)
    switching.to_csv(out / "switching_checks.csv", index=False)
    W(md_table(switching))
    W("")
    # ---------------- targets
    W("## Provisional targets (objectives §10)")
    W("")
    W(md_table(_targets(df, out, reg)))
    W("")
    # ---------------- conclusions
    W("## Conclusions (conclusions rule, objectives §9.3)")
    W("")
    sup = [g for g, v in v1.items() if v["supported"]]
    nos = [g for g, v in v1.items() if v["supported"] is False]
    pending = [g for g, v in v1.items() if v["supported"] is None]
    W(f"- C1 is supported in: {', '.join(sup) or 'no group'}; not supported in: {', '.join(nos) or 'no group'}.")
    W(f"- C1 status pending in: {', '.join(pending) or 'no group'}.")
    l2_vs_r = comparison_table(df[df.case <= 14], "L2R", "L2", list(prim), prim, by="group")
    imp_ai = l2_vs_r[l2_vs_r.Verdict == "improvement"]
    wor_ai = l2_vs_r[l2_vs_r.Verdict == "worse"]
    W(f"- Level 2 vs Level 2-R (value of the AI itself): {len(imp_ai)} group-metric improvements, {len(wor_ai)} group-metric "
      f"worsenings out of {len(l2_vs_r)} tests. The comparison holds gated switching fixed.")
    if len(imp_ai):
        W("  - AI better in: " + "; ".join(f"{r.Scope} / {r.Metric}" for r in imp_ai.itertuples()))
    if len(wor_ai):
        W("  - AI worse in: " + "; ".join(f"{r.Scope} / {r.Metric}" for r in wor_ai.itertuples()))
    W("")
    W("## Limitations")
    W("")
    W("- One feeder (100 kVA, 24 nodes, 25 % switchable, 33 % sheddable/deferrable). Results scale with these choices.")
    W("- Synthetic load profiles from a parametric daily shape with per-node diversity, not measured smart-meter data.")
    W("- Constant-power loads for every load type; no harmonics, no inrush, no switching transients (1 s step; break-before-make "
      "dead time rounded up to one step).")
    W("- Each phase change is counted as a 1 s interruption (the 1 s step); real break-before-make takes tens of ms plus a dead time, "
      "so phase-change interruption time (and the critical-load minutes it causes at the three-phase critical nodes) is overstated.")
    W("- The gated controller checks restores against the Level 1 deadband minus the calibrated margin. "
      "This may delay restoration and increase service cost.")
    W("- The thermal model starts from a steady-state night load. Estimated ageing is indicative.")
    W("- The MQTT, Raspberry Pi and ESP32-S3 layers are simulated in-process. Edge-feasibility (P2.7) and laboratory safety (P2.8) need hardware.")
    W("- The Level 2 control design (cost weights, gate margins, thresholds) was fixed before the test run; it was not tuned on test seeds, "
      "but Level 1 and Level 2 were written by the same developer, which is a possible bias. Level 2-R isolates the AI part.")
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    # figures
    lv_all = [lv for lv in (P1_LEVELS + P2_LEVELS) if (df.level == lv).any()]
    metric_by_case(df, [("I_N_mean_A", "Neutral current, mean (A)"), ("unbalance_mean_pct", "Phase-current unbalance, mean (%)"),
                        ("overload_s", "Time above 1.0 pu (s)"), ("hotspot_peak_C", "Peak hot-spot, estimated (°C)"),
                        ("loss_total_kWh", "Losses (kWh / episode)"), ("service_cost", "Energy not served + delayed (kWh)"),
                        ("violations_s", "Limit-violation time (s)"), ("n_phase_changes", "Phase changes (n)")],
                   lv_all, figs / "all_levels_by_case.png", "All levels: mean and 95 % CI per case")
    with open(out / "REPORT.md", "a", encoding="utf-8") as fh:
        fh.write("\n## Figures\n\n![all levels](figures/all_levels_by_case.png)\n\n")
        for c in (1, 4, 5, 8, 9, 13):
            seed = man["cases"].get(str(c), [None])[0]
            ts = {}
            for lv in lv_all:
                f = out / "timeseries" / lv / f"c{c:02d}_s{seed}.csv.gz"
                if f.exists():
                    ts[lv] = pd.read_csv(f)
            if len(ts) >= 2:
                case_timeseries(ts, f"Case {c}, seed {seed}", figs / f"case{c:02d}_levels.png")
                fh.write(f"![case {c}](figures/case{c:02d}_levels.png)\n\n")
    df.to_csv(out / "results_test_runs.csv", index=False)


def _targets(df, out, reg):
    rows = []
    def add(claim, metric, target, value, ok):
        rows.append({"Claim": claim, "Metric": metric, "Target": target, "Result": value, "Met?": {True: "yes", False: "no", None: "pending"}[ok]})
    l2 = df[df.level == "L2"]
    norm = l2[l2.case.isin([1, 2, 3, 4, 5])]
    if len(norm):
        v = norm.groupby("case").unbalance_mean_pct.mean()
        add("C1", "Phase-current unbalance, cases 1-5", "< 10 %", "; ".join(f"c{c}: {fmt(x)} %" for c, x in v.items()), bool((v < 10).all()))
    for a, thr, lab in (("L0", 0.30, "≥ 30 % lower than Level 0"), ("L1P2", 0.0, "lower than Level 1-P2")):
        j = paired_frame(df[df.case <= 11], "I_N_mean_A", a, "L2")
        if len(j):
            r = compare(j.a.values, j.b.values)
            add("C1", f"Neutral current vs {LEVEL_LABEL[a]} (cases 1-11)", lab, f"{fmt(r['rel_pct'])} % (CI {fmt(r['rel_ci_lo'])} to {fmt(r['rel_ci_hi'])})",
                r["rel_ci_hi"] < -thr * 100 if a == "L0" else (r["ci_hi"] < 0))
    j = paired_frame(df[df.case.isin([6, 7, 8, 9])], "overload_s", "L1P2", "L2")
    if len(j):
        r = compare(j.a.values, j.b.values)
        add("C1", "Overload duration vs Level 1-P2 (cases 6-9)", "≥ 30 % shorter", f"{fmt(r['rel_pct'])} %", r["rel_pct"] <= -30 and r["p"] < 0.05)
    hs = l2[l2.case.isin(range(1, 10))].hotspot_peak_C.max() if len(l2) else np.nan
    add("C1", "Hot-spot, cases 1-9", "never above 120 °C", f"max {fmt(hs)} °C", bool(hs <= 120))
    f = out / "ai_eval_forecast.csv"
    if f.exists():
        fc = pd.read_csv(f)
        g = fc[fc.horizon_min == 15]
        add("C2", "15-min forecast WAPE", "< 10 % and better than persistence",
            f"AI {fmt(g.WAPE_AI.mean())} %, persistence {fmt(g.WAPE_persistence.mean())} %",
            g.WAPE_AI.mean() < 10 and g.WAPE_AI.mean() < g.WAPE_persistence.mean())
    f = out / "ai_eval_overload.csv"
    if f.exists():
        ov = pd.read_csv(f)
        a = ov[ov.detector == "AI"]
        rec = a.detected.sum() / a.events.sum() if a.events.sum() else np.nan
        alarm_n = a.fp.sum() + a.tp.sum()
        false_alarm_share = a.fp.sum() / alarm_n if alarm_n else np.nan
        lead = a.lead_sum_min.sum() / a.lead_n.sum() if a.lead_n.sum() else np.nan
        add("C2", "Overload prediction", "recall ≥ 90 %, false alarms < 10 %, lead ≥ 15 min",
            f"event recall {fmt(rec*100)} %, false-alarm share {fmt(false_alarm_share*100)} %, lead {fmt(lead)} min",
            bool(rec >= 0.9 and false_alarm_share < 0.1 and lead >= 15)
            if all(np.isfinite(x) for x in (rec, false_alarm_share, lead)) else None)
    if len(l2):
        add("C4", "Tier 1 desktop compute", "descriptive",
            f"Mean of per-episode p99 values: {fmt(l2.tier1_compute_ms_p99.mean(), 3)} ms", None)
    add("C4", "Embedded timing, memory and power", "measured hardware budgets", "Hardware measurements pending", None)
    if len(l2):
        add("–", "Phase changes within limits", f"≤ 2 per node per hour", f"max {int(l2.max_phase_changes_node_h.max())}", int(l2.max_phase_changes_node_h.max()) <= 2)
    return pd.DataFrame(rows)
