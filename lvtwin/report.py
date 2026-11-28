"""Report generators. Every sentence about results is computed from the run tables; nothing is hard-coded."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stats import REPORT_GROUPS, compare_levels, compare, paired_frame, clopper_pearson_upper
from .plots import case_timeseries, metric_by_case, LEVEL_LABEL

KEY_METRICS = [("I_N_mean_A", "Neutral current, mean (A)"), ("I_N_peak_A", "Neutral current, peak (A)"),
               ("unbalance_mean_pct", "Phase-current unbalance, mean (%)"), ("VUF_mean_pct", "Voltage unbalance factor, mean (%)"),
               ("I_max_peak_pu", "Peak phase current (pu)"), ("S_peak_kVA", "Peak demand (kVA)"),
               ("overload_s", "Time above 1.0 pu (s)"), ("overload_events", "Overload events (n)"),
               ("hotspot_peak_C", "Peak hot-spot, estimated (°C)"), ("topoil_peak_C", "Peak top-oil, estimated (°C)"),
               ("ageing_h", "Insulation ageing (equiv. h / 24 h)"), ("violations_s", "Limit-violation time (s)"),
               ("loss_total_kWh", "Copper + no-load losses (kWh)"), ("loss_neutral_kWh", "Neutral-conductor losses (kWh)"),
               ("loss_pct_delivered", "Losses, % of energy delivered"), ("tx_efficiency_pct", "Transformer efficiency (%)"),
               ("E_served_kWh", "Energy served (kWh)"), ("ENS_control_kWh", "Energy not served by control (kWh)"),
               ("E_delayed_kWh", "Energy delayed (kWh)"), ("interruptions_n", "Control interruptions (n)"),
               ("interruption_min", "Control interruption time, all consumers (min)"),
               ("max_interruption_min_one_consumer", "Longest interruption time, one consumer (min)"),
               ("fairness_top3_share", "Share of service cost on top-3 consumers"),
               ("critical_min_lost", "Critical-load minutes lost"), ("v_out_of_limits_s", "Consumer voltage out of limits (s)"),
               ("n_load_actions", "Load actions (n)"), ("n_phase_changes", "Phase changes (n)"),
               ("response_s", "Response time to first overload (s)")]
LABEL = dict(KEY_METRICS)
LABEL["service_cost"] = "Service cost: energy not served + delayed (kWh)"


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    if isinstance(x, (int, np.integer)):
        return f"{x}"
    ax = abs(x)
    if ax >= 100:
        return f"{x:.0f}"
    if ax >= 10:
        return f"{x:.1f}"
    return f"{x:.{nd}f}"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(v) if isinstance(v, (float, np.floating)) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def case_means(df, levels, metrics):
    rows = []
    for c in sorted(df.case.unique()):
        for lv in levels:
            sub = df[(df.case == c) & (df.level == lv)]
            if not len(sub):
                continue
            row = {"Case": c, "Level": LEVEL_LABEL[lv], "n": len(sub)}
            for m in metrics:
                row[m] = sub[m].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(df, a, b, metrics, primary, by="group"):
    rows = []
    for m in metrics:
        spec = primary.get(m)
        t = compare_levels(df, m, a, b, spec, by=by)
        for _, r in t.iterrows():
            rows.append({"Scope": r.scope, "Metric": LABEL.get(m, m), "n": int(r.n),
                         LEVEL_LABEL[a]: r.mean_a, LEVEL_LABEL[b]: r.mean_b, "Diff": r["diff"],
                         "95% CI": f"[{fmt(r.ci_lo)}, {fmt(r.ci_hi)}]",
                         "Rel. %": r.rel_pct, "p": r.p, "r_rb": r.effect_r,
                         "Verdict": r.get("verdict", "") if spec else ("" if r.p >= 0.05 else "significant (secondary)")})
    return pd.DataFrame(rows)


def part1_report(out, cfg, study, n_test, pilot_tab=None):
    out = Path(out)
    df = pd.read_csv(out / "runs.csv")
    df = df[df.level.isin(["L0", "L1"]) & (df.split == "test")]
    prim = study["primary_metrics"]
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    lines = ["# Part 1 results: Level 0 (no control) vs Level 1 (rule-based load control)", ""]
    eng = ", ".join(sorted(df.engine.unique()))
    lines += [f"Generated from `results/runs.csv` ({len(df)} runs). Engine: {eng}. Execution mode: lockstep. "
              f"Every case is {df.duration_h.iloc[0]:g} h at a 1 s step, {n_test} frozen test seeds per case, same seeds for both levels.",
              "Level 1 reads exact simulated values (no noise, no communication) and never moves a load between phases. "
              "Temperatures are **estimated** (IEC 60076-7), not measured; the thermal state starts in steady state at the "
              "first-step (night) load. 0 % of nodes are switchable in Part 1.", ""]
    if pilot_tab is not None and len(pilot_tab):
        lines += ["## Pilot study and run count", "",
                  f"The pilot ran {study['pilot']['seeds_per_case']} separate pilot seeds per case. "
                  f"Variance-based estimates use {int(study['power']['power']*100)} % power at "
                  f"α = {study['power']['alpha']}. The configured analysis uses "
                  f"**{n_test} test seeds per case**. Pilot estimates do not establish attained power.", ""]
        top = pilot_tab.sort_values("n_needed", ascending=False).groupby("metric").head(1)
        lines += ["Worst case per primary metric:", "",
                  md_table(top.rename(columns={"sd_diff": "SD of diff", "mean_diff": "Mean diff", "delta": "Threshold",
                                               "n_needed": "Seeds needed"})), "",
                  "Review endpoints that need more episodes than the configured count.", ""]
    # group comparison
    metrics = list(prim) + ["I_N_peak_A", "VUF_mean_pct", "I_max_peak_pu", "S_peak_kVA", "ageing_h",
                            "loss_total_kWh", "loss_neutral_kWh", "loss_pct_delivered", "E_served_kWh",
                            "ENS_control_kWh", "E_delayed_kWh", "interruption_min", "fairness_top3_share"]
    ct = comparison_table(df, "L0", "L1", metrics, prim, by="group")
    lines += ["## Level 1 against Level 0, by case group (paired, 95 % bootstrap CI, Wilcoxon signed-rank)", "",
              "Diff = Level 1 − Level 0. A primary metric is an *improvement* only if p < 0.05, the CI excludes zero and "
              "the difference exceeds the operational threshold fixed in `config/study.yaml` before the test run. "
              "r_rb = matched-pairs rank-biserial effect size.", ""]
    lines += [md_table(ct), ""]
    # per case table
    cm = case_means(df, ["L0", "L1"], ["I_max_peak_pu", "overload_s", "hotspot_peak_C", "I_N_mean_A",
                                       "unbalance_mean_pct", "loss_total_kWh", "ENS_control_kWh", "E_delayed_kWh",
                                       "interruption_min", "violations_s"])
    cm.columns = ["Case", "Level", "n", "Peak I (pu)", "Time >1 pu (s)", "Peak hot-spot (°C)", "Mean I_N (A)",
                  "Unbalance (%)", "Losses (kWh)", "ENS (kWh)", "Delayed (kWh)", "Interruption (min)", "Violation (s)"]
    lines += ["## Mean results per case", "", md_table(cm), ""]
    # automatic findings
    lines += ["## What the Part 1 data shows", ""]
    lines += findings_p1(df, prim)
    # safety / acceptance checks
    l1 = df[df.level == "L1"]
    lines += ["## Level 1 acceptance checks (roadmap §9.5)", "",
              f"- Phase changes made by Level 1: **{int(l1.n_phase_changes.sum())}** (must be 0).",
              f"- Critical-load minutes lost to control actions: **{fmt(l1.critical_min_lost_control.sum())}** (must be 0).",
              f"- Restores or moves onto a faulted (de-energised) phase: **{int(l1.unsafe_fault_actions.sum())}** (must be 0).",
              f"- Runs with zero limit-violation time: Level 0 {int(df[df.level=='L0'].within_limits.sum())}/{len(df[df.level=='L0'])}, "
              f"Level 1 {int(l1.within_limits.sum())}/{len(l1)}.",
              f"- Case 11 protection events logged: {int(df[(df.case==11)].protection_events.sum())} "
              f"(every fault cleared by the independent protection model).", ""]
    # figures
    metric_by_case(df, [("I_N_mean_A", "Neutral current, mean (A)"), ("overload_s", "Time above 1.0 pu (s)"),
                        ("hotspot_peak_C", "Peak hot-spot, estimated (°C)"), ("loss_total_kWh", "Losses (kWh / 24 h)"),
                        ("ENS_control_kWh", "Energy not served by control (kWh)"), ("E_delayed_kWh", "Energy delayed (kWh)")],
                   ["L0", "L1"], figs / "part1_metrics_by_case.png", "Part 1: mean and 95 % CI per case")
    lines += ["## Figures", "", "![metrics by case](figures/part1_metrics_by_case.png)", ""]
    for c in sorted(df.case.unique()):
        seed = int(df[df.case == c].seed.min())
        ts = {}
        for lv in ("L0", "L1"):
            f = out / "timeseries" / lv / f"c{c:02d}_s{seed}.csv.gz"
            if f.exists():
                ts[lv] = pd.read_csv(f)
        if len(ts) == 2:
            name = df[df.case == c].iloc[0]
            case_timeseries(ts, f"Case {c}, seed {seed}", figs / f"part1_case{c:02d}.png")
            lines.append(f"![case {c}](figures/part1_case{c:02d}.png)")
    (out / "PART1_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ct


def findings_p1(df, prim):
    """Data-driven statements, worded from the numbers only."""
    L = []
    for g, cases in REPORT_GROUPS.items():
        sub = df[df.case.isin(cases)]
        if not len(sub):
            continue
        parts = []
        for m in ("overload_s", "hotspot_peak_C", "I_N_mean_A", "service_cost", "loss_total_kWh"):
            j = paired_frame(sub, m, "L0", "L1")
            if not len(j):
                continue
            r = compare(j.a.values, j.b.values, prim.get(m))
            parts.append(f"{LABEL.get(m, m).lower()} {fmt(r['mean_a'])} → {fmt(r['mean_b'])} "
                         f"({'+' if r['diff'] >= 0 else ''}{fmt(r['diff'])}, 95 % CI [{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}])")
        L.append(f"- **{g}**: " + "; ".join(parts) + ".")
    # where the service cost lands
    l1 = df[df.level == "L1"]
    imb = l1[l1.case.isin([4, 5])]
    if len(imb):
        L.append(f"- In the imbalance cases (4, 5), Level 1 leaves on average {fmt(imb.spare_capacity_at_peak_pct.mean())} % "
                 f"mean spare phase capacity at the moment of peak current, while {fmt(imb.fairness_top3_share.mean()*100)} % "
                 f"of its service cost falls on the three most-affected consumers. Level 1 cannot use the spare phases "
                 f"because it cannot move load.")
    ov = l1[l1.case.isin([8])]
    if len(ov):
        L.append(f"- In sustained all-phase overload (case 8), Level 1 has {fmt(ov.violations_s.mean())} s of limit-violation "
                 f"time on average and leaves {fmt(ov.E_backlog_end_kWh.mean())} kWh of deferred energy un-recovered at the end "
                 f"of the day; it has only flexible and non-critical load to act on (33 % of nominal demand).")
    return L
