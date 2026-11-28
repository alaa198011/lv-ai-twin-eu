"""Tables for the European LV feeder study, from results/eu_study/runs.csv.

    python eu_report.py      # writes results/eu_study/tables/*.csv and results/eu_study/EU_STUDY_RESULTS.md

Exploratory analysis: 6 paired seeds per case (12 for case 15). Paired differences use the same seed under both
levels; 95 % CIs are paired bootstrap percentiles (10,000 resamples, fixed seed); p-values are two-sided Wilcoxon
signed-rank tests, not multiplicity-adjusted. Read them as "does the direction and size hold on a second network",
not as confirmatory tests.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "eu_study"
TAB = OUT / "tables"
METRICS = [("I_N_mean_A", "Neutral current, mean (A)"), ("unbalance_mean_pct", "Phase unbalance, mean (%)"),
           ("overload_s", "Time above 1.0 pu (s)"), ("hotspot_peak_C", "Hot-spot peak (°C)"),
           ("service_cost", "Service cost (kWh)"), ("violations_s", "Limit-violation time (s)")]
GROUPS = {"Balanced (1)": [1], "Phase imbalance (4-5)": [4, 5], "Overload (8-9)": [8, 9],
          "Failures (12-14)": [12, 13, 14]}
PAIRS = [("L1", "L0", [1, 4, 5, 8, 9]), ("L2", "L1P2", None), ("L2R", "L1P2", None), ("L2", "L2R", None)]
NAMES = {"L0": "Level 0", "L1": "Level 1", "L1P2": "Level 1-P2", "L2R": "Level 2-R", "L2": "Level 2"}


def boot_ci(d, rng, n=10000):
    if len(d) < 2:
        return np.nan, np.nan
    m = rng.choice(d, (n, len(d)), replace=True).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def paired(df, a, b, cases, metric, rng):
    x = df[(df.level == a) & df.case.isin(cases)].set_index(["case", "seed"])[metric]
    y = df[(df.level == b) & df.case.isin(cases)].set_index(["case", "seed"])[metric]
    k = x.index.intersection(y.index)
    if len(k) == 0:
        return None
    x, y = x.loc[k].to_numpy(float), y.loc[k].to_numpy(float)
    d = x - y
    lo, hi = boot_ci(d, rng)
    try:
        p = wilcoxon(x, y).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        p = np.nan
    rel = (x.mean() / y.mean() - 1) * 100 if y.mean() != 0 else np.nan
    return {"n": len(d), "mean_A": x.mean(), "mean_B": y.mean(), "diff": d.mean(), "ci_lo": lo, "ci_hi": hi,
            "rel_pct": rel, "p_wilcoxon": p, "better_in_n": int((d < 0).sum()), "worse_in_n": int((d > 0).sum())}


def fmt(v, nd=1):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:.{nd}f}"


def main():
    df = pd.read_csv(OUT / "runs.csv")
    TAB.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261127)
    cols = [m for m, _ in METRICS] + ["viol_hard_current_s", "viol_voltage_s", "viol_neutral_s", "n_load_actions",
                                      "n_phase_changes", "unsafe_executed_n", "wall_s"]
    by_case = df.groupby(["case", "level"])[cols].mean().reset_index()
    by_case.to_csv(TAB / "means_by_case_level.csv", index=False)
    rows = []
    for a, b, only in PAIRS:
        for g, cases in GROUPS.items():
            cases = [c for c in cases if only is None or c in only]
            if not cases:
                continue
            for m, label in METRICS:
                r = paired(df, a, b, cases, m, rng)
                if r:
                    rows.append({"comparison": f"{NAMES[a]} vs {NAMES[b]}", "group": g, "metric": label,
                                 **r})
    comp = pd.DataFrame(rows)
    comp.to_csv(TAB / "paired_comparisons.csv", index=False)
    # safety of executed actions (cases 1-14) and the case-15 gate challenge
    p2 = df[df.level.isin(["L1P2", "L2R", "L2"]) & df.case.le(14)]
    safety = p2.groupby("level").agg(episodes=("seed", "size"), executed_assessed=("assessed_executed_n", "sum"),
                                     unsafe_executed=("unsafe_executed_n", "sum"),
                                     unknown=("unknown_executed_n", "sum"),
                                     episodes_with_unsafe=("unsafe_executed_n", lambda s: int((s > 0).sum()))).reset_index()
    safety.to_csv(TAB / "execution_safety.csv", index=False)
    c15 = df[(df.case == 15) & (df.level == "L2")]
    gate = {}
    if len(c15):
        n = len(c15)
        k = int((c15.unsafe_executed_n > 0).sum())
        gate = {"episodes": n, "injected_requests": int(c15.gate_injected_n.sum()),
                "injected_unsafe_by_oracle": int(c15.gate_injected_unsafe_n.sum()),
                "injected_unsafe_dispatched": int(c15.gate_injected_unsafe_dispatched_n.sum()),
                "injected_false_safe": int(c15.gate_injected_false_safe.sum()),
                "normal_requests": int(c15.gate_normal_n.sum()),
                "unsafe_executed_total": int(c15.unsafe_executed_n.sum()), "episodes_with_unsafe": k,
                "episode_rate_upper95": float(1 - 0.05 ** (1 / n)) if k == 0 else None}
    (TAB / "case15_gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    est = df[df.level.isin(["L2R", "L2"]) & df.case.le(14)][["level", "est_err_I_mean_pu", "est_err_I_max_pu",
                                                            "est_err_IN_mean_A", "est_n"]]
    est_summary = est.groupby("level").agg(I_err_mean_pu=("est_err_I_mean_pu", "mean"),
                                           I_err_max_pu=("est_err_I_max_pu", "max"),
                                           IN_err_mean_A=("est_err_IN_mean_A", "mean"),
                                           n_estimates=("est_n", "sum")).reset_index()
    est_summary.to_csv(TAB / "estimator_error.csv", index=False)
    calib = json.loads((OUT / "models" / "estimator_calibration.json").read_text())

    W = []
    W.append("# European LV feeder study: results tables (generated by eu_report.py)\n")
    W.append(f"Runs: {len(df)} ({df.groupby('level').size().to_dict()}). Exploratory: paired seeds, bootstrap CIs, "
             "Wilcoxon p not adjusted for multiplicity.\n")
    W.append("## Paired comparisons (A minus B; negative = A lower)\n")
    W.append("| Comparison | Group | Metric | n | A | B | A−B | 95 % CI | A/B−1 | A better / worse (seeds) | p |")
    W.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in comp.iterrows():
        W.append(f"| {r.comparison} | {r.group} | {r.metric} | {r.n} | {fmt(r.mean_A)} | {fmt(r.mean_B)} | "
                 f"{fmt(r['diff'])} | [{fmt(r.ci_lo)}, {fmt(r.ci_hi)}] | {fmt(r.rel_pct, 0)} % | "
                 f"{r.better_in_n} / {r.worse_in_n} | {fmt(r.p_wilcoxon, 3)} |")
    W.append("\n## Executed switching actions judged unsafe by the OpenDSS oracle (cases 1-14)\n")
    W.append("```\n" + safety.to_string(index=False) + "\n```")
    W.append("\n## Case 15 (deliberately unsafe requests, Level 2)\n")
    W.append("```\n" + json.dumps(gate, indent=2) + "\n```")
    W.append("\n## Gate estimator on this feeder\n")
    W.append("```\n" + est_summary.to_string(index=False) + "\n```")
    W.append("\nCalibration (training seeds only): " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                                               for k, v in calib.items() if k != "note"))
    W.append("\n## Means by case and level\n")
    W.append("```\n" + by_case.round(2).to_string(index=False) + "\n```")
    (OUT / "EU_STUDY_RESULTS.md").write_text("\n".join(W) + "\n", encoding="utf-8")
    print(f"Wrote {OUT / 'EU_STUDY_RESULTS.md'}")


if __name__ == "__main__":
    main()
