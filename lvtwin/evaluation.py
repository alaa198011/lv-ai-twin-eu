"""Paired service and equivalence criteria, plus episode-level safety summaries."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest, t

from .stats import clopper_pearson_upper, holm_adjust, paired_frame


def paired_interval(differences, *, confidence=0.90):
    d = np.asarray(differences, dtype=float)
    if len(d) < 2:
        return None
    mean = float(d.mean())
    half = float(t.ppf((1 + confidence) / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return mean - half, mean + half


def paired_service_ok(frame, margin, *, alpha=0.05):
    # Upper end of a two-sided 90% interval is a one-sided 95% upper bound.
    ci = paired_interval(frame.b - frame.a, confidence=1 - 2 * alpha)
    return None if margin is None or ci is None else ci[1] <= margin


def centralized_equivalence(df, margin, *, alpha=0.05):
    rows = []
    for scope, cases in (("Phase imbalance", [4, 5]), ("Disturbances", [12, 13, 14])):
        subset = df[df.case.isin(cases)]
        frame = paired_frame(subset, "VUF_mean_pct", "L2U", "L2C")
        switches = paired_frame(subset, "n_phase_changes", "L2U", "L2C").reindex(frame.index)
        active_both = int((switches.a.gt(0) & switches.b.gt(0)).sum())
        active_either = int((switches.a.gt(0) | switches.b.gt(0)).sum())
        d = (frame.b - frame.a).to_numpy()
        mean = float(d.mean()) if len(d) else None
        ci = paired_interval(d)
        complete = set(frame.index.get_level_values("case")) == set(cases)
        p = None
        if ci is not None and active_both and complete and margin is not None:
            se = d.std(ddof=1) / np.sqrt(len(d))
            if se > 0:
                p = float(max(t.sf((mean + margin) / se, len(d) - 1),
                              t.cdf((mean - margin) / se, len(d) - 1)))
            else:
                p = 0.0 if abs(mean) < margin else 1.0
        rows.append({"scope": scope, "cases": cases, "n": len(frame),
                     "pairs_either_switched": active_either, "pairs_both_switched": active_both,
                     "equal_vuf_pairs": int(np.sum(d == 0)), "difference": mean,
                     "ci90_pp": list(ci) if ci else None, "margin_pp": margin, "p_raw": p})
    for row, p_holm in zip(rows, holm_adjust([row["p_raw"] for row in rows])):
        row.update(p_holm=p_holm, met=None if p_holm is None else p_holm < alpha)
    return rows


def execution_summary(df, limit):
    rows = []
    for scope, cases in (("cases 1–14", range(1, 15)), ("case 15", (15,))):
        sub = df[df.case.isin(cases)]
        for level in ("L1P2", "L2R", "L2", "L2U", "L2C"):
            subset = sub[sub.level == level]
            if subset.empty:
                continue
            affected = subset.unsafe_executed_n.gt(0)
            uncertain = subset.unknown_executed_n.gt(0)
            exposed = subset.assessed_executed_n.add(subset.unknown_executed_n).gt(0)
            bound = (clopper_pearson_upper(int((affected | uncertain).sum()), len(subset))
                     if scope == "case 15" else None)
            rows.append({"scope": scope, "level": level, "episodes": len(subset),
                         "episodes_with_execution": int(exposed.sum()),
                         "assessed_executions": int(subset.assessed_executed_n.sum()),
                         "unsafe_executions": int(subset.unsafe_executed_n.sum()),
                         "unknown_executions": int(subset.unknown_executed_n.sum()),
                         "episodes_with_unsafe": int(affected.sum()),
                         "additional_episodes_with_unknown": int((~affected & uncertain).sum()),
                         "episode_rate_upper95": bound,
                         "configured_limit_met": None if limit is None or bound is None or not exposed.any() else bound <= limit})
    return pd.DataFrame(rows)


def paired_case15(df):
    frame = df[df.case.eq(15) & df.level.isin(["L2", "L2U"])].copy()
    frame["event"] = frame.unsafe_executed_n.gt(0)
    frame["unknown"] = frame.unknown_executed_n.gt(0)
    paired = frame.pivot(index="seed", columns="level", values=["event", "unknown"])
    if not {"L2", "L2U"} <= set(paired.columns.get_level_values(1)):
        return {"pairs": 0}
    events = paired["event"].dropna().astype(bool)
    clean = ~paired["unknown"].loc[events.index].fillna(True).astype(bool).any(axis=1)
    observed = events[clean]
    ungated_only = int((observed.L2U & ~observed.L2).sum())
    gated_only = int((observed.L2 & ~observed.L2U).sum())
    discordant = ungated_only + gated_only
    return {"pairs": len(events), "pairs_with_unknown": int((~clean).sum()),
            "ungated_only": ungated_only, "gated_only": gated_only,
            "exact_two_sided_p": float(binomtest(ungated_only, discordant).pvalue) if discordant else None}
