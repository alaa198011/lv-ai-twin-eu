"""Aggregate comparable decision logs and audit the gate's current margin offline."""
from collections import defaultdict
import json

import numpy as np
import pandas as pd

from .gate import current_limit_reasons


GATE_COLUMNS = ("scope", "level", "source", "action", "candidates", "original_unsafe", "original_safe",
                "safe_rejected", "unsafe_dispatched", "unsafe_originals_dispatched_unsafe",
                "unknown_decisions", "safe_rejection_pct")
EST_COLUMNS = ("scope", "level", "source", "action", "decision", "estimated", "assessed", "unknown",
               "absolute_error_coverage_pct", "upper_error_coverage_pct", "max_abs_error_pu",
               "p99_abs_error_pu", "max_underestimation_pu", "margin_pu", "current_screen_would_reject",
               "worst_case", "worst_seed", "worst_candidate_id")
GATED_LEVELS = ("L2R", "L2", "L2U", "L2C")


def decision_audit(out, runs, cfg):
    counts = defaultdict(lambda: [0] * 7)
    estimates = defaultdict(list)
    unknown = defaultdict(int)
    for run in runs[runs.level.isin(GATED_LEVELS)].itertuples():
        path = out / "logs" / run.level / f"c{run.case:02d}_s{run.seed}.json"
        logs = json.loads(path.read_text()).get("gate", [])
        if len(logs) != run.gate_normal_n + run.gate_injected_n:
            raise RuntimeError(f"Decision log count disagrees with the run table: {path}")
        scope = "case 15" if run.case == 15 else "cases 1–14"
        for r in logs:
            src = "injected" if r["injected"] else "normal"
            key = (scope, run.level, src, r["action"])
            sent = r["decision"] in ("approve", "modify")
            original, actual = r.get("original_unsafe"), r.get("actual_unsafe")
            increments = (1, original is True, original is False,
                          original is False and not sent, sent and actual is True,
                          original is True and sent and actual is True,
                          original is None or (sent and actual is None))
            for i, amount in enumerate(increments):
                counts[key][i] += amount
            if r.get("est_I_post") is None:
                continue
            audit_key = (*key, r["decision"])
            if r.get("actual_I_post") is None:
                unknown[audit_key] += 1
                continue
            ref = np.asarray(r["actual_I_post"])
            error = ref - np.asarray(r["est_I_post"])
            margin = r["current_margin_pu"]
            reject = sent and bool(current_limit_reasons(r["action"], r["est_current_check_phase"],
                                                        np.asarray(r["est_I_pre"]), ref, margin, cfg))
            estimates[audit_key].append((float(np.abs(error).max()), float(error.max()), margin, reject,
                                         run.case, run.seed, r["candidate_id"]))
    gate_rows = [(*key, *n, 100 * n[3] / n[2] if n[2] else None) for key, n in sorted(counts.items())]
    estimate_rows = []
    for key in sorted(set(estimates) | set(unknown)):
        entries = estimates[key]
        n = len(entries)
        if n:
            abs_err, under, margins, would_reject, *_ = map(np.asarray, zip(*entries))
            worst = max(entries, key=lambda row: row[0])
            metrics = (100 * np.mean(abs_err <= margins), 100 * np.mean(under <= margins), worst[0],
                       float(np.quantile(abs_err, 0.99)), float(under.max()), float(margins.max()),
                       int(would_reject.sum()), *worst[4:])
        else:
            metrics = (None,) * 10
        estimate_rows.append((*key, n + unknown[key], n, unknown[key], *metrics))
    return pd.DataFrame(gate_rows, columns=GATE_COLUMNS), pd.DataFrame(estimate_rows, columns=EST_COLUMNS)
