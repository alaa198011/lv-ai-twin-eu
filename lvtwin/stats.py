"""Paired statistics: bootstrap CIs, Wilcoxon signed-rank tests, effect sizes, power analysis."""
import numpy as np
import pandas as pd
from scipy import stats

REPORT_GROUPS = {"Normal (1-3)": [1, 2, 3], "Phase imbalance (4-5)": [4, 5], "Overload (6-9)": [6, 7, 8, 9],
                 "Abnormal voltage (10)": [10], "Electrical faults (11)": [11],
                 "Measurement/comm/switching failures (12-14)": [12, 13, 14], "Gate test (15)": [15]}


def group_of(case):
    for g, cs in REPORT_GROUPS.items():
        if case in cs:
            return g
    return "?"


def paired_frame(df, metric, a, b):
    x = df[df.level == a].set_index(["case", "seed"])[metric]
    y = df[df.level == b].set_index(["case", "seed"])[metric]
    j = pd.concat([x.rename("a"), y.rename("b")], axis=1).dropna()
    return j


def bootstrap_ci(d, n_boot=5000, seed=12345, alpha=0.05):
    d = np.asarray(d, float)
    if len(d) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    means = d[idx].mean(1)
    return tuple(np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def relative_bootstrap_ci(a, b, n_boot=5000, seed=12345, alpha=0.05):
    """Resample the pairing and recompute the baseline denominator on each draw."""
    if len(a) < 2:
        return np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    means_a, means_b = a[idx].mean(1), b[idx].mean(1)
    if np.any(np.abs(means_a) <= 1e-9):
        return np.nan, np.nan
    relative = 100 * (means_b - means_a) / np.abs(means_a)
    return tuple(np.percentile(relative, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def holm_adjust(values):
    """Holm-adjust a family of p-values, leaving unavailable results unavailable."""
    result = [None] * len(values)
    ranked = sorted((p, i) for i, p in enumerate(values) if p is not None and np.isfinite(p))
    largest = 0.0
    for rank, (p, i) in enumerate(ranked):
        largest = max(largest, (len(values) - rank) * p)
        result[i] = min(1.0, largest)
    return result


def compare(a_vals, b_vals, spec=None):
    """Paired comparison of b against a (b - a). spec: {better, min_abs, min_rel} from study.yaml."""
    a, b = np.asarray(a_vals, float), np.asarray(b_vals, float)
    d = b - a
    n = len(d)
    out = {"n": n, "mean_a": a.mean() if n else np.nan, "mean_b": b.mean() if n else np.nan,
           "diff": d.mean() if n else np.nan}
    out["rel_pct"] = 100 * out["diff"] / abs(out["mean_a"]) if n and abs(out["mean_a"]) > 1e-9 else np.nan
    lo, hi = bootstrap_ci(d)
    out["ci_lo"], out["ci_hi"] = lo, hi
    out["rel_ci_lo"], out["rel_ci_hi"] = relative_bootstrap_ci(a, b)
    if n >= 2 and np.any(np.abs(d) > 1e-12):
        try:
            out["p"] = float(stats.wilcoxon(d, zero_method="zsplit").pvalue)
        except ValueError:
            out["p"] = np.nan
        pos, neg = d[d > 0], d[d < 0]
        ranks = stats.rankdata(np.abs(d))
        rp, rn = ranks[d > 0].sum(), ranks[d < 0].sum()
        out["effect_r"] = (rp - rn) / (rp + rn) if rp + rn > 0 else 0.0   # matched-pairs rank-biserial
        sd = d.std(ddof=1)
        out["cohen_dz"] = d.mean() / sd if sd > 0 else np.inf * np.sign(d.mean())
    else:
        out["p"], out["effect_r"], out["cohen_dz"] = 1.0, 0.0, 0.0
    if spec:
        sign = -1 if spec["better"] == "lower" else 1
        thr = max(spec["min_abs"], spec["min_rel"] * abs(out["mean_a"]) if n else 0)
        out["threshold"] = thr
        sig = (out["p"] < 0.05) and not (lo <= 0 <= hi)
        better = sign * out["diff"] > 0
        big = abs(out["diff"]) >= thr
        out["verdict"] = ("improvement" if sig and better and big else
                          "worse" if sig and (not better) and big else
                          "significant but below threshold" if sig else "no significant difference")
    return out


def compare_levels(df, metric, a, b, spec=None, by="group"):
    rows = []
    keys = REPORT_GROUPS.items() if by == "group" else [(f"Case {c}", [c]) for c in sorted(df.case.unique())]
    for name, cases in keys:
        sub = df[df.case.isin(cases)]
        j = paired_frame(sub, metric, a, b)
        if len(j) == 0:
            continue
        r = compare(j.a.values, j.b.values, spec)
        r.update({"scope": name, "metric": metric, "a": a, "b": b})
        rows.append(r)
    return pd.DataFrame(rows)


def n_required(d, delta, alpha=0.05, power=0.8):
    """Seeds needed for a paired test to detect a mean difference of size delta (normal approximation,
    divided by the Wilcoxon asymptotic relative efficiency 0.955)."""
    sd = np.std(d, ddof=1) if len(d) > 1 else np.nan
    if not np.isfinite(sd) or sd == 0 or delta <= 0:
        return 2
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil((z * sd / delta) ** 2 / 0.955)) + 1


def power_analysis(df, a, b, primary, pw):
    rows = []
    for metric, spec in primary.items():
        for case in sorted(df.case.unique()):
            j = paired_frame(df[df.case == case], metric, a, b)
            if len(j) < 2:
                continue
            d = (j.b - j.a).values
            delta = max(spec["min_abs"], spec["min_rel"] * abs(j.a.mean()))
            rows.append({"metric": metric, "case": case, "sd_diff": np.std(d, ddof=1), "mean_diff": d.mean(),
                         "delta": delta, "n_needed": n_required(d, delta, pw["alpha"], pw["power"])})
    pa = pd.DataFrame(rows)
    n = int(pa.n_needed.max()) if len(pa) else None
    return pa, n


def clopper_pearson_upper(k, n, alpha=0.05):
    """One-sided upper 95 % bound on a rate with k events in n trials."""
    if n == 0:
        return np.nan
    return float(stats.beta.ppf(1 - alpha, k + 1, n - k)) if k < n else 1.0
