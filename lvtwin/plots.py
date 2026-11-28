"""Static figures (PNG) for the reports. Fixed colour per level (never by rank); gray = Level 0 baseline."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LEVEL_COLOR = {"L0": "#8a8a8a", "L1": "#257de0", "L1P2": "#f47230", "L2R": "#00b894", "L2": "#6a4ce2", "L2U": "#b6463c", "L2C": "#50576b"}
LEVEL_LABEL = {"L0": "Level 0", "L1": "Level 1", "L1P2": "Level 1-P2", "L2R": "Level 2-R", "L2": "Level 2", "L2U": "Level 2-U", "L2C": "Level 2-C"}
PH = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def case_timeseries(ts_by_level, title, path):
    levels = list(ts_by_level)
    fig, axes = plt.subplots(4, len(levels), figsize=(4.2 * len(levels), 10), sharex=True, sharey="row", squeeze=False)
    for col, lv in enumerate(levels):
        ts = ts_by_level[lv]
        h = ts.t_min / 60
        ax = axes[0, col]
        for p in "ABC":
            ax.plot(h, ts[f"I_{p}_max_pu"], color=PH[p], lw=1.1, label=f"Phase {p}")
        ax.axhline(1.0, color=INK2, lw=0.8, ls="--")
        ax.set_title(LEVEL_LABEL[lv], fontsize=11, color=INK, loc="left")
        axes[1, col].plot(h, ts.I_N_A, color=INK2, lw=1.1)
        axes[2, col].plot(h, ts.theta_hs_C, color=PH["A"], lw=1.1, label="hot-spot (est.)")
        axes[2, col].plot(h, ts.theta_oil_C, color=PH["B"], lw=1.1, label="top-oil (est.)")
        axes[3, col].plot(h, ts.P_demand_kW, color=INK2, lw=1.0, label="demand")
        axes[3, col].plot(h, ts.P_served_kW, color=PH["A"], lw=1.1, label="served")
        axes[3, col].set_xlabel("Hour of day", fontsize=9)
    axes[0, 0].set_ylabel("Phase current, 1-min max (pu)", fontsize=9)
    axes[1, 0].set_ylabel("Neutral current (A)", fontsize=9)
    axes[2, 0].set_ylabel("Estimated temperature (°C)", fontsize=9)
    axes[3, 0].set_ylabel("Power (kW)", fontsize=9)
    for ax in axes.flat:
        _style(ax)
    axes[0, 0].legend(fontsize=7, frameon=False, ncol=3)
    axes[2, 0].legend(fontsize=7, frameon=False)
    axes[3, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def metric_by_case(df, metrics, levels, path, title):
    """Small multiples: one panel per metric, mean per case with 95 % CI (t-interval), one marker per level."""
    k = len(metrics)
    cols = 2
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.0 * rows), squeeze=False)
    cases = sorted(df.case.unique())
    off = np.linspace(-0.25, 0.25, len(levels))
    for i, (m, lab) in enumerate(metrics):
        ax = axes.flat[i]
        for o, lv in zip(off, levels):
            sub = df[df.level == lv].groupby("case")[m]
            mu, sd, n = sub.mean(), sub.std(), sub.count()
            ci = 1.96 * sd / np.sqrt(n.clip(lower=1))
            xs = [c + o for c in mu.index]
            ax.errorbar(xs, mu.values, yerr=ci.fillna(0).values, fmt="o", ms=4, lw=1, color=LEVEL_COLOR[lv],
                        label=LEVEL_LABEL[lv], capsize=0)
        ax.set_title(lab, fontsize=9, color=INK, loc="left")
        ax.set_xticks(cases)
        _style(ax)
    for j in range(k, rows * cols):
        axes.flat[j].axis("off")
    axes.flat[0].legend(fontsize=7, frameon=False, ncol=len(levels))
    for ax in axes[-1]:
        ax.set_xlabel("Case", fontsize=8)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
