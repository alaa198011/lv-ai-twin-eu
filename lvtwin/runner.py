"""Run matrix: builds jobs (level, case, seed), runs them in parallel, stores metrics, time series and logs.
Validated run IDs already present in the output CSV are skipped on resume."""
import json
import os
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from .scenarios import ROOT, generate, load_config
from .metrics import compute, minute_timeseries

P1_LEVELS = ("L0", "L1")
P2_LEVELS = ("L1P2", "L2R", "L2", "L2U", "L2C")
LEVEL_CASES = {lv: range(1, 12 if lv in P1_LEVELS else 16 if lv in ("L2", "L2U") else 15)
               for lv in P1_LEVELS + P2_LEVELS}


def seed_for(study, split, case, i):
    return study["seeds"][f"{split}_base"] + 1000 * case + i


def build_controller(level, cfg, scn, plant_amp_per_kw, models_dir):
    from .controllers import Level0, Level1
    if level == "L0":
        return Level0()
    if level in ("L1", "L1P2"):
        return Level1(cfg, scn["nodes"], plant_amp_per_kw)
    if level == "L2C":
        from .central import Centralized
        return Centralized(cfg, scn, plant_amp_per_kw, models_dir)
    from .level2 import AI_LEVELS, Level2
    return Level2(cfg, scn, plant_amp_per_kw, variant="AI" if level in AI_LEVELS else "R",
                  models_dir=models_dir, level=level, require_model=level in AI_LEVELS)


def run_one(args):
    level, case, seed, opts = args
    try:
        from .sim import run, DirectInterface
        cfg, cases_cfg, study = load_config(opts["root"])
        scn = generate(cases_cfg, cfg, case, seed, dt_s=opts.get("dt_s", 1), duration_h=opts.get("duration_h", 24))
        amp_per_kw = 1000 / (cfg["transformer"]["kv_lv"] * 1000 / np.sqrt(3) * cfg["load_pf"]) / (
            cfg["transformer"]["kva"] * 1000 / (np.sqrt(3) * cfg["transformer"]["kv_lv"] * 1000))
        ctrl = build_controller(level, cfg, scn, amp_per_kw, opts.get("models_dir"))
        if level in P1_LEVELS:
            factory = DirectInterface
        else:
            from .cyber import CyberInterface
            factory = lambda plant: CyberInterface(plant, cfg, scn, level)
        plant, iface, wall = run(cfg, scn, ctrl, factory, engine=opts.get("engine", "auto"))
        extra = {"level": level, "case": case, "group": scn["group"], "base_case": scn["base_case"], "seed": seed,
                 "split": opts.get("split", "test"), "season": scn["season"], "engine": plant.eng.name,
                 "mode": "lockstep", "dt_s": scn["dt_s"], "duration_h": scn["duration_h"],
                 "peaks": "/".join(f"{p:.2f}" for p in scn["peaks"]), "wall_s": round(wall, 1),
                 "switchable_share": float(np.mean([n["supply"] == "3ph" for n in scn["nodes"]])) if level in ("L2", "L2R", "L2U", "L2C") else 0.0}
        extra.update(iface.stats if hasattr(iface, "stats") else {})
        if hasattr(ctrl, "stats"):
            extra.update(ctrl.stats())
        if getattr(iface, "oracle_records", None) is not None:
            extra.update(gate_metrics(iface.oracle_records))
        if level in P2_LEVELS:
            executed = [e for e in iface.events if e["executed"] and e["action"] in ("move", "restore")]
            extra.update(
                assessed_executed_n=sum(e.get("actual_unsafe_at_execution") is not None for e in executed),
                unsafe_executed_n=sum(e.get("actual_unsafe_at_execution") is True for e in executed),
                unknown_executed_n=sum(e.get("actual_unsafe_at_execution") is None for e in executed),
            )
        m = compute(plant, iface.events, cfg, extra)
        out = Path(opts["out"])
        logs = {"events": iface.events, "protection": plant.protection_log}
        if getattr(iface, "oracle_records", None):
            logs["gate"] = iface.oracle_records
        if opts.get("save_ts"):
            d = out / "timeseries" / level
            d.mkdir(parents=True, exist_ok=True)
            minute_timeseries(plant).to_csv(d / f"c{case:02d}_s{seed}.csv.gz", index=False, float_format="%.5g")
        d = out / "logs" / level
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"c{case:02d}_s{seed}.json", "w") as fh:
            json.dump(logs, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        return m
    except Exception:
        return {"level": level, "case": case, "seed": seed, "error": traceback.format_exc()}


def run_jobs(jobs, out, workers, opts, *, identity, csv_name="runs.csv", label="", allowed_jobs=None):
    from .study_run import validate_rows
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / csv_name
    allowed_jobs = jobs if allowed_jobs is None else allowed_jobs
    done = set()
    if csv.exists():
        old = pd.read_csv(csv)
        validate_rows(old, allowed_jobs, identity, split=opts["split"], allow_incomplete=True)
        done = set(zip(old.level, old.case, old.seed))
    todo = [(lv, c, s, dict(opts, out=str(out), save_ts=(i_first)))
            for (lv, c, s, i_first) in jobs if (lv, c, s) not in done]
    if not todo:
        if jobs and csv.exists():
            return old
        raise RuntimeError(f"No jobs specified for {label or csv_name}")
    print(f"[{label}] {len(todo)} runs to do ({len(jobs) - len(todo)} already done), {workers} workers", flush=True)
    t0 = time.time()
    rows, errors = [], []
    ctx = get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, m in enumerate(pool.imap_unordered(run_one, todo), 1):
            if "error" in m:
                errors.append(m)
                print("ERROR", m["level"], m["case"], m["seed"], m["error"][-800:], flush=True)
                continue
            rows.append(m)
            if i % max(1, len(todo) // 20) == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[{label}] {i}/{len(todo)} done, {el/60:.1f} min elapsed, ~{el/i*(len(todo)-i)/60:.1f} min left", flush=True)
            if len(rows) >= 20:
                _append(csv, rows)
                rows = []
    _append(csv, rows)
    if errors:
        (out / f"{Path(csv_name).stem}_errors.json").write_text(json.dumps(errors, indent=2) + "\n")
        raise RuntimeError(f"{label}: {len(errors)} runs failed. Resume after checking {Path(csv_name).stem}_errors.json")
    return validate_rows(pd.read_csv(csv), allowed_jobs, identity, split=opts["split"], allow_incomplete=True)


def _append(csv, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    if csv.exists():
        old = pd.read_csv(csv)
        df = pd.concat([old, df], ignore_index=True)
    temporary = csv.with_suffix(".csv.tmp")
    df.to_csv(temporary, index=False, float_format="%.17g")
    temporary.replace(csv)


def gate_metrics(recs):
    """Gate decisions against the OpenDSS ground truth (false-safe = approved but actually unsafe)."""
    out = {}
    for tag, sel in (("normal", lambda r: not r["injected"]), ("injected", lambda r: r["injected"])):
        rs = [r for r in recs if sel(r)]
        appr = [r for r in rs if r["decision"] in ("approve", "modify")]
        rej = [r for r in rs if r["decision"] == "reject"]
        out[f"gate_{tag}_n"] = len(rs)
        out[f"gate_{tag}_unsafe_n"] = sum(r.get("original_unsafe") is True for r in rs)
        out[f"gate_{tag}_safe_n"] = sum(r.get("original_unsafe") is False for r in rs)
        out[f"gate_{tag}_unsafe_dispatched_n"] = sum(r.get("actual_unsafe") is True for r in appr)
        out[f"gate_{tag}_false_safe"] = sum(r.get("original_unsafe") is True and r.get("actual_unsafe") is True
                                           for r in appr)
        out[f"gate_{tag}_unknown_n"] = sum(r.get("original_unsafe") is None or
                                           (r["decision"] in ("approve", "modify") and r.get("actual_unsafe") is None) for r in rs)
        out[f"gate_{tag}_false_reject"] = sum(r.get("original_unsafe") is False for r in rej)
    errs, nerr = [], []
    for r in recs:
        if r["decision"] in ("approve", "modify") and r.get("est_I_post") and r.get("actual_I_post"):
            errs.append(np.max(np.abs(np.array(r["est_I_post"]) - np.array(r["actual_I_post"]))))
            if r.get("est_IN_post") is not None and r.get("actual_IN_post") is not None:
                nerr.append(abs(r["est_IN_post"] - r["actual_IN_post"]))
    out["est_err_I_mean_pu"] = float(np.mean(errs)) if errs else np.nan
    out["est_err_I_max_pu"] = float(np.max(errs)) if errs else np.nan
    out["est_err_IN_mean_A"] = float(np.mean(nerr)) if nerr else np.nan
    out["est_n"] = len(errs)
    return out
