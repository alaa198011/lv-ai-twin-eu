"""Stage 2: training data -> estimator calibration -> AI training (train/val seeds only) -> offline AI
evaluation on frozen test scenarios -> Part 2 pilot (validation seeds) -> run count -> Part 2 test runs."""
from hashlib import sha256
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from .scenarios import ROOT, generate, load_config
from .runner import LEVEL_CASES, P2_LEVELS, run_jobs, seed_for
from .stats import power_analysis
from .study_run import digest_json, test_jobs, validate_rows, write_json


def _l0_series(args):
    """Level 0 run at the training step; returns the Tier 1 view (CT noise and bias) of the phase currents."""
    case, seed, dt, root, dur, engine = args
    from .sim import run, DirectInterface
    from .controllers import Level0
    cfg, cc, _ = load_config(root)
    scn = generate(cc, cfg, case, seed, dt_s=dt, duration_h=dur)
    plant, _, _ = run(cfg, scn, Level0(), DirectInterface, engine=engine)
    rng = np.random.default_rng(scn["p2"]["meas_rng_seed"] + [0])
    I = np.c_[plant.rec["IA"], plant.rec["IB"], plant.rec["IC"]] / plant.i_rated
    I = I * (1 + np.array(scn["p2"]["ct_bias"]) + rng.standard_normal(I.shape) * scn["p2"]["defaults"]["ct_noise_pct"] / 100)
    return {"case": case, "seed": seed, "dt": dt, "I_meas": I.astype(np.float32), "amb": scn["ambient"].astype(np.float32)}


def _calib(args):
    """Estimator calibration on one TRAINING scenario: random actions and shadow power-flow solves."""
    case, seed, root, engine = args
    from .sim import Plant
    from .gate import Estimator, neutral_model
    cfg, cc, _ = load_config(root)
    scn = generate(cc, cfg, case, seed, dt_s=60, duration_h=24)
    plant = Plant(cfg, scn, engine=engine)
    rng = np.random.default_rng([seed, 99])
    est = Estimator(cfg, plant.amp_per_kw, plant.i_rated, {"c_I": 1.0, "c_V": 0.0})
    rows = []
    for k in range(len(scn["t"])):
        r0 = plant.step(k)
        if k % 15 or plant.dead.any() or r0["I_fault_A"] > 0:
            continue
        eng = plant.eng
        base = np.zeros(len(eng.slots))
        for j in range(plant.N):
            if plant.served[j] > 0:
                base[eng.slot_index[(j, int(plant.phase[j]))]] = plant.served[j]
        for p in range(3):
            base[eng.slot_index[("evt", p)]] = scn["evt_kw"][k, p]
        for _ in range(4):
            j = int(rng.integers(plant.N))
            kw = base.copy()
            ph = int(plant.phase[j])
            dP = np.zeros(3)
            if plant.nodes[j]["supply"] == "3ph" and rng.random() < 0.6:
                q = int(rng.choice([x for x in range(3) if x != ph]))
                kw[eng.slot_index[(j, ph)]] = 0
                kw[eng.slot_index[(j, q)]] = plant.served[j]
                dP[ph] -= plant.served[j]
                dP[q] += plant.served[j]
            else:
                add = plant.nodes[j]["kw"] * rng.uniform(0.5, 2.0)
                kw[eng.slot_index[(j, ph)]] += add
                dP[ph] += add
            try:
                r1 = eng.solve(kw)
            except RuntimeError:
                continue
            i0, i1 = r0["I"] / plant.i_rated, r1["I"] / plant.i_rated
            v0 = r0["V_pu"][0]
            di_lin = dP * plant.amp_per_kw / np.maximum(v0, 0.85)
            vb0, vb1 = r0["V_pu"].min(0), r1["V_pu"].min(0)
            for p in range(3):
                if abs(di_lin[p]) > 1e-6:
                    rows.append({"di_lin": di_lin[p], "di_act": i1[p] - i0[p], "dv_act": vb1[p] - vb0[p],
                                 "in_lin": neutral_model(i0 + di_lin, plant.i_rated) - neutral_model(i0, plant.i_rated),
                                 "in_act": r1["I_N"] - r0["I_N"]})
        eng.solve(base)
    return rows


def _i_rated(root):
    t = load_config(root)[0]["transformer"]
    return t["kva"] * 1000 / (np.sqrt(3) * t["kv_lv"] * 1000)     # 144.3 A on the original feeder


def calibrate(train_seeds, root, workers, out, engine, margin_floor):
    ctx = get_context("spawn")
    with ctx.Pool(workers) as pool:
        rows = sum(pool.map(_calib, [(c, s, root, engine) for c, s in train_seeds]), [])
    df = pd.DataFrame(rows)
    c_I = float((df.di_lin * df.di_act).sum() / (df.di_lin ** 2).sum())
    res_I = df.di_act - c_I * df.di_lin
    c_V = float(-(df.di_lin * df.dv_act).sum() / (df.di_lin ** 2).sum())
    res_V = df.dv_act + c_V * df.di_lin
    res_N = df.in_act - df.in_lin
    ct_noise = 0.01 * 1.0 * 3                      # 3 sigma of the 1 % CT noise at 1 pu
    base_margin = float(np.percentile(np.abs(res_I), 99.9) + ct_noise + 0.005 * 3)
    calib = {"c_I": c_I, "c_V": c_V,
             "margin_I_pu": max(base_margin, margin_floor),
             "training_margin_I_pu": base_margin, "configured_margin_floor_I_pu": margin_floor,
             "margin_V_pu": float(np.percentile(np.abs(res_V), 99.9) + 0.006),
             "margin_N_A": float(np.percentile(np.abs(res_N), 99.9) + 3 * 0.01 * _i_rated(root)),
             "n_samples": len(df), "engine": engine, "residual_I_p99_9": float(np.percentile(np.abs(res_I), 99.9)),
             "note": "Linear sensitivity estimator; coefficients and 99.9th-percentile error margins calibrated "
                     "from phase residuals of training-only shadow power-flow solves, plus measurement noise."}
    Path(out).mkdir(parents=True, exist_ok=True)
    write_json(Path(out) / "estimator_calibration.json", calib)
    return calib


def validate_ai_evaluation(out, manifest):
    expected = {(int(case), seed) for case, seeds in manifest["cases"].items()
                if int(case) <= 11 for seed in seeds}
    if not expected:
        raise RuntimeError("AI evaluation requires at least one Part 1 case.")
    for name, key, values in (("forecast", "horizon_min", (5, 15, 30)),
                              ("overload", "detector", ("AI", "threshold"))):
        path = out / f"ai_eval_{name}.csv"
        if not path.is_file():
            raise RuntimeError(f"Missing {path.name}. Complete stage 2.")
        rows = list(pd.read_csv(path)[["case", "seed", key]].itertuples(index=False, name=None))
        planned = {(case, seed, value) for case, seed in expected for value in values}
        if len(rows) != len(set(rows)) or set(rows) != planned:
            raise RuntimeError(f"Offline AI results in {path.name} do not match the frozen test manifest.")


def stage2(args, study, out, identity, manifest, checksum, *, pilot_only=False):
    from .ai import evaluate, train
    if not pilot_only:
        if not (out / "run_count.json").exists() or not (out / "runs.csv").exists():
            raise RuntimeError("Complete stage 1 in this output directory before starting stage 2.")
        current = pd.read_csv(out / "runs.csv")
        validate_rows(current, test_jobs(manifest, "all"), identity, allow_incomplete=True)
        validate_rows(current.query("level in ['L0', 'L1']"), test_jobs(manifest, 1), identity)
    settings = identity["settings"]
    engine = identity["engine"]
    root = str(ROOT)
    models = out / "models"
    tr_n, va_n = settings["train_per_case"], settings["val_per_case"]
    train_seeds = [(c, seed_for(study, "train", c, i)) for c in range(1, 12) for i in range(tr_n)]
    val_seeds = [(c, seed_for(study, "val", c, i)) for c in range(1, 12) for i in range(va_n)]
    test_seeds = {s for ss in manifest["cases"].values() for s in ss}
    pilot_seeds = {seed_for(study, "pilot", c, i) for c in settings["cases"]
                   for i in range(study["pilot"]["seeds_per_case"])}
    partitions = [{s for _, s in train_seeds}, {s for _, s in val_seeds}, test_seeds, pilot_seeds]
    if any(a & b for i, a in enumerate(partitions) for b in partitions[i + 1:]):
        raise RuntimeError("Training, validation, pilot, and test seed partitions must be disjoint.")

    ctx = get_context("spawn")
    dt = settings["training_dt_s"]
    marker = models / "training_manifest.json"
    files = [models / name for name in ("tier1_models.pkl", "model_registry.json", "estimator_calibration.json")]
    training_identity = digest_json({"study": identity, "test": checksum, "train": train_seeds, "validation": val_seeds})

    def model_hashes():
        return {f.name: sha256(f.read_bytes()).hexdigest() for f in files}

    if marker.exists():
        if not all(f.is_file() for f in files) or json.loads(marker.read_text()) != {
                "training_identity": training_identity, "sha256": model_hashes()}:
            raise RuntimeError("Cached AI model or calibration does not match the training manifest.")
    else:
        t0 = time.time()
        print(f"[stage 2] calibrating on {len(train_seeds[::3])} training episodes ({engine})", flush=True)
        calibrate(train_seeds[::3], root, args.workers, models, engine,
                  study["estimator_current_margin_floor_pu"])
        print(f"[stage 2] generating {len(train_seeds)} train + {len(val_seeds)} validation episodes", flush=True)
        with ctx.Pool(args.workers) as pool:
            tr = pool.map(_l0_series, [(c, s, dt, root, 24, engine) for c, s in train_seeds])
            va = pool.map(_l0_series, [(c, s, dt, root, 24, engine) for c, s in val_seeds])
        train(tr, va, models, checksum)
        write_json(marker, {"training_identity": training_identity, "sha256": model_hashes()})
        print(f"[stage 2] models trained in {(time.time() - t0) / 60:.1f} min", flush=True)

    opts = {"root": root, "engine": engine, "models_dir": str(models)}
    if args.mode == "full":
        jobs = [(level, case, seed_for(study, "pilot", case, i), False)
                for level in (P2_LEVELS if pilot_only else ("L1P2", "L2"))
                for case in settings["cases"] if case in LEVEL_CASES[level] and (pilot_only or case <= 14)
                for i in range(study["pilot"]["seeds_per_case"])]
        pilot = run_jobs(jobs, out / "pilot", args.workers, dict(opts, split="pilot"),
                         identity=identity, csv_name="runs_p2.csv", label="Part 2 pilot",
                         allowed_jobs=[(lv, c, seed_for(study, "pilot", c, i), False)
                                       for lv in P2_LEVELS for c in settings["cases"] if c in LEVEL_CASES[lv]
                                       for i in range(study["pilot"]["seeds_per_case"])])
        estimates, maximum = power_analysis(pilot[pilot.case.le(14)], "L1P2", "L2", study["primary_metrics"], study["power"])
        estimates.to_csv(out / "pilot" / "power_analysis_part2.csv", index=False)
        counts = json.loads((out / "run_count.json").read_text())
        counts["pilot_part2_max_estimate"] = maximum
        write_json(out / "run_count.json", counts)
        if maximum and maximum > settings["n_test"]:
            print("[stage 2] Pilot variance suggests more episodes for some endpoints than the configured count.",
                  flush=True)

    if pilot_only:
        from .decision_audit import decision_audit
        from .evaluation import centralized_equivalence, execution_summary, paired_case15
        pilot_dir = out / "pilot"
        gates, estimator = decision_audit(pilot_dir, pilot, load_config(root)[0])
        gates.to_csv(pilot_dir / "gate_decisions_summary.csv", index=False)
        estimator.to_csv(pilot_dir / "estimator_margin_coverage.csv", index=False)
        execution_summary(pilot, None).to_csv(pilot_dir / "execution_safety.csv", index=False)
        write_json(pilot_dir / "central_equivalence.json", centralized_equivalence(pilot, None))
        write_json(pilot_dir / "case15_paired_safety.json", paired_case15(pilot))
        print(f"Pilot complete: {out / 'pilot'}", flush=True)
        return

    if not all((out / f"ai_eval_{name}.csv").exists() for name in ("forecast", "overload")):
        episodes = [(int(c), s, dt, root, 24, engine) for c, ss in manifest["cases"].items()
                    if int(c) <= 11 for s in ss]
        with ctx.Pool(args.workers) as pool:
            series = pool.map(_l0_series, episodes)
        fc, ev = evaluate(series, models)
        for stem, frame in (("forecast", fc), ("overload", ev)):
            tmp = out / f"ai_eval_{stem}.tmp"
            frame.to_csv(tmp, index=False)
            tmp.replace(out / f"ai_eval_{stem}.csv")
    validate_ai_evaluation(out, manifest)

    matrix = test_jobs(manifest, "all")
    rows = run_jobs(test_jobs(manifest, 2), out, args.workers, identity=identity, allowed_jobs=matrix,
                    opts=dict(opts, split="test", duration_h=settings["duration_h"]), label="Part 2 test")
    validate_rows(rows, matrix, identity)
