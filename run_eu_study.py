"""European LV feeder study: train on training seeds, then run the reduced test matrix (config/eu_study.yaml).

    python crosscheck_eu.py                 # step 1: electrical cross-check against the published feeder
    python run_eu_study.py --workers 4      # steps 2-3: about 2-3 h on 4 cores; resumable
    python eu_report.py                     # tables and EU_STUDY_RESULTS.md from results/eu_study/

The frozen fingerprint (config, network files, code, test seeds) is written before the first run; a later start
with different inputs is refused, so the settings cannot drift between runs.
"""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import json
import time
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "eu_study"


def fingerprint(eu, study):
    files = sorted([*ROOT.glob("config/*.yaml"), *ROOT.glob("lvtwin/*.py"), *ROOT.glob("network/european_lv/*.*"),
                    *ROOT.glob("network/european_lv/Daily_1min_100profiles/*.txt"), ROOT / "run_eu_study.py"])
    seeds = test_seeds(eu, study)
    return {"inputs": {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files},
            "test_seeds": {str(c): s for c, s in seeds.items()}}


def test_seeds(eu, study):
    from lvtwin.runner import seed_for
    cases = sorted(set(eu["cases_part1"]) | set(eu["cases_part2"]) | ({15} if eu["case15"] else set()))
    return {c: [seed_for(study, "test", c, i) for i in range(eu["n_case15"] if c == 15 else eu["n_test"])]
            for c in cases}


def jobs(eu, seeds):
    out = []
    for c, ss in seeds.items():
        levels = (eu["levels_part1"] if c in eu["cases_part1"] else []) + \
                 (eu["levels_part2"] if c in eu["cases_part2"] else []) + (["L2"] if c == 15 else [])
        for lv in levels:
            out += [(lv, c, s, i == 0) for i, s in enumerate(ss)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--smoke", action="store_true", help="2-minute pipeline check (0.5 h episodes, 1 seed), "
                    "written to results/eu_smoke; its numbers mean nothing")
    args = ap.parse_args()
    global OUT
    from lvtwin.ai import train
    from lvtwin.runner import run_jobs, seed_for
    from lvtwin.scenarios import load_config
    from lvtwin.stage2 import _l0_series, calibrate
    from lvtwin.study_run import write_json
    cfg, _, study = load_config(ROOT)
    eu = yaml.safe_load((ROOT / "config" / "eu_study.yaml").read_text())
    if args.smoke:
        OUT = ROOT / "results" / "eu_smoke"
        eu.update(n_test=1, n_case15=1, train_per_case=1, val_per_case=1, training_cases=[1, 4, 7], duration_h=0.5,
                  training_dt_s=60, cases_part1=[4], cases_part2=[4, 12, 13, 14])
    OUT.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(eu, study)
    fpf = OUT / "frozen_fingerprint.json"
    if fpf.exists():
        old = json.loads(fpf.read_text())
        if old != fp:
            changed = [k for k in fp["inputs"] if old["inputs"].get(k) != fp["inputs"][k]]
            raise SystemExit(f"Inputs changed since this study was started ({changed[:5]}). Use a new results folder.")
    else:
        write_json(fpf, fp)
    seeds = test_seeds(eu, study)
    write_json(OUT / "test_manifest.json", {"cases": {str(c): s for c, s in seeds.items()}})
    root = str(ROOT)
    models = OUT / "models"
    if not (models / "tier1_models.pkl").exists():
        t0 = time.time()
        tr_seeds = [(c, seed_for(study, "train", c, i)) for c in eu["training_cases"] for i in range(eu["train_per_case"])]
        va_seeds = [(c, seed_for(study, "val", c, i)) for c in eu["training_cases"] for i in range(eu["val_per_case"])]
        print(f"[training] estimator calibration on {len(tr_seeds[::3])} training episodes", flush=True)
        calibrate(tr_seeds[::3], root, args.workers, models, "opendss", study["estimator_current_margin_floor_pu"])
        print(f"[training] {len(tr_seeds)} train + {len(va_seeds)} validation Level 0 episodes at "
              f"{eu['training_dt_s']} s", flush=True)
        ctx = get_context("spawn")
        dt = eu["training_dt_s"]
        with ctx.Pool(args.workers) as pool:
            tr = pool.map(_l0_series, [(c, s, dt, root, 24, "opendss") for c, s in tr_seeds])
            va = pool.map(_l0_series, [(c, s, dt, root, 24, "opendss") for c, s in va_seeds])
        reg = train(tr, va, models, sha256(json.dumps(fp["test_seeds"], sort_keys=True).encode()).hexdigest())
        print(f"[training] done in {(time.time() - t0) / 60:.1f} min; model {reg['model_version']}", flush=True)
    identity = {"engine": "opendss", "settings": {"duration_h": eu["duration_h"]}}
    all_jobs = jobs(eu, seeds)
    opts = {"root": root, "engine": "opendss", "split": "test", "duration_h": eu["duration_h"],
            "models_dir": str(models)}
    t0 = time.time()
    run_jobs(all_jobs, OUT, args.workers, opts, identity=identity, label="EU test")
    print(f"[EU test] finished in {(time.time() - t0) / 60:.1f} min -> {OUT / 'runs.csv'}", flush=True)


if __name__ == "__main__":
    main()
