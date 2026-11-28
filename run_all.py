"""Run the baseline, extended comparisons, and report under one study identity."""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import json
from pathlib import Path

import pandas as pd

from lvtwin.runner import run_jobs, seed_for
from lvtwin.scenarios import load_config
from lvtwin.stats import power_analysis
from lvtwin.study_run import lock_directory, settings_for, study_identity, test_jobs, validate_rows, write_json

ROOT = Path(__file__).resolve().parent


def pilot_jobs(study, cases, levels):
    return [(lv, case, seed_for(study, "pilot", case, i), False)
            for case in cases for lv in levels for i in range(study["pilot"]["seeds_per_case"])]


def stage1(args, cfg, study, out, identity, manifest, *, pilot_only=False):
    engine = identity["engine"]
    settings = identity["settings"]
    count_file = out / "run_count.json"
    counts = {"n_test_part1": settings["n_test"], "n_test_final": settings["n_test"],
              "n_test_case15": settings["n_case15"]}
    pilot_table = None
    if args.mode == "full":
        jobs = pilot_jobs(study, [int(c) for c in manifest["cases"] if int(c) <= 11], ("L0", "L1"))
        opts = {"root": str(ROOT), "engine": engine, "split": "pilot"}
        data = run_jobs(jobs, out / "pilot", args.workers, opts, identity=identity, label="Part 1 pilot")
        pilot_table, _ = power_analysis(data, "L0", "L1", study["primary_metrics"], study["power"])
        pilot_table.to_csv(out / "pilot" / "power_analysis_part1.csv", index=False)
        counts["pilot_part1_max_estimate"] = int(pilot_table.n_needed.max())
    if count_file.exists():
        counts = dict(json.loads(count_file.read_text()), **counts)
    write_json(count_file, counts)
    if pilot_only:
        return
    opts = {"root": str(ROOT), "engine": engine, "split": "test", "duration_h": settings["duration_h"]}
    jobs = test_jobs(manifest, 1)
    run_jobs(jobs, out, args.workers, opts, identity=identity, label="Part 1 test",
             allowed_jobs=test_jobs(manifest, "all"))
    from lvtwin.report import part1_report
    part1_report(out, cfg, study, settings["n_test"], pilot_table)
    print(f"Part 1 report: {out / 'PART1_REPORT.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "quick", "full"], default="quick")
    parser.add_argument("--stage", default="all", choices=["1", "2", "3", "pilot", "all"])
    parser.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--engine", choices=["auto", "opendss", "numpy"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.stage == "pilot" and args.mode != "full":
        parser.error("Use --mode full for the pilot stage.")
    cfg, _, study = load_config(ROOT)
    out = (args.out or ROOT / "results" / args.mode).resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        with lock_directory(out):
            settings = settings_for(study, args.mode)
            identity, manifest, checksum = study_identity(out, ROOT, args.engine, args.mode, args.stage, study, settings)
            print(f"Study {args.mode} | {identity['engine']} | {len(test_jobs(manifest, 'all'))} planned test rows "
                  f"| test seeds {checksum[:12]}", flush=True)
            if args.stage in ("1", "pilot", "all"):
                stage1(args, cfg, study, out, identity, manifest, pilot_only=args.stage == "pilot")
            if args.stage in ("2", "pilot", "all"):
                from lvtwin.stage2 import stage2
                stage2(args, study, out, identity, manifest, checksum, pilot_only=args.stage == "pilot")
            if args.stage in ("3", "all"):
                if not (out / "runs.csv").exists():
                    raise RuntimeError("Complete stages 1 and 2 before reporting.")
                validate_rows(pd.read_csv(out / "runs.csv"), test_jobs(manifest, "all"), identity)
                from lvtwin.stage2 import validate_ai_evaluation
                validate_ai_evaluation(out, manifest)
                from lvtwin.final_report import final_report
                final_report(out, cfg, study, args.mode, identity)
                print(f"Final report: {out / 'REPORT.md'}", flush=True)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        parser.exit(1, f"Study error: {error}\n")


if __name__ == "__main__":
    main()
