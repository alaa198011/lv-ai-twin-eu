"""Final check: confirms that every planned run finished and every expected output exists.

    python check_results.py full        # checks results/final_study
    python check_results.py quick       # checks results/quick_check
    python check_results.py full --out D:\\my_results\\final_study

Prints PASS or FAIL for each item and writes CHECK_RESULTS.txt into the output folder.
Exit code 0 means everything passed.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from lvtwin.runner import P1_LEVELS, P2_LEVELS  # noqa: E402
from lvtwin.scenarios import load_config  # noqa: E402
from lvtwin.study_run import STAT_LIMITS, planned_manifest, settings_for, test_jobs  # noqa: E402

DEFAULT_OUT = {"quick": ROOT / "results" / "quick_check", "full": ROOT / "results" / "final_study",
               "smoke": ROOT / "results" / "smoke"}
GATE_LEVELS = ("L2R", "L2", "L2U", "L2C")
OUTPUTS = ["PART1_REPORT.md", "REPORT.md", "runs.csv", "results_test_runs.csv", "study_manifest.json",
           "test_manifest.json", "test_manifest.sha256", "run_count.json", "ai_eval_forecast.csv",
           "ai_eval_overload.csv", "gate_decisions_summary.csv", "estimator_margin_coverage.csv",
           "service_guardrails.csv", "switching_checks.csv", "execution_safety.csv", "case15_paired_safety.json",
           "central_equivalence.json", "models/training_manifest.json", "models/estimator_calibration.json",
           "models/model_registry.json", "figures/all_levels_by_case.png"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["quick", "full", "smoke"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = (args.out or DEFAULT_OUT[args.mode]).resolve()
    results = []

    def check(name, ok, detail=""):
        results.append((bool(ok), name, detail))

    _, _, study = load_config(ROOT)
    settings = settings_for(study, args.mode)
    manifest = planned_manifest(study, settings)
    jobs = test_jobs(manifest, "all")
    expected = {(lv, c, s) for lv, c, s, _ in jobs}

    check("Output folder exists", out.is_dir(), str(out))
    check("No run is still active (no lock folder)", not (out / ".study-active").exists(),
          "a run is active or was force-stopped; run run_study.py again")
    for name in OUTPUTS:
        check(f"File present: {name}", (out / name).is_file())
    errors = sorted(out.rglob("*_errors.json")) if out.is_dir() else []
    check("No failed-run files (*_errors.json)", not errors, ", ".join(str(e.relative_to(out)) for e in errors))

    if (out / "study_manifest.json").is_file():
        ident = json.loads((out / "study_manifest.json").read_text(encoding="utf-8"))
        check("Study mode matches", ident.get("mode") == args.mode, f"manifest mode {ident.get('mode')}")
        check("Solver is OpenDSS", ident.get("engine") == "opendss" or args.mode != "full", ident.get("engine"))
    if (out / "test_manifest.json").is_file():
        frozen = json.loads((out / "test_manifest.json").read_text(encoding="utf-8"))
        check("Frozen test seeds match the configuration", frozen == manifest)
    check("Decision limits are set (not pending)",
          all(study["decision_limits"].get(k) is not None for k in STAT_LIMITS),
          json.dumps(study["decision_limits"]))
    if (out / "models" / "estimator_calibration.json").is_file():
        calib = json.loads((out / "models" / "estimator_calibration.json").read_text(encoding="utf-8"))
        floor = study["estimator_current_margin_floor_pu"]
        check("Gate current margin uses the fixed floor",
              calib.get("configured_margin_floor_I_pu") == floor and calib.get("margin_I_pu", -1) >= floor,
              f"floor {floor}, calibration {calib.get('configured_margin_floor_I_pu')}")
    if (out / "test_manifest.json").is_file() and args.mode == "full":
        check("Case 15 has its own larger seed set",
              len(manifest["cases"].get("15", [])) == study["final_case15_seeds"])

    if (out / "runs.csv").is_file():
        df = pd.read_csv(out / "runs.csv")
        keys = list(zip(df.level, df.case, df.seed))
        missing, extra = expected - set(keys), set(keys) - expected
        dup = len(keys) - len(set(keys))
        check(f"All {len(expected)} planned test runs finished", not missing, f"{len(missing)} missing")
        check("No unexpected or duplicate runs", not extra and not dup, f"{len(extra)} unexpected, {dup} duplicate")
        for lv in P1_LEVELS + P2_LEVELS:
            n_plan = sum(1 for j in expected if j[0] == lv)
            n_have = int((df.level == lv).sum())
            check(f"  {lv}: {n_have}/{n_plan} runs", n_have == n_plan)
        ai = df[df.level.isin(["L2", "L2U", "L2C"])]
        check("Every AI-labelled run had a trained model", ai.empty or ai.ai_available.eq(1).all())
        logs_missing = [(lv, c, s) for lv, c, s in expected if lv in GATE_LEVELS and
                        not (out / "logs" / lv / f"c{c:02d}_s{s}.json").is_file()]
        check("Per-decision gate logs exist for every Level 2 family run", not logs_missing,
              f"{len(logs_missing)} missing")
    if (out / "ai_eval_overload.csv").is_file():
        ov = pd.read_csv(out / "ai_eval_overload.csv")
        check("Overload evaluation has event and lead-time columns",
              {"events", "detected", "lead_sum_min", "lead_n"} <= set(ov.columns))
    if (out / "pilot").is_dir() and args.mode == "full":
        for name in ("power_analysis_part1.csv", "power_analysis_part2.csv"):
            check(f"Pilot file present: pilot/{name}", (out / "pilot" / name).is_file())
    if (out / "REPORT.md").is_file() and (out / "runs.csv").is_file():
        check("REPORT.md is newer than runs.csv",
              (out / "REPORT.md").stat().st_mtime >= (out / "runs.csv").stat().st_mtime - 1)

    passed = all(ok for ok, _, _ in results)
    lines = [f"Final check of {out} ({args.mode} mode)", ""]
    lines += [f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else "")
              for ok, name, detail in results]
    lines += ["", "RESULT: ALL CHECKS PASSED" if passed else
              "RESULT: SOME CHECKS FAILED. Run `python run_study.py " + args.mode + "` again to resume, then re-check."]
    text = "\n".join(lines)
    print(text)
    if out.is_dir():
        (out / "CHECK_RESULTS.txt").write_text(text + "\n", encoding="utf-8")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
