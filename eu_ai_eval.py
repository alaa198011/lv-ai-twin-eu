"""Offline check of the Level 2 AI forecaster and overload detector on this feeder (same method as the main
study's stage 2): Level 0 runs of the test seeds of the Part 1 cases at the training step, then ai.evaluate.

    python eu_ai_eval.py      # after run_eu_study.py; writes results/eu_study/ai_eval_*.csv
"""
import json
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "eu_study"


def main():
    from lvtwin.ai import evaluate
    from lvtwin.stage2 import _l0_series
    eu = yaml.safe_load((ROOT / "config" / "eu_study.yaml").read_text())
    man = json.loads((OUT / "test_manifest.json").read_text())["cases"]
    eps = [(int(c), s, eu["training_dt_s"], str(ROOT), 24, "opendss") for c, ss in man.items()
           if int(c) in eu["cases_part1"] for s in ss]
    with get_context("spawn").Pool(4) as pool:
        series = pool.map(_l0_series, eps)
    fc, ev = evaluate(series, OUT / "models")
    fc.to_csv(OUT / "ai_eval_forecast.csv", index=False)
    ev.to_csv(OUT / "ai_eval_overload.csv", index=False)
    s = fc.groupby("horizon_min")[["WAPE_AI", "WAPE_persistence", "WAPE_movavg", "peak_err_AI", "peak_err_persistence"]].mean()
    e = ev.groupby("detector")[["tp", "fp", "fn", "events", "detected", "lead_sum_min", "lead_n"]].sum()
    e["precision"] = e.tp / (e.tp + e.fp)
    e["recall"] = e.tp / (e.tp + e.fn)
    e["mean_lead_min"] = e.lead_sum_min / e.lead_n.clip(lower=1)
    text = "Forecast (mean over episodes):\n" + s.round(4).to_string() + "\n\nOverload detection:\n" + e.round(3).to_string()
    (OUT / "ai_eval_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
