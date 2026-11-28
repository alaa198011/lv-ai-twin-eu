"""Tier 1 AI models and their non-AI benchmarks (objectives P2.4).

4a  load forecasting: per-phase natural loading 5/15/30 min ahead.  AI: ridge regression or gradient-boosted
    trees (chosen on the validation set).  Benchmarks: persistence and 15-min moving average.
4b  overload prediction: P(phase > 1.0 pu within the next 15 min).  AI: logistic regression or gradient-boosted
    classifier (chosen on validation; decision threshold set on validation for recall >= 0.9).
    Benchmark: fixed-threshold detection (the phase is above 1.0 pu now), as in Level 1.
4c  phase-assignment support lives in level2.py (constrained optimiser using these forecasts; benchmark = rule).

Training data: Level 0 runs on TRAINING seeds only (10 s step), with the Part 2 CT noise and bias applied.
Natural loading = measured phase current with control actions added back (equal to the measurement at Level 0).
"""
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

HORIZONS = (5, 15, 30)
LAGS = (1, 2, 6, 16, 31, 61)


def features(H, hour, amb):
    """H: (minutes, 3) history of 1-min natural loading (pu), last row = now. Returns (3, F)."""
    n = len(H)
    rows = []
    for p in range(3):
        x = H[:, p]
        lag = [x[max(0, n - L)] for L in LAGS]
        others = np.delete(H[-1], p)
        rows.append(lag + [x[-15:].mean(), x[-1] - x[max(0, n - 16)], np.sin(2 * np.pi * hour / 24),
                           np.cos(2 * np.pi * hour / 24), amb, others.mean(), H[-1].max()])
    return np.array(rows)


N_FEAT = len(LAGS) + 7


def minute_series(I_meas, dt):
    per = int(60 / dt)
    k = len(I_meas) // per
    X = I_meas[:k * per].reshape(k, per, 3)
    return X.mean(1), X.max(1)


def dataset_from_series(mean_m, max_m, amb_m, start=61):
    """Rows for every minute from `start` to the end-30 for all three phases."""
    X, Y, L, meta = [], [], [], []
    k = len(mean_m)
    for m in range(start, k - max(HORIZONS)):
        f = features(mean_m[:m + 1], (m % 1440) / 60, amb_m[m])
        X.append(f)
        Y.append(np.stack([mean_m[m + h] for h in HORIZONS], axis=1))
        L.append(max_m[m + 1:m + 16].max(0) > 1.0)
        meta.append(m)
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    L = np.concatenate(L)
    mins = np.repeat(meta, 3)
    ph = np.tile(np.arange(3), len(meta))
    return X, Y, L.astype(int), mins, ph


def wape(y, f):
    return 100 * np.abs(y - f).sum() / max(np.abs(y).sum(), 1e-9)


class Tier1Models:
    """What runs on the Raspberry Pi: small pickled scikit-learn models + benchmark functions."""

    def __init__(self, bundle):
        self.b = bundle
        self.reg = bundle["regressors"]
        self.clf = bundle["classifier"]
        self.thr = bundle["threshold"]
        self.infer_times = []

    @classmethod
    def load(cls, models_dir):
        with open(Path(models_dir) / "tier1_models.pkl", "rb") as fh:
            return cls(pickle.load(fh))

    def predict(self, H, hour, amb):
        t0 = time.perf_counter()
        X = features(H, hour, amb)
        fc = {h: self.reg[h].predict(X) for h in HORIZONS}
        pr = self.clf.predict_proba(X)[:, 1]
        self.infer_times.append(time.perf_counter() - t0)
        return fc, pr


def _fit_models(Xtr, Ytr, Ltr, Xva, Yva, Lva):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sel = {}
    regs = {}
    for i, h in enumerate(HORIZONS):
        cands = {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                 "gbt": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)}
        scores = {}
        for name, m in cands.items():
            m.fit(Xtr, Ytr[:, i])
            scores[name] = wape(Yva[:, i], m.predict(Xva))
        best = min(scores, key=scores.get)
        regs[h] = cands[best]
        sel[f"forecast_{h}min"] = {"chosen": best, "val_WAPE": scores}
    cands = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
             "gbt": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)}
    aps = {}
    for name, m in cands.items():
        m.fit(Xtr, Ltr)
        aps[name] = float(average_precision_score(Lva, m.predict_proba(Xva)[:, 1])) if Lva.any() else 0.0
    best = max(aps, key=aps.get)
    clf = cands[best]
    pv = clf.predict_proba(Xva)[:, 1]
    thr = 0.5
    if Lva.any():
        grid = np.linspace(0.02, 0.9, 89)
        rec = np.array([(pv[Lva == 1] >= g).mean() for g in grid])
        ok = grid[rec >= 0.9]
        thr = float(ok.max()) if len(ok) else 0.5      # highest threshold that still gives recall >= 0.9 on validation
    sel["overload_classifier"] = {"chosen": best, "val_average_precision": aps, "threshold": thr}
    return regs, clf, thr, sel


ALARM_LOOKBACK_MIN = 30


def event_metrics(prob_alarm, label_now_over, minutes, merge=5, lookback=ALARM_LOOKBACK_MIN):
    """Match onset to an alarm after the preceding merged overload has ended."""
    over = np.asarray(label_now_over, dtype=bool)
    minutes = np.asarray(minutes, dtype=int)
    alarms = np.asarray(prob_alarm, dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[0, over.astype(int), 0]))
    events = []
    for start, end in zip(edges[::2], edges[1::2]):
        if events and start - events[-1][1] < merge:
            events[-1] = (events[-1][0], end)
        else:
            events.append((start, end))
    if not len(minutes):
        return 0, 0, []
    alarm_minutes = minutes[alarms]
    count, previous_end, leads = 0, 0, []
    for start, end in events:
        if start >= minutes[0] + lookback and start <= minutes[-1]:
            count += 1
            first_eligible = max(start - lookback, previous_end)
            index = np.searchsorted(alarm_minutes, first_eligible)
            if index < len(alarm_minutes) and alarm_minutes[index] <= start:
                leads.append(int(start - alarm_minutes[index]))
        previous_end = end
    return count, len(leads), leads


def train(train_runs, val_runs, out_dir, manifest_hash):
    """train_runs/val_runs: lists of dicts with I_meas (n,3), amb (n,), dt, case, seed."""
    def build(runs):
        parts = []
        for r in runs:
            mean_m, max_m = minute_series(r["I_meas"], r["dt"])
            amb_m = r["amb"][::int(60 / r["dt"])][:len(mean_m)]
            parts.append(dataset_from_series(mean_m, max_m, amb_m))
        return [np.concatenate([p[i] for p in parts]) for i in range(3)]
    Xtr, Ytr, Ltr = build(train_runs)
    Xva, Yva, Lva = build(val_runs)
    regs, clf, thr, sel = _fit_models(Xtr, Ytr, Ltr, Xva, Yva, Lva)
    bundle = {"regressors": regs, "classifier": clf, "threshold": thr, "selection": sel,
              "features": [f"lag{L}" for L in LAGS] + ["mean15", "slope15", "sin_h", "cos_h", "ambient", "others_mean", "max_now"],
              "trained_on": {"n_train_runs": len(train_runs), "n_val_runs": len(val_runs),
                             "train_seeds": sorted({(int(r["case"]), int(r["seed"])) for r in train_runs}),
                             "test_manifest_sha256": manifest_hash, "n_rows": int(len(Xtr))}}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps(bundle)
    (out_dir / "tier1_models.pkl").write_bytes(blob)
    m = Tier1Models(bundle)
    H = np.full((61, 3), 0.7)
    for _ in range(200):
        m.predict(H, 18.0, 20.0)
    reg_bytes = {h: len(pickle.dumps(regs[h])) for h in HORIZONS}
    registry = {"model_version": hashlib.sha256(blob).hexdigest()[:12], "dataset_version": manifest_hash[:12],
                "selection": sel, "model_size_bytes": {"total": len(blob), **{f"forecast_{h}": b for h, b in reg_bytes.items()},
                                                       "classifier": len(pickle.dumps(clf))},
                "inference_ms_per_call_this_machine": {"mean": 1000 * float(np.mean(m.infer_times)),
                                                       "p99": 1000 * float(np.percentile(m.infer_times, 99))},
                "inputs": bundle["features"], "outputs": [f"natural loading +{h} min (pu)" for h in HORIZONS] + ["P(overload in 15 min)"],
                "fallback": "Level 1 rules if the models or the Tier 1 estimator are unavailable", "trained_on": bundle["trained_on"]}
    (out_dir / "model_registry.json").write_text(json.dumps(registry, indent=1, default=str))
    return registry


def evaluate(test_runs, models_dir):
    """Offline evaluation of 4a and 4b against their non-AI benchmarks on held-out test scenarios."""
    m = Tier1Models.load(models_dir)
    rows, ev_rows = [], []
    for r in test_runs:
        mean_m, max_m = minute_series(r["I_meas"], r["dt"])
        amb_m = r["amb"][::int(60 / r["dt"])][:len(mean_m)]
        X, Y, L, mins, ph = dataset_from_series(mean_m, max_m, amb_m)
        for i, h in enumerate(HORIZONS):
            y = Y[:, i]
            f_ai = m.reg[h].predict(X)
            f_p = X[:, 0]                                   # persistence: last 1-min value
            f_ma = X[:, len(LAGS)]                          # 15-min moving average
            peak = y.max()
            rows.append({"case": r["case"], "seed": r["seed"], "horizon_min": h,
                         "WAPE_AI": wape(y, f_ai), "WAPE_persistence": wape(y, f_p), "WAPE_movavg": wape(y, f_ma),
                         "MAE_AI": np.abs(y - f_ai).mean(), "MAE_persistence": np.abs(y - f_p).mean(),
                         "RMSE_AI": np.sqrt(((y - f_ai) ** 2).mean()), "RMSE_persistence": np.sqrt(((y - f_p) ** 2).mean()),
                         "peak_err_AI": abs(f_ai[np.argmax(y)] - peak), "peak_err_persistence": abs(f_p[np.argmax(y)] - peak)})
        pr = m.clf.predict_proba(X)[:, 1]
        alarm_ai = pr >= m.thr
        alarm_th = X[:, 0] > 1.0                            # fixed-threshold detection (as Level 1)
        for name, al in (("AI", alarm_ai), ("threshold", alarm_th)):
            tp = int((al & (L == 1)).sum()); fp = int((al & (L == 0)).sum())
            fn = int((~al & (L == 1)).sum()); tn = int((~al & (L == 0)).sum())
            n_ev, det, leads = 0, 0, []
            for p in range(3):
                sel = ph == p
                a, b, c = event_metrics(al[sel], max_m[:, p] > 1.0, mins[sel])
                n_ev += a; det += b; leads += c
            ev_rows.append({"case": r["case"], "seed": r["seed"], "detector": name, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                            "events": n_ev, "detected": det, "lead_sum_min": float(np.sum(leads)), "lead_n": len(leads)})
    return pd.DataFrame(rows), pd.DataFrame(ev_rows)
