"""Step 1 of the European LV study: check this package's way of modelling a feeder against the published
IEEE European LV Test Feeder, by running the same loads through both.

    python crosscheck_eu.py            # about 2-4 min, writes results/eu_crosscheck/

Models compared (all solved with OpenDSS, every minute of the published day, same 55 load profiles):
  REF  the published OpenDSS model, compiled from network/european_lv/Master.dss as released
       (Kron-reduced 3-wire lines, solidly earthed neutral, published load settings).
  P0   this package's explicit-neutral rebuild of the same feeder, with the published load settings and the
       neutral earthed only at the transformer. Should agree with REF to rounding: checks the rebuild itself.
  P1L  the rebuild with this package's load convention only (constant power down to 0.7 pu, 240 V base),
       neutral still earthed only at the transformer.
  P1   the same rebuild with this package's own conventions, as used in the control study's network
       (constant-power loads down to 0.7 pu, 240 V load base, 0.01 ohm transformer earth, 10 ohm re-earthing
       at every customer connection). Differences to REF show the effect of those conventions.
Independent solver (3 published snapshots, minutes 1, 566 and 1440):
  PP   pandapower's own copy of the feeder (pandapower.networks.ieee_european_lv_asymmetric), re-solved with
       pandapower's 3-phase power flow (if pandapower is installed). Compared with REF and with P1.
"""
import json
import sys
from pathlib import Path

import numpy as np
import opendssdirect as dss
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from lvtwin.eu_network import NET_DIR, VoltageReader, dss_commands, load_profiles, read_network  # noqa: E402

OUT = ROOT / "results" / "eu_crosscheck"


def run_cmds(cmds):
    for c in cmds:
        dss.Text.Command(c)
        err = dss.Error.Description()
        if err:
            raise RuntimeError(f"{c[:120]}: {err}")


class Model:
    def __init__(self, kind, net, **kw):
        self.kind, self.net = kind, net
        loads = net["loads"]
        if kind == "REF":
            dss.Text.Command(f"compile [{NET_DIR / 'Master.dss'}]")
            run_cmds(["set mode=snapshot", "set controlmode=off", "set maxiterations=100"])
            self.load_names = [l["name"] for l in loads]
        else:
            slots = [(l["name"], l["bus"], l["phase"]) for l in loads]
            run_cmds(dss_commands(net, load_slots=slots, **kw))
            self.load_names = [l["name"] for l in loads]
        names = [n.lower() for n in dss.Circuit.AllNodeNames()]
        idx = {n: i for i, n in enumerate(names)}
        self.v_idx = np.array([idx[f"{l['bus']}.{l['phase'] + 1}"] for l in loads])
        self.n_idx = None if kind == "REF" else np.array([idx[f"{l['bus']}.4"] for l in loads])
        self.head_n = None if kind == "REF" else idx["1.4"]
        if kind != "REF":
            self.reader = VoltageReader(dss, net, ["1"])

    def solve(self, kw):
        for name, p in zip(self.load_names, kw):
            dss.Loads.Name(name)
            dss.Loads.kW(float(p))
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            raise RuntimeError(f"{self.kind} did not converge")
        v = np.array(dss.Circuit.AllBusVolts())
        v = v[0::2] + 1j * v[1::2]
        vl = v[self.v_idx] - (0 if self.n_idx is None else v[self.n_idx])
        dss.Circuit.SetActiveElement("Line.LINE1")
        c = np.array(dss.CktElement.Currents())
        c = c[0::2] + 1j * c[1::2]
        if self.kind == "REF":
            ih = c[:3]
            i_n = abs(ih.sum())                       # Kron model: return current = phasor sum
        else:
            ih = c[:3]
            i_n = abs(c[3])                           # explicit neutral conductor
        i_ret = abs(c[:3].sum())                      # total return current (neutral conductor + earth)
        loss = dss.Circuit.Losses()[0] / 1000
        if self.kind == "REF":
            i_ret = i_n
        return {"V": np.abs(vl), "I": np.abs(ih), "I_N": i_n, "I_return": i_ret, "loss_kW": loss,
                "P_kW": -dss.Circuit.TotalPower()[0]}


def day_run(model, prof):
    rows = []
    for m in range(prof.shape[1]):
        rows.append(model.solve(prof[:, m]))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def compare(a, b, la, lb):
    dv = np.abs(a["V"] - b["V"])
    di = np.abs(a["I"] - b["I"])
    dn = np.abs(a["I_N"] - b["I_N"])
    return {"pair": f"{la} vs {lb}",
            "V_maxdiff_V": float(dv.max()), "V_meandiff_V": float(dv.mean()),
            "V_maxdiff_pct": float((dv / b["V"]).max() * 100),
            "I_phase_maxdiff_A": float(di.max()), "I_phase_maxdiff_pct_of_peak": float(di.max() / b["I"].max() * 100),
            "I_N_maxdiff_A": float(dn.max()), "I_N_meandiff_A": float(dn.mean()),
            "loss_day_kWh_" + la: float(a["loss_kW"].sum() / 60), "loss_day_kWh_" + lb: float(b["loss_kW"].sum() / 60),
            "Vmin_" + la: float(a["V"].min()), "Vmin_" + lb: float(b["V"].min()),
            "Vmax_" + la: float(a["V"].max()), "Vmax_" + lb: float(b["V"].max())}


def pandapower_check(net, models):
    try:
        import pandapower as pp
        import pandapower.networks as pn
    except ImportError:
        return [{"note": "pandapower not installed: independent-solver check skipped"}]
    rows = []
    loads = net["loads"]
    for scen, minute in (("off_peak_1", 1), ("on_peak_566", 566), ("off_peak_1440", 1440)):
        pnet = pn.ieee_european_lv_asymmetric(scen)
        stored = pnet.res_bus_3ph.copy()
        pp.runpp_3ph(pnet)
        bus_of = dict(zip(pnet.bus.name.astype(str), pnet.bus.index))
        al = pnet.asymmetric_load.set_index("name")
        kw = np.array([1000 * al.loc[l["name"].upper(), f"p_{'abc'[l['phase']]}_mw"] for l in loads])
        vbase = 416 / np.sqrt(3)
        v_pp = np.array([pnet.res_bus_3ph.loc[bus_of[l["bus"]], f"vm_{'abc'[l['phase']]}_pu"] * vbase for l in loads])
        v_stored = np.array([stored.loc[bus_of[l["bus"]], f"vm_{'abc'[l['phase']]}_pu"] * vbase for l in loads])
        tr = pnet.res_trafo_3ph.iloc[0]
        i_pp = np.array([tr[f"i_{p}_lv_ka"] * 1000 for p in "abc"])
        row = {"snapshot": scen, "minute": minute, "load_kW_pp": float(kw.sum()),
               "pp_rerun_vs_stored_maxdiff_V": float(np.abs(v_pp - v_stored).max())}
        for name, mdl in models.items():
            r = mdl.solve(kw)
            row[f"{name}_vs_PP_V_maxdiff_V"] = float(np.abs(r["V"] - v_pp).max())
            row[f"{name}_vs_PP_V_meandiff_V"] = float(np.abs(r["V"] - v_pp).mean())
            row[f"{name}_vs_PP_I_maxdiff_A"] = float(np.abs(r["I"] - i_pp).max())
        rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    net = read_network()
    prof = load_profiles(net)                                     # 55 x 1440 kW, published assignment
    tx = net["transformer"]
    src = net["source"]
    common = dict(kva=tx["kva"], pct_r=0.4, pct_x=tx["xhl"], kv_lv=tx["kvs"][1], src_pu=src["pu"],
                  isc3=src["isc3"], isc1=src["isc1"])
    variants = {
        "P0": dict(common, neutral_ground_ohm=1e-4, reearth_ohm=0, load_kv=0.23,
                   load_model={"pf": 0.95, "vminpu": 0.95, "vmaxpu": 1.05}),
        "P1L": dict(common, neutral_ground_ohm=1e-4, reearth_ohm=0, load_kv=round(tx["kvs"][1] / np.sqrt(3), 4),
                    load_model={"pf": 0.95, "vminpu": 0.7, "vmaxpu": 1.3}),
        "P1": dict(common, neutral_ground_ohm=0.01, reearth_ohm=10.0, load_kv=round(tx["kvs"][1] / np.sqrt(3), 4),
                   load_model={"pf": 0.95, "vminpu": 0.7, "vmaxpu": 1.3}),
    }
    res = {}
    print("REF: published model, 1440 minutes ...", flush=True)
    res["REF"] = day_run(Model("REF", net), prof)
    for k, v in variants.items():
        print(f"{k}: explicit-neutral rebuild, 1440 minutes ...", flush=True)
        res[k] = day_run(Model(k, net, **v), prof)
    table = [compare(res["P0"], res["REF"], "P0", "REF"), compare(res["P1L"], res["REF"], "P1L", "REF"),
             compare(res["P1"], res["REF"], "P1", "REF"), compare(res["P1"], res["P1L"], "P1", "P1L")]
    pd.DataFrame(table).to_csv(OUT / "crosscheck_day.csv", index=False)
    # peak-minute detail
    m = int(np.argmax(prof.sum(0)))
    peak = {k: {"minute": m + 1, "I_A": r["I"][m].round(2).tolist(), "I_N_A": round(float(r["I_N"][m]), 2),
                "I_return_A": round(float(r["I_return"][m]), 2), "Vmin_V": round(float(r["V"][m].min()), 2), "Vmax_V": round(float(r["V"][m].max()), 2),
                "P_kW": round(float(r["P_kW"][m]), 2)} for k, r in res.items()}
    print("pandapower snapshots ...", flush=True)
    pp_rows = []
    for name in ("REF", "P1L", "P1"):
        mdl = Model(name, net, **({} if name == "REF" else variants[name]))
        for row in pandapower_check(net, {name: mdl}):
            pp_rows.append(row)
    pp_df = pd.DataFrame(pp_rows)
    if "snapshot" in pp_df:
        pp_df = pp_df.groupby(["snapshot", "minute"], sort=False).first().reset_index()
    pp_df.to_csv(OUT / "crosscheck_pandapower.csv", index=False)
    summary = {"day": table, "peak_minute": peak, "pandapower": pp_df.to_dict("records"),
               "settings": {k: {kk: vv for kk, vv in v.items()} for k, v in variants.items()}}
    (OUT / "crosscheck_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
