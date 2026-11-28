"""Results parameters of objectives §9.1, computed identically for every level from the plant record."""
import numpy as np
import pandas as pd

from .controllers import ON, DEFERRED, SHED, TRANSFER, DEAD


def _segments(mask, merge_gap=60):
    """Contiguous True runs (start, end) in step indices, merging gaps shorter than merge_gap steps."""
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    segs = list(zip(idx[::2], idx[1::2]))
    out = []
    for s, e in segs:
        if out and s - out[-1][1] < merge_gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def compute(plant, events, cfg, extra=None):
    R, dt = plant.rec, plant.dt
    h = dt / 3600
    lim = cfg["limits"]
    I = np.c_[R["IA"], R["IB"], R["IC"]] / plant.i_rated
    imax = I.max(1)
    fault = R["I_fault"] > 0
    anydead = (plant.rec_status == DEAD).any(1) | (I.min(1) < 1e-3)
    valid = ~fault
    ok_unb = valid & ~anydead
    mean = I.mean(1)
    unb = np.where(mean > 0.1, np.abs(I - mean[:, None]).max(1) / np.maximum(mean, 1e-9) * 100, 0)
    unb_v = unb[ok_unb] if ok_unb.any() else np.zeros(1)
    m = {}
    m["unbalance_mean_pct"] = float(unb_v.mean())
    m["unbalance_p95_pct"] = float(np.percentile(unb_v, 95))
    m["VUF_mean_pct"] = float(R["VUF"][ok_unb].mean()) if ok_unb.any() else 0.0
    m["VUF_max_pct"] = float(R["VUF"][ok_unb].max()) if ok_unb.any() else 0.0
    m["I_N_mean_A"] = float(R["IN"][valid].mean())
    m["I_N_peak_A"] = float(R["IN"][valid].max())
    m["I_max_peak_pu"] = float(imax[valid].max())
    kpk = int(np.argmax(np.where(valid, imax, -1)))
    m["spare_capacity_at_peak_pct"] = float(np.mean(1 - I[kpk]) * 100)
    m["phase_peak_sorted_pu"] = "/".join(f"{x:.2f}" for x in sorted(I[valid].max(0), reverse=True))
    m["S_peak_kVA"] = float(R["S"][valid].max())
    m["loading_peak_pct"] = 100 * m["S_peak_kVA"] / cfg["transformer"]["kva"]
    over = valid & (imax > lim["phase_current_max_pu"])
    segs = _segments(over)
    m["overload_s"] = float(over.sum() * dt)
    m["overload_events"] = len(segs)
    m["overload_peak_pu"] = float(max(0.0, imax[valid].max() - 1.0))
    m["overload_pu_h"] = float(np.clip(imax[valid] - 1, 0, None).sum() * h)
    m["topoil_peak_C"] = float(R["theta_o"].max())
    m["hotspot_peak_C"] = float(R["theta_h"].max())
    m["ageing_h"] = float(plant.ageing_rate.sum() * h)
    # limit violations (union of hard-limit breaches, in seconds)
    served = plant.rec_served > 0
    vnode = plant.rec_vnode
    v_bad = (served & ((vnode < lim["v_min_pu"]) | (vnode > lim["v_max_pu"]))).any(1)
    long_over = np.zeros_like(over)
    for s, e in segs:
        if (e - s) * dt > lim["overload_max_duration_s"]:
            long_over[s + int(lim["overload_max_duration_s"] / dt):e] = True
    viol = {"hard_current": valid & (imax > lim["phase_current_hard_pu"]),
            "neutral": valid & (R["IN"] > lim["neutral_current_max_A"]),
            "hotspot": R["theta_h"] > lim["hotspot_max_C"],
            "voltage": v_bad, "long_overload": long_over & valid}
    for k_, v_ in viol.items():
        m[f"viol_{k_}_s"] = float(v_.sum() * dt)
    m["violations_s"] = float(np.any(np.vstack(list(viol.values())), axis=0).sum() * dt)
    m["v_out_of_limits_s"] = float(v_bad.sum() * dt)
    # losses and energy
    m["loss_tx_kWh"] = float(R["loss_tx"].sum() * h)
    m["loss_line_kWh"] = float(R["loss_line"].sum() * h)
    m["loss_neutral_kWh"] = float(R["loss_n"].sum() * h)
    m["loss_total_kWh"] = m["loss_tx_kWh"] + m["loss_line_kWh"]
    e_served = float(plant.rec_served.sum() * h + R["evt_kw"].sum() * h)
    e_dem = float(plant.scn["demand"].sum() * h + plant.scn["evt_kw"].sum() * h)
    p_in = float(R["P"].sum() * h)
    m["E_demand_kWh"], m["E_served_kWh"], m["E_in_kWh"] = e_dem, e_served, p_in
    m["loss_pct_delivered"] = 100 * m["loss_total_kWh"] / max(e_served, 1e-9)
    m["tx_efficiency_pct"] = 100 * (1 - m["loss_tx_kWh"] / max(p_in, 1e-9))
    m["loss_per_kWh_delivered_Wh"] = 1000 * m["loss_total_kWh"] / max(e_served, 1e-9)
    # consumers
    st = plant.rec_status
    dem = plant.scn["demand"]
    backlog_end = float(plant.backlog.sum())
    e_shed = float((dem * (st == SHED)).sum() * h)
    e_transfer = float((dem * (st == TRANSFER)).sum() * h)
    e_def = float((dem * (st == DEFERRED)).sum() * h)
    m["ENS_control_kWh"] = e_shed + e_transfer + backlog_end
    m["E_delayed_kWh"] = e_def
    m["E_backlog_end_kWh"] = backlog_end
    m["ENS_fault_kWh"] = float(plant.acc["fault_unserved"])
    m["service_cost"] = m["ENS_control_kWh"] + m["E_delayed_kWh"]
    ctrl_off = (st == SHED) | (st == DEFERRED) | (st == TRANSFER)
    n_int, dur = [], []
    per_node_cost = (dem * ((st == SHED) | (st == TRANSFER) | (st == DEFERRED))).sum(0) * h
    for j in range(plant.N):
        sg = _segments(ctrl_off[:, j], merge_gap=1)
        n_int.append(len(sg))
        dur.append(sum(e - s for s, e in sg) * dt / 60)
    m["interruptions_n"] = int(sum(n_int))
    m["interruption_min"] = float(sum(dur))
    m["interrupted_consumers"] = int(sum(1 for x in n_int if x))
    m["max_interruption_min_one_consumer"] = float(max(dur))
    tot = per_node_cost.sum()
    m["fairness_top3_share"] = float(np.sort(per_node_cost)[-3:].sum() / tot) if tot > 1e-6 else np.nan
    crit = np.array([n["priority"] == "critical" for n in plant.nodes])
    m["critical_min_lost_control"] = float(((st[:, crit] == SHED) | (st[:, crit] == DEFERRED) | (st[:, crit] == TRANSFER)).sum() * dt / 60)
    m["critical_min_lost_fault"] = float((st[:, crit] == DEAD).sum() * dt / 60)
    m["critical_min_lost"] = m["critical_min_lost_control"] + m["critical_min_lost_fault"]
    m["phase_change_interruption_s"] = float((st == TRANSFER).sum() * dt)
    # control behaviour
    ev = pd.DataFrame(events) if events else pd.DataFrame(columns=["t_s", "node", "action", "executed"])
    exe = ev[ev.get("executed", True) == True] if len(ev) else ev
    m["n_defer"] = int((exe.action == "defer").sum()) if len(exe) else 0
    m["n_shed"] = int((exe.action == "shed").sum()) if len(exe) else 0
    m["n_restore"] = int((exe.action == "restore").sum()) if len(exe) else 0
    m["n_load_actions"] = m["n_defer"] + m["n_shed"] + m["n_restore"]
    mv = exe[exe.action == "move"] if len(exe) else exe
    m["n_phase_changes"] = int(len(mv))
    mx = 0
    if len(mv):
        for nd in mv.node.unique():
            ts_ = np.sort(mv[mv.node == nd].t_s.values)
            mx = max(mx, max(int(((ts_ >= a) & (ts_ < a + 3600)).sum()) for a in ts_))
    m["max_phase_changes_node_h"] = mx
    rest = []
    act_t = np.sort(exe[exe.action.isin(["defer", "shed", "move"])].t_s.values.astype(float)) if len(exe) else np.array([])
    if segs and len(act_t):
        t_on = segs[0][0] * dt
        cand = act_t[act_t >= t_on - 1800]
        m["response_s"] = float(cand[0] - t_on) if len(cand) else np.nan   # negative = acted before the overload began
    else:
        m["response_s"] = np.nan
    for s, e in segs:
        after = ~ctrl_off[e:].any(1)
        if ctrl_off[e - 1].any() and after.any():
            rest.append(int(np.argmax(after)) * dt)
    m["restoration_s"] = float(np.mean(rest)) if rest else np.nan
    m["protection_events"] = len(plant.protection_log)
    m["unsafe_fault_actions"] = int(plant.unsafe_fault_actions)
    m["within_limits"] = int(m["violations_s"] == 0)
    if extra:
        m.update(extra)
    return m


def minute_timeseries(plant):
    """1-minute means (and maxima for phase currents) for plots and the stored dataset."""
    R = plant.rec
    n = len(R["IA"])
    per = max(1, int(60 / plant.dt))
    k = n // per
    def mean(x): return x[:k * per].reshape(k, per).mean(1)
    def mx(x): return x[:k * per].reshape(k, per).max(1)
    df = pd.DataFrame({"t_min": np.arange(k) * per * plant.dt / 60})
    for p, c in zip("ABC", ("IA", "IB", "IC")):
        df[f"I_{p}_pu"] = mean(R[c]) / plant.i_rated
        df[f"I_{p}_max_pu"] = mx(R[c]) / plant.i_rated
    df["I_N_A"] = mean(R["IN"])
    df["S_kVA"] = mean(R["S"])
    df["P_kW"] = mean(R["P"])
    df["loss_kW"] = mean(R["loss_tx"] + R["loss_line"])
    df["loss_neutral_kW"] = mean(R["loss_n"])
    df["VUF_pct"] = mean(R["VUF"])
    df["V_min_pu"] = R["vmin"][:k * per].reshape(k, per).min(1)
    df["theta_oil_C"] = mean(R["theta_o"])
    df["theta_hs_C"] = mean(R["theta_h"])
    st = plant.rec_status[:k * per]
    df["n_off_control"] = mean(((st == SHED) | (st == DEFERRED) | (st == TRANSFER)).sum(1).astype(float))
    df["P_demand_kW"] = mean(plant.scn["demand"].sum(1) + plant.scn["evt_kw"].sum(1))
    df["P_served_kW"] = mean(plant.rec_served.sum(1).astype(float) + R["evt_kw"])
    for p in range(3):
        df[f"nodes_on_{'ABC'[p]}"] = mean((plant.rec_phase[:k * per] == p).sum(1).astype(float))
    return df
