"""Shared helpers for both power-flow engines (OpenDSS and the numpy fallback)."""
import numpy as np

A = np.exp(2j * np.pi / 3)


def vuf_pct(v_pn):
    """Voltage unbalance factor (%) = |V2|/|V1| from three complex phase-to-neutral voltages (uses line-line)."""
    va, vb, vc = v_pn
    vab, vbc, vca = va - vb, vb - vc, vc - va
    v1 = (vab + A * vbc + A * A * vca) / 3
    v2 = (vab + A * A * vbc + A * vca) / 3
    return 100 * abs(v2) / max(abs(v1), 1e-9)


def load_table(cfg, nodes):
    """Fixed ordering of electrical load slots. Every 3ph-supplied node has one slot per phase so that a
    phase change (Part 2) never changes topology; Part 1 simply never uses the extra slots.
    Returns list of (key, bus, phase) with key = (node_index, phase) or ('evt', phase)."""
    slots = []
    for j, n in enumerate(nodes):
        phs = [0, 1, 2] if n["supply"] == "3ph" else [n["home_phase"]]
        for p in phs:
            slots.append(((j, p), n["bus"], p))
    for p in range(3):
        slots.append((("evt", p), "b3", p))   # large uncontrollable step loads (case 7)
    return slots


def pack(eng, i_head, p_in_kw, q_in_kvar, tx_loss_kw, line_loss_kw, n_loss_kw, vpn, vb3, vn_end, i_fault):
    return {
        "I": np.abs(i_head[:3]), "I_N": abs(i_head[3]),
        "P_in_kW": p_in_kw, "Q_in_kvar": q_in_kvar, "S_in_kVA": abs(p_in_kw + 1j * q_in_kvar),
        "loss_tx_kW": tx_loss_kw, "loss_line_kW": line_loss_kw, "loss_neutral_kW": n_loss_kw,
        "V_pu": vpn,                       # [bus b1..b3, phase A..C] phase-to-neutral, pu
        "VUF_pct": vuf_pct(vb3) if vb3 is not None and np.all(np.abs(vb3) > 1) else 0.0,
        "V_neutral_end_V": vn_end, "I_fault_A": i_fault,
    }


def dead_result(eng):
    return pack(eng, np.zeros(4, complex), 0.0, 0.0, 0.0, 0.0, 0.0, np.zeros((3, 3)), None, 0.0, 0.0)
