"""Digital twin: from a schedule (EV charging, battery) to net withdrawals, voltages, line loadings, cost."""
import numpy as np

from .grid import Feeder
from .profiles import Scenario


def net_withdrawal(sc: Scenario, ev_kw: np.ndarray, batt_kw: np.ndarray):
    """ev_kw (K, 24) charging power per EV; batt_kw (24,) positive = charging. Returns p, q (N, 24) in kW / kvar."""
    p = sc.base_kw - sc.pv_kw
    for k, bus in enumerate(sc.ev_bus):
        p[bus] += ev_kw[k]
    p[sc.batt_bus] += batt_kw
    q = sc.tan_phi * sc.base_kw
    return p, q


def uncontrolled(sc: Scenario):
    """EVs charge at full power from arrival until full; the battery stays idle."""
    K = len(sc.ev_bus)
    ev = np.zeros((K, 24))
    for k in range(K):
        left = sc.ev_energy_kwh[k]
        for t in range(sc.ev_arrive[k], sc.ev_depart[k]):
            e = min(sc.ev_pmax_kw, left)
            ev[k, t] = e
            left -= e
    return ev, np.zeros(24)


def evaluate(feeder: Feeder, sc: Scenario, ev_kw, batt_kw, v_min=0.95):
    p, q = net_withdrawal(sc, ev_kw, batt_kw)
    v = feeder.voltages(p, q)
    flows = feeder.line_flows(p)
    head = flows[0]
    return {
        "energy_cost_eur": float((head * sc.price).sum() / 1000),
        "peak_import_kw": float(head.max()),
        "min_voltage_pu": float(v.min()),
        "hours_below_vmin": int((v.min(axis=0) < v_min - 1e-9).sum()),
        "max_line_loading": float((np.abs(flows) / feeder.line_cap_kw[:, None]).max()),
        "hours_overloaded": int(((np.abs(flows) / feeder.line_cap_kw[:, None]).max(axis=0) > 1 + 1e-9).sum()),
        "voltages": v, "head_kw": head,
    }
