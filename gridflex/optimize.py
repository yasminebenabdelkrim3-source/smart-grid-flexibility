"""Day-ahead scheduling of EV charging and a community battery as a linear programme.

Decision variables (hourly): EV charging power e[k, t] (only while plugged in), battery charge c[t],
discharge d[t] and state of charge s[t]. Minimise the energy bill of the feeder (import x price)
plus a small battery wear cost, subject to:
- each EV receives its energy before departure;
- battery dynamics s[t] = s[t-1] + eff c[t] - d[t] / eff, back to its initial level at the end;
- LinDistFlow voltages at every bus and hour >= v_min;
- every line section within its thermal limit.
Solved with HiGHS through scipy.optimize.linprog.
"""
import numpy as np
from scipy.optimize import linprog

from .grid import Feeder
from .profiles import Scenario


def optimise(feeder: Feeder, sc: Scenario, v_min=0.95, wear_eur_mwh=5.0, soc0=0.5, grid_aware=True):
    N, T, K = feeder.n, 24, len(sc.ev_bus)
    R, X, D = feeder.matrices()
    sb = feeder.s_base_kva
    # variable layout: [e (K*T), c (T), d (T), s (T)]
    ne = K * T
    ic, idd, isoc = ne, ne + T, ne + 2 * T
    nv = ne + 3 * T

    def ev(k, t):
        return k * T + t

    # bus incidence of controllable power: B (N x nv per hour) built implicitly
    p0 = sc.base_kw - sc.pv_kw                      # uncontrollable net withdrawal (N, T)
    q0 = sc.tan_phi * sc.base_kw

    cost = np.zeros(nv)
    for k in range(K):
        for t in range(T):
            cost[ev(k, t)] = sc.price[t] / 1000
    cost[ic:ic + T] = sc.price / 1000 + wear_eur_mwh / 2000
    cost[idd:idd + T] = -sc.price / 1000 + wear_eur_mwh / 2000

    bounds = []
    for k in range(K):
        for t in range(T):
            plugged = sc.ev_arrive[k] <= t < sc.ev_depart[k]
            bounds.append((0, sc.ev_pmax_kw if plugged else 0))
    bounds += [(0, sc.batt_kw)] * T + [(0, sc.batt_kw)] * T + [(0, sc.batt_kwh)] * T

    A_eq, b_eq = [], []
    for k in range(K):                                # energy delivered
        row = np.zeros(nv); row[[ev(k, t) for t in range(T)]] = 1
        A_eq.append(row); b_eq.append(sc.ev_energy_kwh[k])
    s_init = soc0 * sc.batt_kwh
    for t in range(T):                                # battery dynamics
        row = np.zeros(nv)
        row[isoc + t] = 1; row[ic + t] = -sc.batt_eff; row[idd + t] = 1 / sc.batt_eff
        if t > 0:
            row[isoc + t - 1] = -1
        A_eq.append(row); b_eq.append(s_init if t == 0 else 0.0)
    row = np.zeros(nv); row[isoc + T - 1] = 1
    A_eq.append(row); b_eq.append(s_init)

    A_ub, b_ub = [], []
    if grid_aware:
        # controllable withdrawal at bus i, hour t, as a row over variables
        def bus_rows(t):
            M = np.zeros((N, nv))
            for k, bus in enumerate(sc.ev_bus):
                M[bus, ev(k, t)] += 1
            M[sc.batt_bus, ic + t] += 1
            M[sc.batt_bus, idd + t] -= 1
            return M
        for t in range(T):
            M = bus_rows(t)
            # voltage: 1 - 2 (R (p0 + M y) + X q0) / sb >= v_min^2  <=>  2 R M y / sb <= 1 - v_min^2 - 2 (R p0 + X q0) / sb
            A_ub.append(2 * R @ M / sb)
            b_ub.append(1 - v_min**2 - 2 * (R @ p0[:, t] + X @ q0[:, t]) / sb)
            # thermal limits in both directions
            A_ub.append(D @ M); b_ub.append(feeder.line_cap_kw - D @ p0[:, t])
            A_ub.append(-D @ M); b_ub.append(feeder.line_cap_kw + D @ p0[:, t])
        A_ub, b_ub = np.vstack(A_ub), np.concatenate(b_ub)
    else:
        A_ub, b_ub = None, None

    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    y = res.x
    ev_kw = y[:ne].reshape(K, T)
    batt_kw = y[ic:ic + T] - y[idd:idd + T]
    return ev_kw, batt_kw, y[isoc:isoc + T]
