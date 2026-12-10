"""FlexTerritory: allocate local flexibility to a distribution-system operator (DSO) request at least cost.

Situation: on the uncontrolled evening, voltage at the end of the feeder falls below its limit. The DSO
asks for a voltage-support service: in each hour t the squared voltage at the weak bus must rise by
need[t]. Local assets offer to reduce their withdrawal (or inject) up to pmax kW, with a fixed
activation cost (EUR, paid once if the asset is used) and a variable cost (EUR/kWh).

A kW of reduction at bus j raises v^2 at the weak bus w by 2 R[w, j] / s_base: assets near the end of the
feeder are worth more. Two allocation methods are compared:
- merit order (greedy): sort assets by variable cost per unit of voltage effect, activate until each
  hour is covered; it ignores fixed costs when ranking;
- optimal: mixed-integer programme (binary activation, continuous power), solved with HiGHS.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .grid import Feeder


@dataclass
class Asset:
    name: str
    bus: int            # 0-based bus index
    pmax_kw: float
    var_eur_kwh: float
    fixed_eur: float
    hours: tuple        # steps in which the asset is available


def example_assets(seed: int = 0):
    """[A] Twelve local assets of a small territory."""
    rng = np.random.default_rng(seed)
    evening = tuple(range(5, 12))       # 17:00-23:00
    kinds = [("EV smart charging", 7.4, 0.05, 2.0), ("Heat pump pre-heat", 3.0, 0.08, 1.0),
             ("Home battery", 5.0, 0.12, 3.0), ("Bakery oven shift", 15.0, 0.20, 25.0),
             ("School building HVAC", 20.0, 0.10, 40.0), ("Community battery", 30.0, 0.06, 10.0)]
    assets = []
    for i in range(12):
        name, p, var, fix = kinds[i % len(kinds)]
        assets.append(Asset(name=f"{name} #{i + 1}", bus=int(rng.integers(0, 12)),
                            pmax_kw=p * rng.uniform(0.8, 1.2), var_eur_kwh=var * rng.uniform(0.8, 1.2),
                            fixed_eur=fix * rng.uniform(0.8, 1.2), hours=evening))
    return assets


def sensitivities(feeder: Feeder, assets, weak_bus: int):
    R, _, _ = feeder.matrices()
    return np.array([2 * R[weak_bus, a.bus] / feeder.s_base_kva for a in assets])


def merit_order(assets, sens, need):
    T = len(need)
    x = np.zeros((len(assets), T))
    order = np.argsort([a.var_eur_kwh / s if s > 0 else np.inf for a, s in zip(assets, sens)])
    for t in range(T):
        left = need[t]
        for i in order:
            if left <= 1e-12:
                break
            if t not in assets[i].hours or sens[i] <= 0:
                continue
            p = min(assets[i].pmax_kw, left / sens[i])
            x[i, t] = p
            left -= p * sens[i]
        if left > 1e-9:
            raise ValueError(f"request not feasible at step {t}")
    return x


def optimal(assets, sens, need):
    A, T = len(assets), len(need)
    nx = A * T                      # power variables, then A binaries
    c = np.r_[np.repeat([a.var_eur_kwh for a in assets], T), [a.fixed_eur for a in assets]]
    ub = np.r_[np.concatenate([[a.pmax_kw if t in a.hours else 0.0 for t in range(T)] for a in assets]), np.ones(A)]
    integrality = np.r_[np.zeros(nx), np.ones(A)]
    rows, lo, hi = [], [], []
    for t in range(T):              # coverage of the request
        r = np.zeros(nx + A)
        for i in range(A):
            r[i * T + t] = sens[i]
        rows.append(r); lo.append(need[t]); hi.append(np.inf)
    for i in range(A):              # power only if activated
        for t in range(T):
            r = np.zeros(nx + A); r[i * T + t] = 1; r[nx + i] = -assets[i].pmax_kw
            rows.append(r); lo.append(-np.inf); hi.append(0.0)
    res = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integrality,
               bounds=Bounds(np.zeros(nx + A), ub))
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:nx].reshape(A, T)


def cost(assets, x):
    used = x.sum(axis=1) > 1e-9
    var = sum(a.var_eur_kwh * x[i].sum() for i, a in enumerate(assets))
    fix = sum(a.fixed_eur for i, a in enumerate(assets) if used[i])
    return {"total_eur": float(var + fix), "variable_eur": float(var), "fixed_eur": float(fix),
            "assets_used": int(used.sum()), "energy_kwh": float(x.sum())}


def voltage_need(feeder: Feeder, p, q, weak_bus: int, v_min=0.95):
    """Hourly rise of v^2 needed at the weak bus for it to reach v_min (0 when already above)."""
    v = feeder.voltages(p, q)
    return np.maximum(v_min**2 - v[weak_bus] ** 2, 0.0)
