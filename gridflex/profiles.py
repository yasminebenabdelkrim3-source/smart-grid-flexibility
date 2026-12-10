"""[A] Illustrative one-day profiles, hourly, from 12:00 to 12:00 the next day (so that overnight EV
charging fits in one horizon). Every bus groups three households."""
from dataclasses import dataclass

import numpy as np

HOURS = (np.arange(24) + 12) % 24          # clock hour of each step


@dataclass
class Scenario:
    base_kw: np.ndarray        # (N, 24) household demand per bus
    pv_kw: np.ndarray          # (N, 24) rooftop PV production per bus
    price: np.ndarray          # (24,) EUR/MWh
    ev_bus: np.ndarray         # (K,) bus index (0-based) of each EV
    ev_arrive: np.ndarray      # (K,) step of arrival
    ev_depart: np.ndarray      # (K,) step of departure (exclusive)
    ev_energy_kwh: np.ndarray  # (K,)
    ev_pmax_kw: float = 7.4
    batt_bus: int = 7          # community battery at the end of the main trunk
    batt_kwh: float = 60.0
    batt_kw: float = 30.0
    batt_eff: float = 0.92     # one-way efficiency
    tan_phi: float = 0.2       # reactive / active power of household demand


def household_shape():
    h = HOURS
    morning = np.exp(-0.5 * ((h - 7.5) / 1.3) ** 2)
    evening = np.exp(-0.5 * ((h - 19.5) / 2.0) ** 2)
    return 0.35 + 0.6 * morning + 1.35 * evening        # kW per household


def pv_shape(kwp=5.0, cloud=1.0):
    h = HOURS
    return kwp * 0.75 * cloud * np.clip(np.cos((h - 13) / 6.5 * np.pi / 2), 0, None) ** 1.5 * ((h >= 7) & (h <= 19))


def price_curve():
    h = HOURS
    return 70 + 45 * np.exp(-0.5 * ((h - 19) / 1.8) ** 2) + 20 * np.exp(-0.5 * ((h - 8) / 1.5) ** 2) \
        - 30 * np.exp(-0.5 * ((h - 13.5) / 2.0) ** 2) - 20 * np.exp(-0.5 * ((h - 3.5) / 2.5) ** 2)


def example_scenario(n_buses: int = 12, seed: int = 0, scale: float = 1.0, cloud: float = 1.0, n_ev: int = 8) -> Scenario:
    rng = np.random.default_rng(seed)
    base = 3 * household_shape()[None, :] * rng.uniform(0.85, 1.15, (n_buses, 1)) * scale
    base *= 1 + 0.05 * rng.standard_normal((n_buses, 24))
    pv = np.zeros((n_buses, 24))
    for i in rng.choice(n_buses, size=n_buses // 2, replace=False):
        pv[i] = pv_shape(cloud=cloud)
    ev_bus = np.sort(rng.choice(n_buses, size=n_ev, replace=n_ev > n_buses))
    arrive = rng.integers(5, 8, size=n_ev)       # 17:00-19:00
    depart = rng.integers(19, 21, size=n_ev)     # 07:00-08:00
    energy = rng.uniform(10, 22, size=n_ev)
    return Scenario(base_kw=np.maximum(base, 0.1), pv_kw=pv, price=price_curve(), ev_bus=ev_bus,
                    ev_arrive=arrive, ev_depart=depart, ev_energy_kwh=energy)
