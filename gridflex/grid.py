"""Radial feeder with a linearised power flow (LinDistFlow, Baran & Wu 1989).

Buses 1..N hang below the substation (bus 0, voltage fixed at v0 = 1 p.u.). With squared voltage
magnitudes v = |V|^2 and losses neglected, for every bus i:

    v_i = v0 - 2 * sum_j (R_ij p_j + X_ij q_j)

where p_j, q_j are net withdrawals (load minus generation) in p.u. and R_ij, X_ij are the resistance
and reactance of the path shared by buses i and j from the substation. Line flows are the sum of the
net withdrawals downstream of each line. Everything is linear in (p, q), which is what makes the
scheduling problem a linear programme.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Feeder:
    parent: np.ndarray        # parent[i] = upstream bus of bus i (i = 1..N), parent[0] = -1
    r: np.ndarray             # resistance of the line feeding bus i (p.u.), r[0] unused
    x: np.ndarray             # reactance of the line feeding bus i (p.u.)
    s_base_kva: float = 100.0
    line_cap_kw: np.ndarray | None = None

    @property
    def n(self):
        return len(self.parent) - 1          # number of load buses

    def path(self, i):
        """Lines (identified by their downstream bus) from the substation to bus i."""
        out = []
        while i > 0:
            out.append(i)
            i = self.parent[i]
        return set(out)

    def matrices(self):
        """R, X (N x N) shared-path impedances and D (N x N): D[l, j] = 1 if bus j is downstream of line l."""
        N = self.n
        paths = [self.path(i) for i in range(1, N + 1)]
        R = np.zeros((N, N)); X = np.zeros((N, N)); D = np.zeros((N, N))
        for a in range(N):
            for b in range(N):
                common = paths[a] & paths[b]
                R[a, b] = sum(self.r[k] for k in common)
                X[a, b] = sum(self.x[k] for k in common)
            for l in paths[a]:
                D[l - 1, a] = 1.0
        return R, X, D

    def voltages(self, p_kw, q_kvar):
        """Voltage magnitude (p.u.) at buses 1..N for net withdrawals in kW / kvar; works on (N,) or (N, T)."""
        R, X, _ = self.matrices()
        p, q = np.asarray(p_kw) / self.s_base_kva, np.asarray(q_kvar) / self.s_base_kva
        v2 = 1.0 - 2 * (R @ p + X @ q)
        return np.sqrt(np.maximum(v2, 0.0))

    def line_flows(self, p_kw):
        _, _, D = self.matrices()
        return D @ np.asarray(p_kw)


def example_feeder(n_buses: int = 12, seed: int = 0) -> Feeder:
    """[A] A rural 400 V feeder: a main trunk of 8 buses with a 4-bus lateral at bus 3.
    Impedances in p.u. on a 100 kVA base (Z_base = 1.6 ohm): 95 mm2 aluminium sections of 50-80 m."""
    parent = np.array([-1, 0, 1, 2, 3, 4, 5, 6, 7, 3, 9, 10, 11])[: n_buses + 1]
    rng = np.random.default_rng(seed)
    r = np.r_[0.0, rng.uniform(0.010, 0.016, n_buses)]
    x = 0.35 * r
    cap = np.full(n_buses, 250.0)    # kW thermal limit per section
    cap[0] = 90.0                    # head section (old cable), the bottleneck
    return Feeder(parent=parent, r=r, x=x, line_cap_kw=cap)


def exact_voltages(feeder: Feeder, p_kw, q_kvar, tol=1e-10, max_iter=100):
    """Full AC power flow by backward / forward sweep (radial network), for one snapshot (N,).
    Used to check the error of the linearised model."""
    N = feeder.n
    s = (np.asarray(p_kw) + 1j * np.asarray(q_kvar)) / feeder.s_base_kva
    z = feeder.r + 1j * feeder.x
    V = np.ones(N + 1, dtype=complex)
    children = [[] for _ in range(N + 1)]
    for i in range(1, N + 1):
        children[feeder.parent[i]].append(i)
    order = []
    stack = [0]
    while stack:
        i = stack.pop(); order.append(i); stack.extend(children[i])
    for _ in range(max_iter):
        I_load = np.r_[0, np.conj(s / V[1:])]
        I = I_load.copy()
        for i in reversed(order[1:]):
            I[feeder.parent[i]] += I[i] if feeder.parent[i] > 0 else 0
        V_new = V.copy()
        for i in order[1:]:
            V_new[i] = V_new[feeder.parent[i]] - z[i] * I[i]
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    return np.abs(V[1:])
