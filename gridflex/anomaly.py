"""Twin-based detection and location of meter anomalies (energy theft, faulty meter).

Smart meters report each bus's consumption and voltage. The twin predicts the voltages from the
reported consumptions. If a meter under-reports by delta_j kW, the measured squared voltages differ
from the twin by about -2 R delta / s_base, a known signature for each bus. A generalised likelihood
ratio test (GLRT) compares "no anomaly" with "one bus hides delta kW" for every bus: it picks the bus whose
signature best explains the residuals and flags it if the improvement is beyond what meter noise
explains (chi-square threshold). An energy balance at the substation only says that something is
missing, not where.
"""
import numpy as np

from .grid import Feeder


def glrt(feeder: Feeder, reported_p, reported_q, measured_v, noise_pu, alpha=0.001):
    """Returns (flag, bus, delta_kw, statistic). Residuals of squared voltages have std ~ 2 * noise_pu."""
    from scipy.stats import chi2
    R, X, _ = feeder.matrices()
    v2_twin = 1 - 2 * (R @ reported_p + X @ reported_q) / feeder.s_base_kva
    resid = (v2_twin - measured_v**2)                # (N, T), = 2 R delta / sb + noise
    sigma2 = (2 * noise_pu) ** 2
    cols = 2 * R / feeder.s_base_kva                 # signature of 1 kW hidden at bus j: column j
    b = resid.sum(axis=1)                            # constant theft over the hours: sum the residuals
    T = resid.shape[1]
    num = cols.T @ b                                 # (N,)
    den = T * (cols**2).sum(axis=0)
    stat = num**2 / den / sigma2                     # chi2(1) under "no anomaly"
    j = int(np.argmax(stat))
    delta = float(num[j] / den[j])                  # least-squares estimate of the hidden kW
    flag = bool(stat[j] > chi2.ppf(1 - alpha / len(stat), 1) and num[j] > 0)   # Bonferroni over buses
    return flag, j, delta, float(stat[j])


def simulate_detection(feeder: Feeder, base_p, base_q, n_trials=300, noise_pu=0.001, seed=0):
    """Random trials: with probability 1/2 one bus hides 1-4 kW (theft or a stuck meter), otherwise nothing.
    Voltages are measured with Gaussian noise. Returns precision / recall of flags at the bus level and
    the share of thefts located at the right bus."""
    rng = np.random.default_rng(seed)
    N = feeder.n
    tp = fp = fn = tn = right = near = n_theft = 0
    errors = []
    for _ in range(n_trials):
        true_p = base_p * rng.uniform(0.9, 1.1, base_p.shape)
        hidden = np.zeros(N)
        if rng.random() < 0.5:
            hidden[rng.integers(N)] = rng.uniform(1.0, 4.0)
        reported = true_p - hidden[:, None]
        v = feeder.voltages(true_p, base_q) + rng.normal(0, noise_pu, true_p.shape)
        flag, bus, delta, _ = glrt(feeder, reported, base_q, v, noise_pu)
        theft = hidden.any()
        tp += flag and theft; fp += flag and not theft; fn += (not flag) and theft; tn += (not flag) and not theft
        if theft:
            n_theft += 1
            jt = int(np.argmax(hidden))
            if flag:
                right += bus == jt
                near += bus == jt or feeder.parent[bus + 1] == jt + 1 or feeder.parent[jt + 1] == bus + 1
                errors.append(delta - hidden[jt])
    return {"trials": n_trials, "trials_with_anomaly": n_theft,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "false_alarm_rate": fp / max(fp + tn, 1),
            "right_bus_when_flagged": right / max(tp, 1), "right_or_adjacent_bus": near / max(tp, 1),
            "mean_abs_error_kw": float(np.mean(np.abs(errors))) if errors else float("nan")}
