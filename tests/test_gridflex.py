import numpy as np
import pytest

from gridflex.anomaly import glrt
from gridflex.flex import cost, example_assets, merit_order, optimal, sensitivities, voltage_need
from gridflex.grid import example_feeder, exact_voltages
from gridflex.optimize import optimise
from gridflex.profiles import example_scenario
from gridflex.twin import evaluate, net_withdrawal, uncontrolled

F = example_feeder()
S = example_scenario()


def test_linearised_power_flow_close_to_exact_ac():
    ev, b = uncontrolled(S)
    p, q = net_withdrawal(S, ev, b)
    for t in range(24):
        err = np.abs(F.voltages(p[:, t], q[:, t]) - exact_voltages(F, p[:, t], q[:, t])).max()
        assert err < 0.003


def test_head_flow_is_total_withdrawal():
    p = np.random.default_rng(0).uniform(-5, 15, F.n)
    assert F.line_flows(p)[0] == pytest.approx(p.sum())


def test_uncontrolled_charging_violates_limits():
    r = evaluate(F, S, *uncontrolled(S))
    assert r["hours_overloaded"] > 0 or r["hours_below_vmin"] > 0


def test_grid_aware_schedule_is_feasible_and_delivers_energy():
    ev, b, soc = optimise(F, S)
    r = evaluate(F, S, ev, b)
    assert r["min_voltage_pu"] >= 0.95 - 1e-6
    assert r["max_line_loading"] <= 1 + 1e-6
    np.testing.assert_allclose(ev.sum(axis=1), S.ev_energy_kwh, rtol=1e-6)
    assert soc.min() >= -1e-9 and soc.max() <= S.batt_kwh + 1e-9
    assert all(ev[k, :S.ev_arrive[k]].max(initial=0) < 1e-9 for k in range(len(S.ev_bus)))


def test_grid_constraints_cost_something():
    price_only = evaluate(F, S, *optimise(F, S, grid_aware=False)[:2])
    grid = evaluate(F, S, *optimise(F, S)[:2])
    unc = evaluate(F, S, *uncontrolled(S))
    assert price_only["energy_cost_eur"] <= grid["energy_cost_eur"] + 1e-6 <= unc["energy_cost_eur"] + 1e-6


def test_glrt_no_false_alarm_and_finds_large_theft():
    rng = np.random.default_rng(3)
    ev, b = uncontrolled(S)
    p, q = net_withdrawal(S, ev, b)
    v = F.voltages(p, q) + rng.normal(0, 0.0005, p.shape)
    assert not glrt(F, p, q, v, 0.0005)[0]
    hidden = np.zeros(F.n); hidden[10] = 4.0
    v = F.voltages(p, q) + rng.normal(0, 0.0005, p.shape)
    flag, bus, delta, _ = glrt(F, p - hidden[:, None], q, v, 0.0005)
    assert flag and bus == 10 and delta == pytest.approx(4.0, abs=0.5)


def test_optimal_allocation_beats_merit_order_and_covers_request():
    ev, b = uncontrolled(S)
    p, q = net_withdrawal(S, ev, b)
    w = int(np.argmin(F.voltages(p, q).min(axis=1)))
    need = voltage_need(F, p, q, w, 0.955)
    assets = example_assets()
    sens = sensitivities(F, assets, w)
    xo, xg = optimal(assets, sens, need), merit_order(assets, sens, need)
    assert np.all(sens @ xo >= need - 1e-9)
    assert cost(assets, xo)["total_eur"] <= cost(assets, xg)["total_eur"] + 1e-9
