"""Run the three studies and write results/summary.json and figures.  python -m scripts.run_all [--quick]"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gridflex.anomaly import simulate_detection
from gridflex.flex import cost, example_assets, merit_order, optimal, sensitivities, voltage_need
from gridflex.grid import example_feeder, exact_voltages
from gridflex.optimize import optimise
from gridflex.profiles import HOURS, example_scenario
from gridflex.twin import evaluate, net_withdrawal, uncontrolled

KEEP = ["energy_cost_eur", "peak_import_kw", "min_voltage_pu", "hours_below_vmin", "max_line_loading", "hours_overloaded"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    feeder, sc = example_feeder(), example_scenario()
    summary = {}

    # 1. twin accuracy
    ev0, b0 = uncontrolled(sc)
    p, q = net_withdrawal(sc, ev0, b0)
    errs = [np.abs(feeder.voltages(p[:, t], q[:, t]) - exact_voltages(feeder, p[:, t], q[:, t])).max() for t in range(24)]
    summary["twin_linearisation_max_error_pu"] = float(max(errs))

    # 2. scheduling
    runs = {"uncontrolled": (ev0, b0), "price_only": optimise(feeder, sc, grid_aware=False)[:2],
            "grid_aware": optimise(feeder, sc)[:2]}
    res = {k: evaluate(feeder, sc, *v) for k, v in runs.items()}
    summary["scheduling"] = {k: {m: r[m] for m in KEEP} for k, r in res.items()}
    pen = []
    for n_ev in [4, 8, 12, 16]:
        s = example_scenario(n_ev=n_ev)
        row = {"n_ev": n_ev}
        for name, fn in [("uncontrolled", lambda s=s: uncontrolled(s)),
                         ("price_only", lambda s=s: optimise(feeder, s, grid_aware=False)[:2]),
                         ("grid_aware", lambda s=s: optimise(feeder, s)[:2])]:
            try:
                r = evaluate(feeder, s, *fn())
                row[name] = {m: r[m] for m in ["energy_cost_eur", "min_voltage_pu", "max_line_loading"]}
            except RuntimeError:
                row[name] = "infeasible"
        pen.append(row)
    summary["ev_penetration"] = pen

    # 3. anomaly detection
    trials = 100 if args.quick else 1000
    summary["anomaly_detection"] = {f"noise_{nz:g}_pu": simulate_detection(feeder, p, q, n_trials=trials, noise_pu=nz)
                                    for nz in [0.0005, 0.001, 0.002]}

    # 4. flexibility allocation
    w = int(np.argmin(feeder.voltages(p, q).min(axis=1)))
    assets = example_assets()
    sens = sensitivities(feeder, assets, w)
    flex = []
    for target in [0.950, 0.955, 0.960, 0.965]:
        need = voltage_need(feeder, p, q, w, target)
        try:
            g, o = cost(assets, merit_order(assets, sens, need)), cost(assets, optimal(assets, sens, need))
            flex.append({"v_target": target, "merit_order": g, "optimal": o,
                         "saving_pct": 100 * (1 - o["total_eur"] / g["total_eur"]) if g["total_eur"] > 0 else 0.0})
        except (ValueError, RuntimeError):
            flex.append({"v_target": target, "result": "not enough flexibility"})
    summary["flex_allocation"] = {"weak_bus": w + 1, "assets": [a.__dict__ | {"hours": list(a.hours)} for a in assets],
                                  "sensitivity_per_kw": sens.tolist(), "results": flex}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    lab = [f"{h:02d}h" for h in HOURS]
    cols = {"uncontrolled": "#c0504d", "price_only": "#5b9be6", "grid_aware": "#2e7d32"}
    for k, r in res.items():
        ax[0].plot(r["head_kw"], color=cols[k], label=k.replace("_", " "))
        ax[1].plot(r["voltages"].min(axis=0), color=cols[k], label=k.replace("_", " "))
    ax[0].axhline(feeder.line_cap_kw[0], color="k", ls="--", lw=0.8, label="head cable limit")
    ax[1].axhline(0.95, color="k", ls="--", lw=0.8, label="voltage limit")
    for a, t in [(ax[0], "Feeder import (kW)"), (ax[1], "Lowest bus voltage (p.u.)")]:
        a.set_xticks(range(0, 24, 3)); a.set_xticklabels(lab[::3]); a.set_title(t); a.legend(fontsize=8)
    ev_g, b_g = runs["grid_aware"]
    ax[2].stackplot(range(24), ev_g.sum(axis=0), np.maximum(b_g, 0), labels=["EV charging", "battery charging"],
                    colors=["#f0a63a", "#1f4e79"])
    ax[2].bar(range(24), np.minimum(b_g, 0), color="#5b9be6", label="battery discharging")
    ax[2].set_xticks(range(0, 24, 3)); ax[2].set_xticklabels(lab[::3]); ax[2].legend(fontsize=8)
    ax[2].set_title("Grid-aware schedule (kW)")
    fig.tight_layout(); fig.savefig(out / "scheduling.png", dpi=120); plt.close(fig)

    for k, v in summary["scheduling"].items():
        print(k, {m: round(x, 3) for m, x in v.items()})
    print(json.dumps(summary["anomaly_detection"]))
    for r in flex:
        print(r.get("v_target"), r.get("saving_pct"), r.get("merit_order", {}).get("total_eur"), r.get("optimal", {}).get("total_eur"))
    print(json.dumps(pen))


if __name__ == "__main__":
    main()
