# Smart Grids & Flexibility

[![CI](https://github.com/yasminebenabdelkrim3-source/smart-grid-flexibility/actions/workflows/ci.yml/badge.svg)](https://github.com/yasminebenabdelkrim3-source/smart-grid-flexibility/actions/workflows/ci.yml)

**How much can a low-voltage feeder absorb electric vehicles if charging is coordinated, and how should a
distribution operator buy local flexibility?**

Two parts on a simulated 400 V feeder (12 buses of three households, rooftop PV, 8 EVs, a 60 kWh community battery):

1. **Digital twin**: linearised power flow (LinDistFlow) to simulate voltages and cable loading, a linear programme
   that schedules EV charging and the battery under grid constraints, and a twin-based detector that finds and
   locates hidden consumption (energy theft or a faulty meter) from smart-meter voltages.
2. **FlexTerritory**: allocation of local flexibility assets (EV charging, heat pumps, batteries, commercial loads) to
   a voltage-support request from the operator, merit order vs exact optimisation with activation costs.

> **Illustrative assumptions.** Network data, load and PV profiles, prices and asset costs are tagged `[A]` in the code
> ([`grid.py`](gridflex/grid.py), [`profiles.py`](gridflex/profiles.py), [`flex.py`](gridflex/flex.py)); they are chosen to be realistic for a
> rural French feeder, not measured. The results show what the methods do on that case.

## Headline results

From `python -m scripts.run_all` (a few seconds); full output in [`results/summary.json`](results/summary.json).

### Digital twin accuracy

The linearised model is within **1.2 thousandths of a p.u.** of a full AC power flow
(backward / forward sweep) at every bus and hour of the day: accurate enough to write voltage limits as linear constraints.

### EV charging: price-only smart charging makes the grid worse

| Strategy | Energy cost (€) | Peak import (kW) | Lowest voltage (p.u.) | Hours < 0.95 p.u. | Max cable loading | Hours overloaded |
|---|---:|---:|---:|---:|---:|---:|
| Uncontrolled (charge on arrival) | 53.4 | 103 | 0.945 | 1 | 114 % | 1 |
| Smart charging on price only | 42.7 | 102 | 0.927 | 2 | 113 % | 2 |
| Grid-aware optimisation | 42.9 | 81 | 0.950 | 0 | 90 % | 0 |

Charging on price alone cuts the bill by 20 % but piles every EV into the cheapest night
hours, which creates a new peak and a lower voltage than uncontrolled charging. Adding the network constraints
to the optimisation removes every violation for **+0.3 %** of cost compared with the price-only schedule,
using the community battery to support the end of the feeder.

![Scheduling](results/scheduling.png)

Hosting capacity as EVs are added (lowest voltage / max cable loading, and the cost of respecting the grid):

| EVs | Uncontrolled | Price only | Grid-aware | Cost of grid constraints |
|---:|---:|---:|---:|---:|
| 4 | 0.957 / 91 % | 0.948 / 80 % | 0.950 / 78 % | +0.0 % |
| 8 | 0.945 / 114 % | 0.927 / 113 % | 0.950 / 90 % | +0.3 % |
| 12 | 0.937 / 136 % | 0.914 / 146 % | 0.950 / 100 % | +0.6 % |
| 16 | 0.920 / 157 % | 0.898 / 179 % | 0.950 / 100 % | +1.3 % |

With 12 or more EVs the grid-aware schedule runs the head cable at exactly 100 %: the feeder reaches its limit and
reinforcement or more flexibility becomes the question.

### Locating hidden consumption

1,000 random days; in half of them one bus hides 1 to 4 kW. A generalised likelihood ratio test on the gap
between measured voltages and the twin flags the day and names the bus (Bonferroni-corrected, α = 0.1 %).

| Voltage measurement noise | Detected | False alarms | Right bus | Right or adjacent bus | Error on hidden kW |
|---:|---:|---:|---:|---:|---:|
| 0.05 % | 100 % | 0.0 % | 85 % | 98 % | 0.12 |
| 0.10 % | 98 % | 0.0 % | 63 % | 91 % | 0.25 |
| 0.20 % | 88 % | 0.0 % | 41 % | 75 % | 0.51 |

Detection is reliable; pinning the exact bus is harder because two neighbouring buses leave almost the same
voltage signature. The energy balance at the substation would only say that energy is missing.

### FlexTerritory: buying voltage support

The operator needs the voltage at the weakest bus (bus 8) to reach a target on the uncontrolled evening.
A kW at the end of the feeder is worth several kW near the substation, so each offer is ranked by cost per unit of
voltage effect.

| Voltage target (p.u.) | Merit order cost (€) | Optimal cost (€) | Saving |
|---:|---:|---:|---:|
| 0.950 | 3.16 (2 assets) | 3.16 (2 assets) | 0 % |
| 0.955 | 13.44 (3 assets) | 9.56 (4 assets) | 29 % |
| 0.960 | 14.75 (3 assets) | 13.23 (2 assets) | 10 % |
| 0.965 | 24.66 (4 assets) | 17.89 (4 assets) | 27 % |

The merit order ignores activation costs when ranking offers; the mixed-integer programme includes them and
saves up to 29 % on the same request.

## Tests

`python -m pytest -q` (7 tests): linearised vs exact AC voltages, flow conservation, uncontrolled charging breaks a
limit, the grid-aware schedule respects voltage, cable and battery limits and delivers every EV's energy,
grid constraints cost more than price-only scheduling, the detector raises no false alarm on clean data and finds a
4 kW theft at the right bus, the optimal allocation covers the request and never costs more than the merit order.

## Run it
```bash
pip install -r requirements.txt
python -m pytest -q
python -m scripts.run_all
```

## Roadmap
- [ ] Real feeder data (an open test feeder such as the IEEE European LV feeder) and measured load profiles.
- [ ] Uncertainty: stochastic or robust scheduling for PV and EV arrival times.
- [ ] Reactive power from PV inverters as an extra control.
- [ ] Rebound effect and baseline methods for paying flexibility.

## License
MIT
