# Project Changelog

A running record of what has been done so far on the ENS001 Team 1 project (Pickup and Delivery Problem with Transshipments). Read the entries in order — each one builds on the previous.

---

## 0. Inputs we started from

The Industrial Engineering side of the team handed off `whatwedidsofar.pdf`, containing:

- A short **Introduction** explaining the PDP, PDP-T, and PDPTW-T variants.
- A **Mathematical Model** with notation, decision variables, an objective function, and 8 constraints.
- A **Proposed Solution Method** describing an Adaptive Large Neighborhood Search (ALNS) metaheuristic, with a transfer-aware variant claimed as the project's novelty.
- High-level pseudocode and a flowchart of the ALNS loop.

The assigned paper, `Paper-1.pdf`, is Lyu and Yu (2023), *European Journal of Operational Research* 305, 260–270 — an exact (MILP) treatment of PDP-T and PDPTW-T that solves up to 25 requests with 2 transfer stations to optimality. Our project's value-add is therefore to scale to instances larger than the MILP can handle, by replacing the exact method with the proposed ALNS heuristic.

---

## 1. Issues we found in the IE deliverable, and how we fixed them

The handed-off draft was a fine framing document but it was not yet specific enough to implement. The issues fell into three groups.

### 1.1 Mathematical model

- **Mangled objective function.** It was written as `min ∈ {k ∈ K} ∈ {(i,j) ∈ A} c_ij^k x_ij^k`. We rewrote it with proper sums:

  `min  Σ_{k ∈ K}  Σ_{(i,j) ∈ A}  c_ij^k · x_ij^k`

- **Missing constraint equations.** The draft had equations for only three of the eight constraints (linking, MTZ subtour elimination, transfer-arrival consistency). We added explicit equations for:

  - C1 vehicle flow at depots (one departure from `o(k)`, one arrival at `o'(k)`)
  - C2 vehicle flow conservation at intermediate nodes
  - C3 request flow at pickup, delivery, and intermediate non-transfer nodes
  - C5 capacity (`Σ_r q_r · y_ij^{kr} ≤ u_k · x_ij^k`)
  - C6 pickup before delivery (with the indicator-variable big-M form)
  - C8 transfer synchronization (the `s_t^{r,k1,k2}` linkage and the precedence)
  - C9 time windows in two parts: arrival inside `[a_i, b_i]` and travel-time propagation

- **Notation cleanup.** Partitioned the node set as `N = O ∪ O' ∪ P ∪ D ∪ T` (origins, destinations, pickups, deliveries, transfer stations) so that every constraint can reference an unambiguous subset of `N`. Added an explicit arrival-time variable `t_i^k` for the PDPTW-T variant.

### 1.2 Solution method

The draft listed "destroy/repair/adapt" but didn't say which operators, what acceptance rule, or what parameter values. We made it concrete:

- **Five named destroy operators** (random removal, worst-cost removal, Shaw/related removal, route removal, transfer-aware removal). The first two are now implemented; the others are scheduled.
- **Three named repair operators** (greedy, regret-k, transfer-aware insertion), all three implemented.
- **Acceptance rule:** Simulated Annealing with calibrated `T_0` (5% worsening accepted at probability 0.5 initially) and cooling factor `α`.
- **Adaptive weight update:** Ropke and Pisinger (2006) — `w_i ← (1−ρ)·w_i + ρ·(π_i/θ_i)` updated every `N_seg` iterations.
- **Concrete defaults** for every parameter: `iterations = 25 000`, `q ∈ [0.10, 0.40] · |R|`, `α = 0.99975`, `ρ = 0.10`, `N_seg = 100`, scoring `σ_best = 33 / σ_better = 13 / σ_accepted = 9`.

### 1.3 The "transfer-aware" novelty

The draft claimed transfer-aware destroy and repair operators but didn't define them. Our pinned-down definitions are:

- **Transfer-Aware Removal:** identifies requests whose realized routing involves an inefficient transfer (transferred request whose realized cost exceeds a threshold relative to the best direct insertion) and removes them. *Not yet implemented (placeholder).* 
- **Transfer-Aware Insertion:** for each unassigned request, evaluates not just direct insertions but also all two-leg insertions through any transfer station `t` and any ordered vehicle pair `(k1, k2)` with `k1 ≠ k2`. The cheapest of the single-leg or two-leg options is selected, subject to capacity, time windows, and synchronization. *Implemented.*

The corrected document was saved as `Project_Draft_Revised.docx` in the project root.

---

## 2. Implementation done so far

A Python implementation now lives in `code/`. It runs end-to-end on the built-in tiny instance and on randomly generated instances. The structure mirrors the math model so it is easy to validate against the spec.

### 2.1 Project layout

```
code/
├── main.py                     CLI runner with three input modes
├── requirements.txt
├── README.md
├── CHANGELOG.md                this file
├── pdpt/
│   ├── __init__.py
│   ├── instance.py             Node / Vehicle / Request / Instance dataclasses
│   ├── solution.py             Solution representation + safe mutators
│   ├── evaluator.py            Cost + feasibility (C1–C9)
│   ├── operators.py            Initial solution + 2 destroy + 3 repair operators
│   ├── alns.py                 ALNS main loop with SA + adaptive weights
│   └── parser.py               JSON I/O + random-instance generator
└── examples/
    └── tiny_instance.py        2 vehicles, 3 requests, 1 transfer station
```

### 2.2 What each module does

- **`instance.py`** — `NodeType` enum, `Node` (`id`, `type`, `x`, `y`, `tw_start`, `tw_end`, `service_time`), `Vehicle` (`id`, `origin`, `destination`, `capacity`, `cost_factor`), `Request` (`id`, `pickup`, `delivery`, `demand`), and `Instance` which builds a Euclidean distance matrix and exposes `arc_cost(vehicle, i, j)` matching `c_{ij}^k`.

- **`solution.py`** — A `Solution` is two coupled structures: `vehicle_routes[k]` is the ordered node list per vehicle (depot → ... → depot), and `request_legs[r]` is one leg (direct) or two legs (transferred). Includes `clone()` for safe candidate generation, and `remove_request_from_routes()` that handles transfer-station bookkeeping (it keeps a transfer node on a route only if some other request still uses it).

- **`evaluator.py`** — Computes base cost, then independent violation totals for capacity (C5), precedence (C6), transfer synchronization (C8), and time windows (C9, off by default). The `total_cost(λ)` method returns the penalty-augmented cost the ALNS minimizes. `_arrival_times()` walks each route to compute arrival-times-with-waiting at every node visit, used by both C8 and C9.

- **`operators.py`** — Implements:
  - `greedy_initial_solution` — greedy cheapest-insertion warm start.
  - `random_removal` — pick `q` random assigned requests.
  - `worst_cost_removal` — rank by marginal cost contribution and remove the top `q`.
  - `greedy_insertion` — cheapest feasible direct insertion per unassigned request.
  - `regret_insertion(k)` — best-vs-second-best regret per request, insert the most-regretful first; `k = 2` is wired into the operator portfolio.
  - `transfer_aware_insertion` — enumerates two-leg insertions over `(transfer station, vehicle pair)` and picks the cheapest of all single-leg or two-leg options (the project's novelty).
  - `build_destroy_operators()` and `build_repair_operators()` factory functions wire the operators into the ALNS portfolio.

- **`alns.py`** — `ALNSParams` dataclass for hyper-parameters. `ALNS.run()` builds the initial solution, calibrates `T_0`, then iterates: pick destroy and repair by weighted random selection, apply, evaluate, accept by SA rule, reward operators, decay temperature, and update weights every `N_seg` iterations. Returns an `ALNSResult` containing the best solution, its cost, the initial cost, and the full iteration history.

- **`parser.py`** — `load_json` / `save_json` for a simple flat schema (`nodes`, `vehicles`, `requests`); `random_instance(num_requests, num_vehicles, num_transfers, seed)` for stress-testing. The schema is written to be easy to transcribe Lyu & Yu (2023)'s benchmark instances into once we obtain the supplementary data.

- **`main.py`** — Three input modes:
  - default → built-in tiny instance
  - `--instance path.json` → load from JSON
  - `--random --num-requests N --num-vehicles V --num-transfers T --instance-seed S` → random
  - common flags: `--iterations`, `--seed`, `--time-windows`, `--verbose`

### 2.3 Sanity tests we ran

- **Evaluator tests.** Built four hand-crafted solutions on the tiny instance and verified each constraint check fires correctly: empty solution flagged infeasible (3 unassigned), capacity overflow detected (2 units over), precedence violation detected (1 violation), feasible reference solution accepted at cost 18.684.

- **End-to-end on tiny instance.** Greedy and ALNS both reach cost 18.684 across multiple seeds — i.e., greedy is already optimal on this instance, which matches what we manually verified.

- **End-to-end on random 8-request instance.** Initial cost 127.37, ALNS best 110.56 — a 13.2% improvement. All five operators (2 destroy × 3 repair) get exercised, 996/1000 candidates accepted, 1000/1000 feasible, 7 new-best events.

### 2.4 How to run

```
cd code
python3 main.py                                                # tiny instance
python3 main.py --random --num-requests 12 --instance-seed 7   # random
python3 main.py --instance path/to/benchmark.json              # external
```

---

## 3. What is still left to do

### 3.1 Algorithmic work

- **Shaw / Related Removal** — destroy operator that removes geographically clustered requests.
- **Route Removal** — destroy operator that empties a whole vehicle's route.
- **Transfer-Aware Removal** — destroy operator that targets inefficient transfers (the symmetric counterpart to `transfer_aware_insertion`).
- **Regret-3 Insertion** — extends the `regret_insertion(k)` already present.
- **Adaptive penalty weights** — bump `λ_cap`, `λ_tw`, `λ_sync` automatically when persistent infeasibility is detected.
- **Per-vehicle multiple visits to a transfer station** — current `transfer_aware_insertion` skips combinations where the transfer node is already in either route. This is conservative and may miss feasible insertions in dense instances.

### 3.2 Benchmarking

- Locate Lyu & Yu (2023) supplementary instances (340 PDP-T + 360 PDPTW-T) on the EJOR website or by emailing A. J. Yu (`ajyu@utk.edu`).
- Write a one-time conversion script from their format into our JSON schema.
- Optionally implement the exact MILP in `pulp` or `gurobipy` to validate on small instances against the published results.

### 3.3 Reporting and visualization

- Convergence plots (best cost vs. iteration) using `matplotlib`.
- Route-on-a-map plots for the live demo.
- Operator-effectiveness plots (selection probability vs. iteration) — the data is already in `result.history` for any run.
- Final report sections 4–7 (Implementation, Benchmark Comparison, Discussion, Conclusion) using the results tables from the benchmark runs.

### 3.4 Things to confirm with the IE side

- Is the **transfer-aware removal** definition we wrote (remove transferred requests whose realized cost exceeds threshold × best direct insertion cost) acceptable?
- The **adaptive penalty trigger** — at what cadence and by what factor should `λ` increase on persistent infeasibility?
- Are we OK with `cost_factor = 1.0` for all vehicles in the benchmark runs (i.e., a homogeneous fleet for the first comparison), or should the comparison run on a heterogeneous fleet?

---

## 4. References

- Lyu, Z., & Yu, A. J. (2023). The pickup and delivery problem with transshipments: Critical review of two existing models and a new formulation. *European Journal of Operational Research*, 305(1), 260–270.
- Ropke, S., & Pisinger, D. (2006). An adaptive large neighborhood search heuristic for the pickup and delivery problem with time windows. *Transportation Science*, 40(4), 455–472.
- Rais, A., Alvelos, F., & Carvalho, M. S. (2014). New mixed integer-programming model for the pickup-and-delivery problem with transshipment. *European Journal of Operational Research*, 235(3), 530–539.
