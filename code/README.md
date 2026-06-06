# Transfer-Aware ALNS for PDP-T / PDPTW-T

Adaptive Large Neighborhood Search metaheuristic for the Pickup and Delivery
Problem with Transshipments, validated against the published Gurobi-MILP
optima of **Lyu and Yu (2023)**.

**Headline benchmark results (55 instances, 3 configurations):**

| Metric | Value |
|---|---|
| Feasible | **55 / 55** |
| Mean optimality gap | **0.91%** (median 0.00%, std 1.71%) |
| Exact optima found | **30 / 55 (55%)** |
| Transfer-aware operator firing | **2 instances** (K2-T2 and K3-T3) |
| Tukey outliers (1.5×IQR) | 3 / 55 |

**Coverage note.** 55 / 610 available instances (PDP-T 55 / 240 = 23%; PDPTW-T
0 / 360). The pipeline supports running the full PDP-T benchmark and the PDPTW-T
benchmark via `--plan full` and `--plan full-with-pdptw` (resume-safe; multi-session
on Colab free tier). Multi-seed robustness via `--seeds 42,1,7`. Paired ablation
of the transfer-aware operators via `--ablation`. See `Application_Report_v7_Addendum.docx`
for the full audit.

## Layout

```
code/
├── main.py                  CLI: tiny / random / JSON instance
├── pdpt/
│   ├── instance.py          Node / Vehicle / Request / Instance dataclasses
│   ├── solution.py          Solution = vehicle routes + request itineraries
│   ├── evaluator.py         Cost + feasibility (C1–C9)
│   ├── operators.py         Initial solution + 5 destroy + 4 repair operators
│   ├── alns.py              Main loop: SA acceptance + adaptive weights
│   ├── parser.py            JSON load/save + random-instance generator
│   └── benchmark.py         Folder iteration over instance files
├── examples/
│   └── tiny_instance.py     2 vehicles, 3 requests, 1 transfer station
├── scripts/
│   ├── run_lyu_benchmark.py    ⭐ End-to-end pipeline (5 plan presets + multi-seed + ablation)
│   ├── colab_notebook.ipynb    Ready-to-run notebook
│   ├── run_benchmark.py        Generic folder runner (writes CSV)
│   ├── plot_convergence.py     current_cost / best_cost vs iteration
│   ├── plot_operator_usage.py  Destroy / repair operator usage
│   └── plot_routes.py          2D node map + coloured route polylines
├── tests/                      Pytest suite: 11 tests across evaluator/operators/ALNS
├── requirements.txt
└── README.md
```

## Quick start

```bash
# Install (optional dependencies only)
pip install numpy matplotlib

# Smoke test on the built-in tiny instance (≈ 1 second)
python main.py
```

## Reproduce the v6 benchmark in one command

```bash
# Download the Mendeley dataset zip from
#   https://data.mendeley.com/datasets/w925jygjct/2
# Then:

python -m scripts.run_lyu_benchmark \
    --zip /path/to/w925jygjct-2.zip \
    --out-dir results/ \
    --plan default \
    --seeds 42
```

## Full coverage and robustness — flag reference

```bash
# Plan presets (resume-safe; CSV streaming):
#   --plan default           55 instances (~4 h)        v6 headline subset
#   --plan extended         120 instances (~10-12 h)    R5-R30 all configs
#   --plan full             240 instances (~24-48 h)    every PDP-T
#   --plan pdptw             16 instances (~1-2 h)      PDPTW-T sample
#   --plan full-with-pdptw  600 instances (~60-90 h)    everything available

# Multi-seed (each instance runs once per seed):
--seeds 42,1,7

# Ablation (disables the transfer-aware destroy + insertion operators):
--ablation

# Skip plot generation (useful for ablation/PDPTW passes that share a CSV):
--skip-plots
```

The summary printed at the end reports mean, median, standard deviation, IQR,
Tukey outlier count, per-instance seed spread, and the paired ablation delta
when both main and ablation rows are present in the CSV.

## Unit tests

```bash
pip install pytest
python -m pytest tests/ -v   # 11 tests, all pass in <1 second
```

This will:

1. Extract the zip into `results/raw_dataset/`.
2. Convert all 250 PDP-T `.txt` instances into our JSON schema.
3. Parse the 163 published Gurobi-MILP optima.
4. Run the **55-instance benchmark plan**: 25 × K2-T1 (sizes 5–15) + 15 × K2-T2 (sizes 5–10) + 15 × K3-T3 (sizes 5–10).
5. Stream every result to `results/lyu_results.csv` (resume-safe — re-running skips already-completed instances).
6. Print summary statistics aggregated by configuration.
7. Generate the three plots, preferring a transfer-firing instance for the route map.

Total runtime ≈ 4 hours on a Colab free CPU; substantially faster on a modern
local machine.

## Status

| Component | Status |
|---|---|
| Data classes (Instance, Solution, Leg) | ✅ |
| Evaluator (C1–C8; C9 behind a flag) | ✅ |
| Greedy initial solution | ✅ |
| ALNS main loop, SA acceptance, adaptive weights | ✅ |
| Random / Worst-Cost / Shaw / Route / Transfer-Aware destroy operators | ✅ |
| Greedy / Regret-2 / Regret-3 / Transfer-Aware insertion operators | ✅ |
| Adaptive penalty weights (segment-based λ adjustment) | ✅ |
| Benchmark runner with CSV output | ✅ |
| Convergence / operator-usage / route-map plots | ✅ |
| End-to-end Lyu benchmark pipeline (`run_lyu_benchmark.py`) | ✅ |
| 55-instance MILP-gap validation (mean 0.91%, 30 exact optima) | ✅ |
| Transfer-aware operator validated (R5-K3-T3-Q100-2, R10-K2-T2-Q100-0) | ✅ |
| PDPTW-T benchmark | future work |

## Run the CLI on a single instance

```bash
# Built-in tiny example
python main.py

# Random instance
python main.py --random --num-requests 10 --instance-seed 7

# A Lyu instance (after running run_lyu_benchmark.py once to generate JSON)
python main.py --instance results/real_pdpt_json/PDPT-R10-K2-T2-Q100-0.json \
               --iterations 2000 --seed 42

# Time-windowed (PDPTW-T) mode
python main.py --instance path/to/pdptw.json --time-windows
```

## Generating plots after a single run

```bash
python main.py --random --num-requests 10 \
    --save-history /tmp/hist.pkl --save-solution /tmp/sol.pkl
python -m scripts.plot_convergence    /tmp/hist.pkl --out figs/convergence.png
python -m scripts.plot_operator_usage /tmp/hist.pkl --out figs/operators.png
python -m scripts.plot_routes         /tmp/sol.pkl  --out figs/routes.png
```

## Implementation references

- Lyu, Z., & Yu, A. J. (2023). The pickup and delivery problem with transshipments. *EJOR* 305(1), 260–270. Dataset: Mendeley Data, doi 10.17632/w925jygjct.2.
- Ropke, S., & Pisinger, D. (2006). An adaptive large neighborhood search heuristic for the PDPTW. *Transportation Science* 40(4), 455–472.
- Sampaio, A., Savelsbergh, M., Veelenturf, L., & Van Woensel, T. (2020). Delivery systems with crowd-sourced drivers. *Networks* 76(2), 232–255.
