"""Run the ALNS solver on every instance in a folder and write a CSV summary.

Usage::

    python -m scripts.run_benchmark --folder benchmarks/synthetic \
        --output results.csv --iterations 5000 --seed 42

The CSV has one row per instance:
    instance, n_req, n_veh, n_trans, initial_cost, best_cost, improvement_pct,
    runtime_s, feasible, n_unassigned, optimum_known, gap_pct
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from pdpt.alns import ALNS, ALNSParams
from pdpt.benchmark import iter_instances, load_known_optimum
from pdpt.evaluator import Evaluator


CSV_FIELDS = [
    "instance", "n_req", "n_veh", "n_trans",
    "initial_cost", "best_cost", "improvement_pct",
    "runtime_s", "feasible", "n_unassigned",
    "optimum_known", "gap_pct",
]


def run_one(name, instance, iterations: int, seed: int,
            time_windows: bool) -> dict:
    evaluator = Evaluator(instance, enable_time_windows=time_windows)
    params = ALNSParams(iterations=iterations, seed=seed)
    alns = ALNS(instance, evaluator, params)

    t0 = time.perf_counter()
    result = alns.run()
    runtime = time.perf_counter() - t0

    final_eval = evaluator.evaluate(result.best_solution)
    improvement = (100.0 * (1 - result.best_cost / result.initial_cost)
                   if result.initial_cost > 0 else 0.0)

    return {
        "instance": name,
        "n_req": len(instance.requests),
        "n_veh": len(instance.vehicles),
        "n_trans": len(instance.transfer_stations),
        "initial_cost": round(result.initial_cost, 4),
        "best_cost": round(result.best_cost, 4),
        "improvement_pct": round(improvement, 3),
        "runtime_s": round(runtime, 3),
        "feasible": final_eval.feasible,
        "n_unassigned": len(result.best_solution.unassigned),
        "optimum_known": "",
        "gap_pct": "",
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True,
                   help="Folder containing benchmark instance files (.json/.txt).")
    p.add_argument("--output", type=Path, required=True,
                   help="Path of the CSV summary to write.")
    p.add_argument("--iterations", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--time-windows", action="store_true",
                   help="Enable PDPTW-T mode (constraint C9).")
    p.add_argument("--known-optimum", type=Path, default=None,
                   help="Optional CSV mapping instance,optimum for gap reporting.")
    args = p.parse_args()

    optima = load_known_optimum(args.known_optimum) if args.known_optimum else {}

    rows = []
    for name, instance in iter_instances(args.folder):
        try:
            row = run_one(name, instance, args.iterations, args.seed,
                          args.time_windows)
        except NotImplementedError as e:
            print(f"[SKIP] {name}: {e}", file=sys.stderr)
            continue
        if name in optima:
            opt = optima[name]
            row["optimum_known"] = round(opt, 4)
            row["gap_pct"] = (round(100.0 * (row["best_cost"] - opt) / opt, 3)
                              if opt != 0 else "")
        rows.append(row)
        print(f"  {name}: best={row['best_cost']:.3f} "
              f"({row['improvement_pct']:.2f}% improvement, "
              f"{row['runtime_s']:.2f}s)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    if rows:
        mean_imp = sum(r["improvement_pct"] for r in rows) / len(rows)
        mean_rt = sum(r["runtime_s"] for r in rows) / len(rows)
        feasible_count = sum(1 for r in rows if r["feasible"])
        print()
        print(f"Summary: {len(rows)} instances, "
              f"{feasible_count} feasible, "
              f"mean improvement {mean_imp:.2f}%, "
              f"mean runtime {mean_rt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
