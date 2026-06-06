"""CLI entry point.

Modes:
    (default)               Use the built-in tiny instance.
    --instance PATH.json    Load an instance from a JSON file (see pdpt.parser).
    --random                Generate a random instance (size flags below).
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from examples.tiny_instance import build as build_tiny
from pdpt.alns import ALNS, ALNSParams
from pdpt.evaluator import Evaluator
from pdpt.parser import load_json, random_instance, save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--instance", type=str, default=None,
                     help="Path to a JSON instance file.")
    src.add_argument("--random", action="store_true",
                     help="Generate a random instance instead of using the tiny built-in one.")
    parser.add_argument("--num-requests", type=int, default=8)
    parser.add_argument("--num-vehicles", type=int, default=3)
    parser.add_argument("--num-transfers", type=int, default=2)
    parser.add_argument("--instance-seed", type=int, default=0,
                        help="Seed for the random-instance generator.")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for the ALNS run (separate from --instance-seed).")
    parser.add_argument("--time-windows", action="store_true",
                        help="Enable PDPTW-T mode (constraint C9).")
    parser.add_argument("--verbose", action="store_true",
                        help="Print every accepted improvement.")
    parser.add_argument("--save-history", type=Path, default=None,
                        help="Pickle the iteration history at this path.")
    parser.add_argument("--save-solution", type=Path, default=None,
                        help="Pickle (instance, best_solution) at this path.")
    parser.add_argument("--save-instance", type=Path, default=None,
                        help="Save the input instance as JSON at this path.")
    args = parser.parse_args()

    if args.instance is not None:
        instance = load_json(args.instance)
        source = f"JSON file {args.instance}"
    elif args.random:
        instance = random_instance(
            num_requests=args.num_requests,
            num_vehicles=args.num_vehicles,
            num_transfers=args.num_transfers,
            seed=args.instance_seed,
        )
        source = (f"random ({args.num_requests} requests, "
                  f"{args.num_vehicles} vehicles, "
                  f"{args.num_transfers} transfers, seed={args.instance_seed})")
    else:
        instance = build_tiny()
        source = "built-in tiny instance"

    print(f"Instance: {source}")
    print(f"  nodes={len(instance.nodes)} "
          f"vehicles={len(instance.vehicles)} "
          f"requests={len(instance.requests)} "
          f"transfers={len(instance.transfer_stations)}")
    print()

    evaluator = Evaluator(instance, enable_time_windows=args.time_windows)
    params = ALNSParams(iterations=args.iterations, seed=args.seed)
    alns = ALNS(instance, evaluator, params)
    result = alns.run()

    print(f"Initial cost : {result.initial_cost:10.3f}")
    print(f"Best cost    : {result.best_cost:10.3f}")
    if result.initial_cost > 0:
        improvement = 100 * (1 - result.best_cost / result.initial_cost)
    else:
        improvement = 0.0
    print(f"Improvement  : {result.initial_cost - result.best_cost:10.3f}"
          f"  ({improvement:.2f}%)")
    print()
    print("Best routes:")
    for vid, route in result.best_solution.vehicle_routes.items():
        print(f"  vehicle {vid}: {route}")
    print()
    print("Request itineraries:")
    for r_id, legs in result.best_solution.request_legs.items():
        legs_str = " -> ".join(f"v{l.vehicle_id}[{l.board}->{l.alight}]"
                                for l in legs)
        kind = "transfer" if len(legs) > 1 else "direct"
        print(f"  request {r_id} [{kind}]: {legs_str}")
    if result.best_solution.unassigned:
        print(f"\nUnassigned requests: {result.best_solution.unassigned}")

    if args.verbose:
        print("\nFirst 20 iterations:")
        for log in result.history[:20]:
            print(f"  it={log.iteration:4d} curr={log.current_cost:9.3f} "
                  f"best={log.best_cost:9.3f} accepted={log.accepted} "
                  f"feasible={log.feasible} {log.destroy:>20s}/{log.repair}")

    if args.save_instance is not None:
        args.save_instance.parent.mkdir(parents=True, exist_ok=True)
        save_json(instance, args.save_instance)
        print(f"\nWrote instance JSON: {args.save_instance}")

    if args.save_history is not None:
        args.save_history.parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_history, "wb") as f:
            pickle.dump(result.history, f)
        print(f"Wrote history pickle: {args.save_history}")

    if args.save_solution is not None:
        args.save_solution.parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_solution, "wb") as f:
            pickle.dump((instance, result.best_solution), f)
        print(f"Wrote solution pickle: {args.save_solution}")


if __name__ == "__main__":
    main()
