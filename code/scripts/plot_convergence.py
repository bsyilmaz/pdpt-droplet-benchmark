"""Plot ALNS convergence (current vs best cost) from a saved history pickle.

Usage::

    python -m scripts.plot_convergence /tmp/hist.pkl --out figs/convergence.png
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("history", type=Path,
                   help="Pickle produced by `main.py --save-history`.")
    p.add_argument("--out", type=Path, required=True,
                   help="Output image path (e.g. figs/convergence.png).")
    p.add_argument("--title", type=str, default="ALNS convergence")
    args = p.parse_args()

    with open(args.history, "rb") as f:
        history = pickle.load(f)

    iters = [log.iteration for log in history]
    current = [log.current_cost for log in history]
    best = [log.best_cost for log in history]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(iters, current, label="current", alpha=0.45, linewidth=0.9)
    ax.plot(iters, best, label="best", linewidth=1.6)
    ax.set_xlabel("iteration")
    ax.set_ylabel("cost")
    ax.set_title(args.title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
