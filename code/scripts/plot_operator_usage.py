"""Plot destroy/repair operator usage and acceptance rate over time.

Usage::

    python -m scripts.plot_operator_usage /tmp/hist.pkl --out figs/operators.png
"""

from __future__ import annotations

import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def _segment_counts(history, attr: str, segment: int):
    """Return (segment_starts, {operator_name: [count_per_segment]})."""
    by_op = defaultdict(list)
    n_segments = (len(history) + segment - 1) // segment
    op_names = sorted({getattr(log, attr) for log in history})
    for op in op_names:
        by_op[op] = [0] * n_segments
    for log in history:
        seg_idx = (log.iteration - 1) // segment
        by_op[getattr(log, attr)][seg_idx] += 1
    starts = [i * segment + 1 for i in range(n_segments)]
    return starts, by_op


def _segment_acceptance(history, segment: int):
    n_segments = (len(history) + segment - 1) // segment
    accepted = [0] * n_segments
    total = [0] * n_segments
    for log in history:
        seg_idx = (log.iteration - 1) // segment
        total[seg_idx] += 1
        if log.accepted:
            accepted[seg_idx] += 1
    starts = [i * segment + 1 for i in range(n_segments)]
    rates = [a / t if t > 0 else 0.0 for a, t in zip(accepted, total)]
    return starts, rates


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("history", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--segment", type=int, default=100,
                   help="Segment length in iterations (default 100).")
    args = p.parse_args()

    with open(args.history, "rb") as f:
        history = pickle.load(f)

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)

    # 1) Destroy usage stacked.
    starts, d_counts = _segment_counts(history, "destroy", args.segment)
    bottom = [0] * len(starts)
    for name, counts in d_counts.items():
        axes[0].bar(starts, counts, bottom=bottom, width=args.segment * 0.9,
                    label=name)
        bottom = [b + c for b, c in zip(bottom, counts)]
    axes[0].set_ylabel("destroy uses / segment")
    axes[0].legend(fontsize=8, loc="upper right", ncol=2)
    axes[0].grid(True, alpha=0.3)

    # 2) Repair usage stacked.
    starts, r_counts = _segment_counts(history, "repair", args.segment)
    bottom = [0] * len(starts)
    for name, counts in r_counts.items():
        axes[1].bar(starts, counts, bottom=bottom, width=args.segment * 0.9,
                    label=name)
        bottom = [b + c for b, c in zip(bottom, counts)]
    axes[1].set_ylabel("repair uses / segment")
    axes[1].legend(fontsize=8, loc="upper right", ncol=2)
    axes[1].grid(True, alpha=0.3)

    # 3) Acceptance rate per segment.
    starts, rates = _segment_acceptance(history, args.segment)
    axes[2].plot(starts, rates, marker="o", linewidth=1.2)
    axes[2].set_ylabel("acceptance rate")
    axes[2].set_xlabel("iteration")
    axes[2].set_ylim(0, 1.05)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("ALNS operator usage and acceptance rate")
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
