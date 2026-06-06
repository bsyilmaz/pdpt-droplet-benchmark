"""Plot the final solution as a 2D map: nodes by type + per-vehicle route.

Usage::

    python -m scripts.plot_routes /tmp/sol.pkl --out figs/routes.png
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt

from pdpt.instance import NodeType


NODE_STYLE = {
    NodeType.ORIGIN:       dict(marker="s", color="black",   label="depot (origin)"),
    NodeType.DESTINATION:  dict(marker="s", color="dimgray", label="depot (dest)"),
    NodeType.PICKUP:       dict(marker="^", color="tab:green", label="pickup"),
    NodeType.DELIVERY:     dict(marker="v", color="tab:red",   label="delivery"),
    NodeType.TRANSFER:     dict(marker="D", color="tab:purple", label="transfer"),
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("solution", type=Path,
                   help="Pickle from `main.py --save-solution`: (instance, solution).")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--title", type=str, default="Best solution routes")
    args = p.parse_args()

    with open(args.solution, "rb") as f:
        instance, solution = pickle.load(f)

    fig, ax = plt.subplots(figsize=(8, 7))

    # 1) Scatter nodes by type (one legend entry per type).
    seen_types = set()
    for node in instance.nodes.values():
        style = NODE_STYLE.get(node.type, dict(marker="o", color="gray", label="other"))
        label = style["label"] if node.type not in seen_types else None
        ax.scatter(node.x, node.y, marker=style["marker"], color=style["color"],
                   s=70, edgecolors="black", linewidths=0.6, label=label, zorder=3)
        seen_types.add(node.type)
        ax.annotate(str(node.id), (node.x, node.y), textcoords="offset points",
                    xytext=(5, 5), fontsize=7, alpha=0.7)

    # 2) Draw each vehicle's route as a colored polyline.
    cmap = plt.get_cmap("tab10")
    for idx, (vid, route) in enumerate(solution.vehicle_routes.items()):
        if len(route) < 2:
            continue
        xs = [instance.nodes[n].x for n in route]
        ys = [instance.nodes[n].y for n in route]
        ax.plot(xs, ys, "-", color=cmap(idx % 10), linewidth=1.6,
                label=f"vehicle {vid}", zorder=2, alpha=0.85)

    # 3) Highlight transfer legs (request itineraries with 2 legs) in dashed gray.
    for r_id, legs in solution.request_legs.items():
        if len(legs) < 2:
            continue
        for leg in legs:
            x0, y0 = instance.nodes[leg.board].x, instance.nodes[leg.board].y
            x1, y1 = instance.nodes[leg.alight].x, instance.nodes[leg.alight].y
            ax.plot([x0, x1], [y0, y1], "--", color="tab:purple",
                    linewidth=0.8, alpha=0.6, zorder=1)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(args.title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
