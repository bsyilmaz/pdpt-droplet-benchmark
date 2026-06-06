"""Instance I/O: JSON load/save plus a random-instance generator.

The JSON schema is intentionally simple so that benchmark instances from any
source (including the supplementary data of Lyu & Yu 2023, once we have it
in hand) can be transcribed into it without bespoke parsers per source.

JSON schema (top level):
{
  "name": "instance-name",
  "nodes": [
    {"id": 0, "type": "origin"|"destination"|"pickup"|"delivery"|"transfer",
     "x": 0.0, "y": 0.0,
     "tw_start": 0.0, "tw_end": 1e9, "service_time": 0.0}
  ],
  "vehicles": [
    {"id": 1, "origin": 0, "destination": 1, "capacity": 10.0,
     "cost_factor": 1.0}
  ],
  "requests": [
    {"id": 1, "pickup": 10, "delivery": 11, "demand": 3.0}
  ]
}
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Optional

from .instance import Instance, Node, NodeType, Request, Vehicle


# ============================================================
#                      JSON I/O
# ============================================================

def load_json(path: str | Path) -> Instance:
    data = json.loads(Path(path).read_text())
    nodes = {}
    for nd in data["nodes"]:
        nodes[nd["id"]] = Node(
            id=nd["id"],
            type=NodeType(nd["type"]),
            x=float(nd["x"]),
            y=float(nd["y"]),
            tw_start=float(nd.get("tw_start", 0.0)),
            tw_end=float(nd.get("tw_end", 1e9)),
            service_time=float(nd.get("service_time", 0.0)),
        )
    vehicles = [
        Vehicle(
            id=v["id"],
            origin=v["origin"],
            destination=v["destination"],
            capacity=float(v["capacity"]),
            cost_factor=float(v.get("cost_factor", 1.0)),
        )
        for v in data["vehicles"]
    ]
    requests = [
        Request(
            id=r["id"],
            pickup=r["pickup"],
            delivery=r["delivery"],
            demand=float(r["demand"]),
        )
        for r in data["requests"]
    ]
    return Instance(nodes=nodes, vehicles=vehicles, requests=requests)


def save_json(instance: Instance, path: str | Path, name: str = "") -> None:
    data = {
        "name": name,
        "nodes": [
            {
                "id": n.id,
                "type": n.type.value,
                "x": n.x,
                "y": n.y,
                "tw_start": n.tw_start,
                "tw_end": n.tw_end,
                "service_time": n.service_time,
            }
            for n in instance.nodes.values()
        ],
        "vehicles": [
            {
                "id": v.id,
                "origin": v.origin,
                "destination": v.destination,
                "capacity": v.capacity,
                "cost_factor": v.cost_factor,
            }
            for v in instance.vehicles
        ],
        "requests": [
            {
                "id": r.id,
                "pickup": r.pickup,
                "delivery": r.delivery,
                "demand": r.demand,
            }
            for r in instance.requests
        ],
    }
    Path(path).write_text(json.dumps(data, indent=2))


# ============================================================
#                  RANDOM INSTANCE GENERATOR
# ============================================================

def random_instance(num_requests: int = 8,
                     num_vehicles: int = 3,
                     num_transfers: int = 2,
                     area: float = 30.0,
                     vehicle_capacity: float = 15.0,
                     demand_range: tuple = (1.0, 6.0),
                     seed: Optional[int] = None) -> Instance:
    """Generate a synthetic PDP-T instance for stress-testing the algorithm.

    All vehicles share a single physical depot at the centre of the square but
    each vehicle has its own (origin, destination) node ids, mirroring the
    convention used by the benchmark instances of Lyu & Yu (2023).
    """
    rng = random.Random(seed)
    nodes: dict = {}
    next_id = 0

    def add(t: NodeType, x: float, y: float) -> int:
        nonlocal next_id
        nid = next_id
        next_id += 1
        nodes[nid] = Node(id=nid, type=t, x=x, y=y)
        return nid

    cx, cy = area / 2, area / 2
    vehicles = []
    for vi in range(num_vehicles):
        o = add(NodeType.ORIGIN, cx, cy)
        d = add(NodeType.DESTINATION, cx, cy)
        vehicles.append(Vehicle(
            id=vi + 1, origin=o, destination=d,
            capacity=vehicle_capacity,
        ))

    for _ in range(num_transfers):
        add(NodeType.TRANSFER, rng.uniform(0, area), rng.uniform(0, area))

    requests = []
    for ri in range(num_requests):
        p = add(NodeType.PICKUP, rng.uniform(0, area), rng.uniform(0, area))
        d = add(NodeType.DELIVERY, rng.uniform(0, area), rng.uniform(0, area))
        requests.append(Request(
            id=ri + 1, pickup=p, delivery=d,
            demand=rng.uniform(*demand_range),
        ))

    return Instance(nodes=nodes, vehicles=vehicles, requests=requests)
