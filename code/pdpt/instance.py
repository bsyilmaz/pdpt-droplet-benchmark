"""Problem instance: nodes, vehicles, requests, and the cost/time matrices.

Notation matches the project's mathematical model:
    N = O union O' union P union D union T   (origins, destinations, pickups,
                                                deliveries, transfer stations)
    K = set of heterogeneous vehicles
    R = set of customer requests
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class NodeType(str, Enum):
    ORIGIN = "origin"            # vehicle origin depot, member of O
    DESTINATION = "destination"  # vehicle destination depot, member of O'
    PICKUP = "pickup"            # request pickup, member of P
    DELIVERY = "delivery"        # request delivery, member of D
    TRANSFER = "transfer"        # transfer station, member of T


@dataclass
class Node:
    id: int
    type: NodeType
    x: float
    y: float
    # Time window [a, b]; only used in PDPTW-T mode. Defaults are wide-open.
    tw_start: float = 0.0
    tw_end: float = 1e9
    # Service time at the node (defaults to 0).
    service_time: float = 0.0

    def __repr__(self) -> str:
        return f"Node(id={self.id}, type={self.type.value}, xy=({self.x},{self.y}))"


@dataclass
class Vehicle:
    id: int
    origin: int       # node id, must be a NodeType.ORIGIN
    destination: int  # node id, must be a NodeType.DESTINATION
    capacity: float
    # Per-unit travel cost multiplier (heterogeneous fleet); base cost is
    # Euclidean distance multiplied by this factor.
    cost_factor: float = 1.0


@dataclass
class Request:
    id: int
    pickup: int    # node id, must be a NodeType.PICKUP
    delivery: int  # node id, must be a NodeType.DELIVERY
    demand: float


@dataclass
class Instance:
    nodes: Dict[int, Node]
    vehicles: List[Vehicle]
    requests: List[Request]
    # Set when the instance is built. Distance is symmetric Euclidean by default.
    _dist: Dict[Tuple[int, int], float] = field(default_factory=dict)

    # ---------------- construction helpers ----------------

    def __post_init__(self) -> None:
        if not self._dist:
            self._build_distance_matrix()

    def _build_distance_matrix(self) -> None:
        ids = list(self.nodes.keys())
        for i in ids:
            ni = self.nodes[i]
            for j in ids:
                nj = self.nodes[j]
                self._dist[(i, j)] = math.hypot(ni.x - nj.x, ni.y - nj.y)

    # ---------------- queries ----------------

    @property
    def transfer_stations(self) -> List[int]:
        return [nid for nid, n in self.nodes.items() if n.type is NodeType.TRANSFER]

    def distance(self, i: int, j: int) -> float:
        return self._dist[(i, j)]

    def travel_time(self, i: int, j: int) -> float:
        # In this scaffold, travel time = Euclidean distance. Replace with the
        # benchmark's tau_ij when parsing real instances.
        return self._dist[(i, j)]

    def arc_cost(self, vehicle: Vehicle, i: int, j: int) -> float:
        """c_{ij}^k from the math model."""
        return vehicle.cost_factor * self._dist[(i, j)]

    def request_for_pickup(self, node_id: int) -> Optional[Request]:
        return next((r for r in self.requests if r.pickup == node_id), None)

    def request_for_delivery(self, node_id: int) -> Optional[Request]:
        return next((r for r in self.requests if r.delivery == node_id), None)
