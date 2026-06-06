"""Solution representation.

A Solution holds:
  * vehicle_routes: for each vehicle k, an ordered list of node ids that starts
    at o(k) and ends at o'(k). Intermediate nodes are pickups, deliveries, and
    optionally transfer stations.
  * request_legs: for each request r, a list of Leg objects. Direct requests
    have a single leg; transferred requests have two legs sharing a transfer
    station node.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .instance import Instance


@dataclass
class Leg:
    """One leg of a request itinerary: r boards vehicle k at `board` and leaves at `alight`."""
    request_id: int
    vehicle_id: int
    board: int   # node id where the request is loaded onto the vehicle
    alight: int  # node id where the request is unloaded from the vehicle


@dataclass
class Solution:
    instance: Instance
    vehicle_routes: Dict[int, List[int]] = field(default_factory=dict)
    request_legs: Dict[int, List[Leg]] = field(default_factory=dict)
    # Requests not currently inserted into any route (the "request bank").
    unassigned: List[int] = field(default_factory=list)

    # ---------------- construction ----------------

    @classmethod
    def empty(cls, instance: Instance) -> "Solution":
        s = cls(instance=instance)
        for v in instance.vehicles:
            s.vehicle_routes[v.id] = [v.origin, v.destination]
        s.unassigned = [r.id for r in instance.requests]
        return s

    def clone(self) -> "Solution":
        # Routes, legs, and unassigned are mutable; instance is shared.
        new = Solution(instance=self.instance)
        new.vehicle_routes = {k: list(v) for k, v in self.vehicle_routes.items()}
        new.request_legs = {r: [copy.copy(l) for l in legs] for r, legs in self.request_legs.items()}
        new.unassigned = list(self.unassigned)
        return new

    # ---------------- queries ----------------

    def is_transferred(self, request_id: int) -> bool:
        return len(self.request_legs.get(request_id, [])) > 1

    def all_requests_assigned(self) -> bool:
        return not self.unassigned

    # ---------------- mutation: route operations ----------------

    def insert_pair(self, vehicle_id: int, pickup_node: int, pickup_pos: int,
                    delivery_node: int, delivery_pos: int) -> None:
        """Insert pickup at index `pickup_pos` and delivery at `delivery_pos` of the route.

        delivery_pos is interpreted *after* the pickup is inserted, so callers
        pass positions in the pre-insertion route assuming pickup_pos < delivery_pos.
        """
        route = self.vehicle_routes[vehicle_id]
        route.insert(pickup_pos, pickup_node)
        # +1 because the pickup just shifted everything right of pickup_pos.
        route.insert(delivery_pos + 1, delivery_node)

    def remove_request_from_routes(self, request_id: int) -> None:
        """Remove the pickup, delivery (and any transfer-leg endpoints exclusive to r)
        from the vehicle routes that currently serve r."""
        legs = self.request_legs.get(request_id, [])
        if not legs:
            return
        for leg in legs:
            route = self.vehicle_routes[leg.vehicle_id]
            self._remove_node_if_only_for_request(route, leg.board, request_id)
            self._remove_node_if_only_for_request(route, leg.alight, request_id)

    def _remove_node_if_only_for_request(self, route: List[int], node_id: int,
                                          request_id: int) -> None:
        """Remove a node from route if it is exclusively serving `request_id`.

        Pickup/delivery nodes are exclusive by definition. Transfer stations may
        be shared by other requests; remove only if no other leg uses this
        (vehicle, transfer) pair.
        """
        if node_id not in route:
            return
        node = self.instance.nodes[node_id]
        if node.type.value in ("pickup", "delivery"):
            route.remove(node_id)
            return
        if node.type.value == "transfer":
            # Find which vehicle this route belongs to.
            vehicle_id = next((v for v, r in self.vehicle_routes.items() if r is route), None)
            if vehicle_id is None:
                return
            # Keep the transfer node if any *other* leg uses it on this vehicle.
            other_use = any(
                leg.vehicle_id == vehicle_id and (leg.board == node_id or leg.alight == node_id)
                for r_id, legs in self.request_legs.items()
                for leg in legs
                if r_id != request_id
            )
            if not other_use:
                route.remove(node_id)
