"""Cost and feasibility evaluation for a Solution.

Implements the constraints from the project's mathematical model:
    (C1)-(C2)  vehicle flow at depots and intermediate nodes (implicit in the
               Solution representation: each route is depot -> ... -> depot)
    (C3)-(C4)  request flow / linking (implicit: each request has 1 or 2 legs)
    (C5)       capacity
    (C6)       pickup before delivery (per vehicle, also enforced for transfer
               legs: pickup on k1 before transfer, transfer before delivery on k2)
    (C7)       subtour elimination (implicit: routes are linear lists)
    (C8)       transfer synchronization: dropping vehicle arrives at transfer
               station before picking-up vehicle
    (C9)       time windows (PDPTW-T mode)

The total evaluated cost is base_cost + sum(lambda_i * violation_i).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .instance import Instance, NodeType, Vehicle
from .solution import Solution


@dataclass
class EvaluationResult:
    base_cost: float
    capacity_violation: float
    precedence_violation: float
    sync_violation: float
    time_window_violation: float
    unassigned_violation: float
    feasible: bool

    def total_cost(self, lambdas: Dict[str, float]) -> float:
        return (
            self.base_cost
            + lambdas.get("capacity", 0.0) * self.capacity_violation
            + lambdas.get("precedence", 0.0) * self.precedence_violation
            + lambdas.get("sync", 0.0) * self.sync_violation
            + lambdas.get("time_window", 0.0) * self.time_window_violation
            + lambdas.get("unassigned", 0.0) * self.unassigned_violation
        )


class Evaluator:
    """Compute base cost and constraint violations for a Solution.

    `enable_time_windows` toggles PDPTW-T mode (constraint C9).
    """

    def __init__(self, instance: Instance, enable_time_windows: bool = False) -> None:
        self.instance = instance
        self.enable_tw = enable_time_windows

    # ---------------- public entry point ----------------

    def evaluate(self, solution: Solution) -> EvaluationResult:
        base = self._compute_base_cost(solution)
        cap = self._capacity_violation(solution)
        prec = self._precedence_violation(solution)
        sync = self._sync_violation(solution)
        tw = self._time_window_violation(solution) if self.enable_tw else 0.0
        unassigned_pen = float(len(solution.unassigned))

        feasible = (cap == 0 and prec == 0 and sync == 0
                    and tw == 0 and unassigned_pen == 0)
        return EvaluationResult(
            base_cost=base,
            capacity_violation=cap,
            precedence_violation=prec,
            sync_violation=sync,
            time_window_violation=tw,
            unassigned_violation=unassigned_pen,
            feasible=feasible,
        )

    # ---------------- (objective) base cost ----------------

    def _compute_base_cost(self, solution: Solution) -> float:
        total = 0.0
        for vehicle in self.instance.vehicles:
            route = solution.vehicle_routes[vehicle.id]
            for i, j in zip(route, route[1:]):
                total += self.instance.arc_cost(vehicle, i, j)
        return total

    # ---------------- (C5) capacity ----------------

    def _capacity_violation(self, solution: Solution) -> float:
        """Sum of overflow on each arc that exceeds vehicle capacity."""
        viol = 0.0
        for vehicle in self.instance.vehicles:
            route = solution.vehicle_routes[vehicle.id]
            load_on_arc = self._load_profile(solution, vehicle, route)
            for arc_load in load_on_arc:
                if arc_load > vehicle.capacity:
                    viol += arc_load - vehicle.capacity
        return viol

    def _load_profile(self, solution: Solution, vehicle: Vehicle,
                      route: List[int]) -> List[float]:
        """Return per-arc load on the route by walking it and applying +q on
        boarding nodes and -q on alighting nodes for every leg using this vehicle."""
        # board_at[node_id] = total demand boarded; alight_at[node_id] = total alighted.
        board_at: Dict[int, float] = {}
        alight_at: Dict[int, float] = {}
        for legs in solution.request_legs.values():
            for leg in legs:
                if leg.vehicle_id != vehicle.id:
                    continue
                req = next(r for r in self.instance.requests if r.id == leg.request_id)
                board_at[leg.board] = board_at.get(leg.board, 0.0) + req.demand
                alight_at[leg.alight] = alight_at.get(leg.alight, 0.0) + req.demand

        load = 0.0
        loads_on_arc = []
        for idx, node in enumerate(route):
            load += board_at.get(node, 0.0)
            load -= alight_at.get(node, 0.0)
            if idx < len(route) - 1:  # arc from this node to the next
                loads_on_arc.append(load)
        return loads_on_arc

    # ---------------- (C6) pickup-before-delivery / leg ordering ----------------

    def _precedence_violation(self, solution: Solution) -> float:
        viol = 0.0
        for legs in solution.request_legs.values():
            for leg in legs:
                route = solution.vehicle_routes[leg.vehicle_id]
                try:
                    i_board = route.index(leg.board)
                    i_alight = route.index(leg.alight)
                except ValueError:
                    viol += 1.0  # missing endpoint — count as one violation
                    continue
                if i_board >= i_alight:
                    viol += 1.0
            # If two legs (transfer), the alight of leg1 == board of leg2 and they
            # are by definition at the same transfer station; nothing extra here.
        return viol

    # ---------------- (C8) transfer synchronization ----------------

    def _sync_violation(self, solution: Solution) -> float:
        """For every transferred request, the dropping vehicle must reach the
        transfer node no later than the picking-up vehicle (using travel-time
        based arrival times computed by walking each route from its origin)."""
        if not solution.request_legs:
            return 0.0
        arrival_times = self._arrival_times(solution)
        viol = 0.0
        for r_id, legs in solution.request_legs.items():
            if len(legs) < 2:
                continue
            transfer_node = legs[0].alight
            if transfer_node != legs[1].board:
                raise ValueError(
                    f"Inconsistent transfer legs for request {r_id}: "
                    f"leg1 alights at {transfer_node} but leg2 boards at {legs[1].board}"
                )
            t_drop = arrival_times[(legs[0].vehicle_id, transfer_node, "arrive")]
            t_pick = arrival_times[(legs[1].vehicle_id, transfer_node, "arrive")]
            if t_drop > t_pick:
                viol += t_drop - t_pick
        return viol

    # ---------------- (C9) time windows ----------------

    def _time_window_violation(self, solution: Solution) -> float:
        viol = 0.0
        arrival_times = self._arrival_times(solution)
        for vehicle in self.instance.vehicles:
            for node in solution.vehicle_routes[vehicle.id]:
                t = arrival_times[(vehicle.id, node, "arrive")]
                n = self.instance.nodes[node]
                if t < n.tw_start:
                    # Waiting is allowed (no penalty) — service can start at tw_start.
                    pass
                elif t > n.tw_end:
                    viol += t - n.tw_end
        return viol

    # ---------------- helper: arrival times by simple route-walk ----------------

    def _arrival_times(self, solution: Solution) -> Dict[Tuple[int, int, str], float]:
        """Compute arrival time at every (vehicle, node-occurrence) by walking
        the route. Waiting is allowed when arriving early at a time-windowed node."""
        out: Dict[Tuple[int, int, str], float] = {}
        for vehicle in self.instance.vehicles:
            route = solution.vehicle_routes[vehicle.id]
            t = self.instance.nodes[route[0]].tw_start  # depart at the earliest allowed
            out[(vehicle.id, route[0], "arrive")] = t
            for i, j in zip(route, route[1:]):
                # leave i (after waiting + service)
                node_i = self.instance.nodes[i]
                start_service = max(t, node_i.tw_start)
                depart_i = start_service + node_i.service_time
                t = depart_i + self.instance.travel_time(i, j)
                out[(vehicle.id, j, "arrive")] = t
        return out
