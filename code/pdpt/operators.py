"""Destroy and repair operators for the ALNS.

Implements:
    Initial solution
        - greedy_initial_solution (no transfers)
    Destroy
        - random_removal
        - worst_cost_removal
    Repair
        - greedy_insertion          (cheapest direct insertion)
        - regret_insertion(k)       (regret-k insertion, k = 2 by default)
        - transfer_aware_insertion  (two-leg insertion via transfer stations)

Operators conform to lightweight `DestroyOperator` / `RepairOperator` value
objects so they can be selected by the ALNS adaptive-weight machinery.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import partial
from typing import Callable, List, Optional, Tuple

from .evaluator import Evaluator
from .instance import Instance, NodeType, Request
from .solution import Leg, Solution


# ============================================================
#                    INITIAL SOLUTION
# ============================================================

def greedy_initial_solution(instance: Instance, evaluator: Evaluator,
                            rng: Optional[random.Random] = None) -> Solution:
    """Greedy cheapest-insertion (direct only). Unassignable requests go to the
    request bank for the ALNS to repair later."""
    rng = rng or random.Random()
    sol = Solution.empty(instance)

    requests = list(instance.requests)
    rng.shuffle(requests)
    sol.unassigned = []

    for req in requests:
        best = _best_direct_insertion(sol, evaluator, req)
        if best is None:
            sol.unassigned.append(req.id)
            continue
        vehicle_id, p_pos, d_pos, _ = best
        sol.insert_pair(vehicle_id, req.pickup, p_pos, req.delivery, d_pos)
        sol.request_legs[req.id] = [
            Leg(request_id=req.id, vehicle_id=vehicle_id,
                board=req.pickup, alight=req.delivery)
        ]
    return sol


# ------------------------------------------------------------
# Insertion primitives shared by all repair operators.
# ------------------------------------------------------------

def _best_direct_insertion(sol: Solution, evaluator: Evaluator,
                           req: Request
                           ) -> Optional[Tuple[int, int, int, float]]:
    """Cheapest feasible (vehicle, p_pos, d_pos, delta) for a direct insertion.

    Returns None if no feasible direct insertion exists.
    """
    best_delta = math.inf
    best: Optional[Tuple[int, int, int, float]] = None

    for vehicle in sol.instance.vehicles:
        route = sol.vehicle_routes[vehicle.id]
        n = len(route)
        for p_pos in range(1, n):
            for d_pos in range(p_pos, n):
                delta = _try_pair_insertion(sol, evaluator, vehicle.id, req,
                                            p_pos, d_pos)
                if delta is not None and delta < best_delta:
                    best_delta = delta
                    best = (vehicle.id, p_pos, d_pos, delta)
    return best


def _topk_direct_insertions(sol: Solution, evaluator: Evaluator,
                            req: Request, k: int
                            ) -> List[Tuple[int, int, int, float]]:
    """Return the top-k cheapest feasible direct insertions sorted by delta."""
    options: List[Tuple[int, int, int, float]] = []
    for vehicle in sol.instance.vehicles:
        route = sol.vehicle_routes[vehicle.id]
        n = len(route)
        for p_pos in range(1, n):
            for d_pos in range(p_pos, n):
                delta = _try_pair_insertion(sol, evaluator, vehicle.id, req,
                                            p_pos, d_pos)
                if delta is not None:
                    options.append((vehicle.id, p_pos, d_pos, delta))
    options.sort(key=lambda x: x[3])
    return options[:k]


def _try_pair_insertion(sol: Solution, evaluator: Evaluator, vehicle_id: int,
                        req: Request, p_pos: int, d_pos: int) -> Optional[float]:
    """Tentatively insert (pickup, delivery) for `req` and return the cost
    delta if feasible (no penalties), else None."""
    trial = sol.clone()
    trial.insert_pair(vehicle_id, req.pickup, p_pos, req.delivery, d_pos)
    trial.request_legs[req.id] = [
        Leg(request_id=req.id, vehicle_id=vehicle_id,
            board=req.pickup, alight=req.delivery)
    ]
    res_before = evaluator.evaluate(sol)
    res_after = evaluator.evaluate(trial)
    if not res_after.feasible:
        return None
    return res_after.base_cost - res_before.base_cost


# ============================================================
#                       DESTROY
# ============================================================

@dataclass
class DestroyOperator:
    name: str
    apply: Callable[[Solution, int, random.Random], None]


def random_removal(sol: Solution, q: int, rng: random.Random) -> None:
    """Remove `q` random assigned requests from the solution."""
    assigned = list(sol.request_legs.keys())
    if not assigned:
        return
    q = min(q, len(assigned))
    victims = rng.sample(assigned, q)
    for r_id in victims:
        sol.remove_request_from_routes(r_id)
        sol.request_legs.pop(r_id, None)
        sol.unassigned.append(r_id)


def worst_cost_removal(sol: Solution, q: int, rng: random.Random,
                       evaluator: Optional[Evaluator] = None) -> None:
    """Remove the `q` requests whose presence contributes the most to the
    base cost of the solution. Cost contribution is approximated by the
    drop in base cost when the request's pickup, delivery (and, for
    transferred requests, exclusive transfer leg endpoints) are removed.
    """
    assigned = list(sol.request_legs.keys())
    if not assigned:
        return
    q = min(q, len(assigned))
    if evaluator is None:
        # Lightweight fallback: rank by sum of arc lengths along the legs.
        scored = []
        for r_id in assigned:
            cost = 0.0
            for leg in sol.request_legs[r_id]:
                route = sol.vehicle_routes[leg.vehicle_id]
                try:
                    i = route.index(leg.board)
                    j = route.index(leg.alight)
                except ValueError:
                    continue
                vehicle = next(v for v in sol.instance.vehicles
                               if v.id == leg.vehicle_id)
                for a, b in zip(route[i:j], route[i + 1:j + 1]):
                    cost += sol.instance.arc_cost(vehicle, a, b)
            scored.append((cost, r_id))
    else:
        base_full = evaluator.evaluate(sol).base_cost
        scored = []
        for r_id in assigned:
            trial = sol.clone()
            trial.remove_request_from_routes(r_id)
            trial.request_legs.pop(r_id, None)
            base_without = evaluator.evaluate(trial).base_cost
            scored.append((base_full - base_without, r_id))

    scored.sort(reverse=True)  # largest contribution first
    victims = [r_id for _, r_id in scored[:q]]
    for r_id in victims:
        sol.remove_request_from_routes(r_id)
        sol.request_legs.pop(r_id, None)
        sol.unassigned.append(r_id)


def shaw_removal(sol: Solution, q: int, rng: random.Random,
                 instance: Instance, alpha: float = 0.5,
                 beta: float = 0.3, gamma: float = 0.2,
                 randomness: float = 4.0) -> None:
    """Shaw / Related removal (Ropke & Pisinger 2006, §4.2 adaptation).

    Pick a random seed request, then greedily remove the requests most similar
    to the seed by a weighted combination of pickup-distance, delivery-distance,
    time-window proximity, and demand difference. Selection is randomized via
    `rank ** randomness` to preserve diversity.
    """
    assigned = list(sol.request_legs.keys())
    if not assigned:
        return
    q = min(q, len(assigned))
    if q == 0:
        return

    requests_by_id = {r.id: r for r in instance.requests}
    nodes = instance.nodes

    # Normalisation factors (so each term is on roughly [0,1]).
    coords = [(n.x, n.y) for n in nodes.values()]
    if coords:
        max_d = max(math.hypot(a[0] - b[0], a[1] - b[1])
                    for a in coords for b in coords) or 1.0
    else:
        max_d = 1.0
    tw_starts = [n.tw_start for n in nodes.values() if n.tw_start < 1e8]
    max_tw = (max(tw_starts) - min(tw_starts)) if len(tw_starts) >= 2 else 1.0
    if max_tw <= 0:
        max_tw = 1.0
    max_dem = max((r.demand for r in instance.requests), default=1.0) or 1.0

    def relatedness(a_id: int, b_id: int) -> float:
        a = requests_by_id[a_id]
        b = requests_by_id[b_id]
        d_p = instance.distance(a.pickup, b.pickup) / max_d
        d_d = instance.distance(a.delivery, b.delivery) / max_d
        d_tw = (abs(nodes[a.pickup].tw_start - nodes[b.pickup].tw_start)
                + abs(nodes[a.delivery].tw_start - nodes[b.delivery].tw_start)) / max_tw
        d_dm = abs(a.demand - b.demand) / max_dem
        return alpha * (d_p + d_d) + beta * d_tw + gamma * d_dm

    seed = rng.choice(assigned)
    removed: List[int] = [seed]
    remaining = [r for r in assigned if r != seed]

    while len(removed) < q and remaining:
        ref = rng.choice(removed)
        scored = sorted(remaining, key=lambda r_id: relatedness(ref, r_id))
        idx = int(len(scored) * (rng.random() ** randomness))
        idx = min(idx, len(scored) - 1)
        chosen = scored[idx]
        removed.append(chosen)
        remaining.remove(chosen)

    for r_id in removed:
        sol.remove_request_from_routes(r_id)
        sol.request_legs.pop(r_id, None)
        sol.unassigned.append(r_id)


def route_removal(sol: Solution, q: int, rng: random.Random) -> None:
    """Pick a random vehicle and uninsert all requests it currently carries.
    If fewer than `q` requests are removed that way, sample additional vehicles
    in random order until the target is met or no requests remain."""
    assigned = list(sol.request_legs.keys())
    if not assigned:
        return
    q = min(q, len(assigned))

    vehicle_ids = [v.id for v in sol.instance.vehicles]
    rng.shuffle(vehicle_ids)

    removed: List[int] = []
    for vid in vehicle_ids:
        if len(removed) >= q:
            break
        # Requests with at least one leg on this vehicle.
        targets = [r_id for r_id, legs in sol.request_legs.items()
                   if any(l.vehicle_id == vid for l in legs)
                   and r_id not in removed]
        rng.shuffle(targets)
        for r_id in targets:
            if len(removed) >= q:
                break
            removed.append(r_id)

    for r_id in removed:
        sol.remove_request_from_routes(r_id)
        sol.request_legs.pop(r_id, None)
        sol.unassigned.append(r_id)


def transfer_aware_removal(sol: Solution, q: int, rng: random.Random,
                           evaluator: Optional[Evaluator] = None) -> None:
    """Target requests whose transferred itinerary is currently inefficient.

    For each transferred request, score by `current_two_leg_cost - best_direct_alt`
    on a clone with that request removed. Higher score → more wasteful transfer.
    If fewer than `q` transferred requests exist, the rest of the budget is filled
    by `worst_cost_removal` so the operator still removes exactly `q` when possible.
    """
    assigned = list(sol.request_legs.keys())
    if not assigned:
        return
    q = min(q, len(assigned))

    transferred = [r_id for r_id in assigned if sol.is_transferred(r_id)]
    scored: List[Tuple[float, int]] = []

    if transferred and evaluator is not None:
        base_full = evaluator.evaluate(sol).base_cost
        for r_id in transferred:
            req = next(r for r in sol.instance.requests if r.id == r_id)
            trial = sol.clone()
            trial.remove_request_from_routes(r_id)
            trial.request_legs.pop(r_id, None)
            base_without = evaluator.evaluate(trial).base_cost
            transfer_contribution = base_full - base_without
            direct = _best_direct_insertion(trial, evaluator, req)
            direct_cost = direct[3] if direct is not None else math.inf
            inefficiency = transfer_contribution - direct_cost
            scored.append((inefficiency, r_id))
    else:
        # Fallback: use raw arc-length sum of the two legs (no evaluator).
        for r_id in transferred:
            cost = 0.0
            for leg in sol.request_legs[r_id]:
                route = sol.vehicle_routes[leg.vehicle_id]
                try:
                    i = route.index(leg.board)
                    j = route.index(leg.alight)
                except ValueError:
                    continue
                vehicle = next(v for v in sol.instance.vehicles
                               if v.id == leg.vehicle_id)
                for a, b in zip(route[i:j], route[i + 1:j + 1]):
                    cost += sol.instance.arc_cost(vehicle, a, b)
            scored.append((cost, r_id))

    scored.sort(reverse=True)
    removed = [r_id for _, r_id in scored[:q]]

    if len(removed) < q:
        # Fill the remainder with worst-cost removal on the still-assigned set.
        remaining = [r for r in assigned if r not in removed]
        if remaining:
            partial = sol.clone()
            # Trim partial down to only the still-assigned requests so worst-cost
            # ranks them on the current solution.
            partial.request_legs = {r_id: sol.request_legs[r_id] for r_id in remaining}
            sub_q = q - len(removed)
            extra: List[int] = []
            if evaluator is not None:
                base = evaluator.evaluate(sol).base_cost
                ranking: List[Tuple[float, int]] = []
                for r_id in remaining:
                    trial = sol.clone()
                    trial.remove_request_from_routes(r_id)
                    trial.request_legs.pop(r_id, None)
                    ranking.append((base - evaluator.evaluate(trial).base_cost, r_id))
                ranking.sort(reverse=True)
                extra = [r_id for _, r_id in ranking[:sub_q]]
            else:
                rng.shuffle(remaining)
                extra = remaining[:sub_q]
            removed.extend(extra)

    for r_id in removed:
        sol.remove_request_from_routes(r_id)
        sol.request_legs.pop(r_id, None)
        sol.unassigned.append(r_id)


# Wrap worst_cost_removal so it matches the (sol, q, rng) signature used by
# the ALNS dispatcher; the evaluator is captured at registration time.
def _make_worst_cost(evaluator: Evaluator):
    def _apply(sol: Solution, q: int, rng: random.Random) -> None:
        worst_cost_removal(sol, q, rng, evaluator=evaluator)
    return _apply


def _make_shaw(instance: Instance):
    def _apply(sol: Solution, q: int, rng: random.Random) -> None:
        shaw_removal(sol, q, rng, instance=instance)
    return _apply


def _make_transfer_aware_removal(evaluator: Evaluator):
    def _apply(sol: Solution, q: int, rng: random.Random) -> None:
        transfer_aware_removal(sol, q, rng, evaluator=evaluator)
    return _apply


def build_destroy_operators(evaluator: Evaluator,
                            disable_transfer_aware: bool = False
                            ) -> List[DestroyOperator]:
    ops = [
        DestroyOperator(name="random_removal", apply=random_removal),
        DestroyOperator(name="worst_cost_removal",
                        apply=_make_worst_cost(evaluator)),
        DestroyOperator(name="shaw_removal",
                        apply=_make_shaw(evaluator.instance)),
        DestroyOperator(name="route_removal", apply=route_removal),
    ]
    if not disable_transfer_aware:
        ops.append(DestroyOperator(name="transfer_aware_removal",
                                   apply=_make_transfer_aware_removal(evaluator)))
    return ops


# ============================================================
#                         REPAIR
# ============================================================

@dataclass
class RepairOperator:
    name: str
    apply: Callable[[Solution, Evaluator, random.Random], None]


def greedy_insertion(sol: Solution, evaluator: Evaluator,
                     rng: random.Random) -> None:
    """Cheapest-feasible direct insertion, repeated until the bank is empty
    or no insertion is feasible."""
    remaining = list(sol.unassigned)
    rng.shuffle(remaining)
    sol.unassigned = []
    for r_id in remaining:
        req = next(r for r in sol.instance.requests if r.id == r_id)
        best = _best_direct_insertion(sol, evaluator, req)
        if best is None:
            sol.unassigned.append(r_id)
            continue
        vehicle_id, p_pos, d_pos, _ = best
        sol.insert_pair(vehicle_id, req.pickup, p_pos, req.delivery, d_pos)
        sol.request_legs[r_id] = [
            Leg(request_id=r_id, vehicle_id=vehicle_id,
                board=req.pickup, alight=req.delivery)
        ]


def regret_insertion(sol: Solution, evaluator: Evaluator,
                     rng: random.Random, k: int = 2) -> None:
    """Regret-k insertion (Ropke & Pisinger 2006).

    For each unassigned request, compute the cost of its best, 2nd-best, ...,
    k-th-best feasible direct insertion. The regret is sum_{i=2..k}(cost_i -
    cost_1). The request with the largest regret is inserted first; ties are
    broken by the lowest cost_1.
    """
    pending = list(sol.unassigned)
    rng.shuffle(pending)  # tie-break randomization
    sol.unassigned = []

    while pending:
        best_request: Optional[int] = None
        best_choice: Optional[Tuple[int, int, int, float]] = None
        best_regret = -math.inf
        unfittable: List[int] = []

        for r_id in pending:
            req = next(r for r in sol.instance.requests if r.id == r_id)
            options = _topk_direct_insertions(sol, evaluator, req, k)
            if not options:
                unfittable.append(r_id)
                continue
            cost_1 = options[0][3]
            regret = sum(opt[3] - cost_1 for opt in options[1:])
            # If only one option exists, regret = 0; treat lower cost as preferred.
            score = (regret, -cost_1)
            current_score = (best_regret, -best_choice[3] if best_choice else math.inf)
            if score > current_score:
                best_regret = regret
                best_request = r_id
                best_choice = options[0]

        if best_request is None or best_choice is None:
            sol.unassigned.extend(unfittable)
            sol.unassigned.extend(r_id for r_id in pending if r_id not in unfittable)
            return

        vehicle_id, p_pos, d_pos, _ = best_choice
        req = next(r for r in sol.instance.requests if r.id == best_request)
        sol.insert_pair(vehicle_id, req.pickup, p_pos, req.delivery, d_pos)
        sol.request_legs[best_request] = [
            Leg(request_id=best_request, vehicle_id=vehicle_id,
                board=req.pickup, alight=req.delivery)
        ]
        pending.remove(best_request)
        # unfittable requests stay in 'pending' since the route changed and
        # they may be insertable now -- but we exclude them from the iteration
        # we just finished.

    if not pending:
        return


def transfer_aware_insertion(sol: Solution, evaluator: Evaluator,
                             rng: random.Random) -> None:
    """For each unassigned request, evaluate both single-leg insertions and
    two-leg insertions through any transfer station (k1 picks up at p(r), drops
    at t; k2 picks up at t, delivers at d(r)). Pick the cheapest feasible
    option overall.

    Note: to keep the per-request cost manageable, this implementation requires
    that the transfer station is not yet present on either route used in the
    two-leg option. This avoids ambiguity about which visit serves the leg.
    """
    remaining = list(sol.unassigned)
    rng.shuffle(remaining)
    sol.unassigned = []

    transfers = sol.instance.transfer_stations
    vehicles = sol.instance.vehicles

    for r_id in remaining:
        req = next(r for r in sol.instance.requests if r.id == r_id)

        # --- Option A: best single-leg (direct) insertion ---
        direct = _best_direct_insertion(sol, evaluator, req)

        # --- Option B: best two-leg insertion through a transfer station ---
        best_two_leg: Optional[Tuple[float, int, int, int, int, int, int, int]] = None
        # Encoding: (delta, t, k1, p1_pos, d1_pos, k2, p2_pos, d2_pos)
        for t in transfers:
            for k1 in vehicles:
                if t in sol.vehicle_routes[k1.id]:
                    continue  # avoid duplicate-visit ambiguity in this scaffold
                for k2 in vehicles:
                    if k2.id == k1.id:
                        continue
                    if t in sol.vehicle_routes[k2.id]:
                        continue
                    delta = _try_two_leg_insertion(sol, evaluator, req, t,
                                                    k1.id, k2.id)
                    if delta is None:
                        continue
                    cost, p1, d1, p2, d2 = delta
                    cand = (cost, t, k1.id, p1, d1, k2.id, p2, d2)
                    if best_two_leg is None or cand[0] < best_two_leg[0]:
                        best_two_leg = cand

        # --- Choose cheaper option (or skip if neither is feasible) ---
        if direct is None and best_two_leg is None:
            sol.unassigned.append(r_id)
            continue

        choose_two_leg = (direct is None or
                          (best_two_leg is not None and best_two_leg[0] < direct[3]))

        if choose_two_leg and best_two_leg is not None:
            _, t, k1_id, p1_pos, d1_pos, k2_id, p2_pos, d2_pos = best_two_leg
            sol.insert_pair(k1_id, req.pickup, p1_pos, t, d1_pos)
            sol.insert_pair(k2_id, t, p2_pos, req.delivery, d2_pos)
            sol.request_legs[r_id] = [
                Leg(request_id=r_id, vehicle_id=k1_id,
                    board=req.pickup, alight=t),
                Leg(request_id=r_id, vehicle_id=k2_id,
                    board=t, alight=req.delivery),
            ]
        else:
            assert direct is not None
            vehicle_id, p_pos, d_pos, _ = direct
            sol.insert_pair(vehicle_id, req.pickup, p_pos, req.delivery, d_pos)
            sol.request_legs[r_id] = [
                Leg(request_id=r_id, vehicle_id=vehicle_id,
                    board=req.pickup, alight=req.delivery)
            ]


def _try_two_leg_insertion(sol: Solution, evaluator: Evaluator, req: Request,
                            t: int, k1_id: int, k2_id: int
                            ) -> Optional[Tuple[float, int, int, int, int]]:
    """Find the cheapest feasible two-leg insertion of request `req` through
    transfer station `t`, using vehicle `k1_id` for the first leg (pickup ->
    transfer) and `k2_id` for the second leg (transfer -> delivery).

    Returns (cost_delta, p1_pos, d1_pos, p2_pos, d2_pos) or None.
    """
    base_cost = evaluator.evaluate(sol).base_cost
    best: Optional[Tuple[float, int, int, int, int]] = None

    route1 = sol.vehicle_routes[k1_id]
    route2 = sol.vehicle_routes[k2_id]

    for p1 in range(1, len(route1)):
        for d1 in range(p1, len(route1)):
            for p2 in range(1, len(route2)):
                for d2 in range(p2, len(route2)):
                    trial = sol.clone()
                    trial.insert_pair(k1_id, req.pickup, p1, t, d1)
                    trial.insert_pair(k2_id, t, p2, req.delivery, d2)
                    trial.request_legs[req.id] = [
                        Leg(request_id=req.id, vehicle_id=k1_id,
                            board=req.pickup, alight=t),
                        Leg(request_id=req.id, vehicle_id=k2_id,
                            board=t, alight=req.delivery),
                    ]
                    res = evaluator.evaluate(trial)
                    if not res.feasible:
                        continue
                    delta = res.base_cost - base_cost
                    if best is None or delta < best[0]:
                        best = (delta, p1, d1, p2, d2)
    return best


def build_repair_operators(disable_transfer_aware: bool = False
                           ) -> List[RepairOperator]:
    ops = [
        RepairOperator(name="greedy_insertion", apply=greedy_insertion),
        RepairOperator(name="regret_2",
                       apply=lambda s, e, r: regret_insertion(s, e, r, k=2)),
        RepairOperator(name="regret_3",
                       apply=lambda s, e, r: regret_insertion(s, e, r, k=3)),
    ]
    if not disable_transfer_aware:
        ops.append(RepairOperator(name="transfer_aware_insertion",
                                  apply=transfer_aware_insertion))
    return ops
