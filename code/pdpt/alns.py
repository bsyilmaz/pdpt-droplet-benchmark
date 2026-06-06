"""Adaptive Large Neighborhood Search main loop.

Implements:
  * Simulated-annealing acceptance with calibrated initial temperature.
  * Adaptive operator weights updated every `segment_length` iterations using
    the Ropke & Pisinger (2006) scheme:  w_i <- (1-rho)*w_i + rho*(pi_i/theta_i).
  * Adaptive penalty weights: per-constraint lambdas are scaled up when the
    candidate keeps violating that constraint across a segment, and down when
    feasibility is consistently maintained.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .evaluator import Evaluator
from .instance import Instance
from .operators import (
    DestroyOperator, RepairOperator,
    build_destroy_operators, build_repair_operators,
    greedy_initial_solution,
)
from .solution import Solution


@dataclass
class ALNSParams:
    iterations: int = 5_000
    q_min_frac: float = 0.10
    q_max_frac: float = 0.40
    cooling: float = 0.99975
    reaction: float = 0.10            # rho in the weight update
    segment_length: int = 100
    sigma_best: float = 33.0          # reward for new global best
    sigma_better: float = 13.0        # reward for new improving (vs. current)
    sigma_accepted: float = 9.0       # reward for accepted but non-improving
    initial_temp_pct: float = 0.05    # 5% worsening accepted at p=0.5 initially
    seed: Optional[int] = None
    lambdas: Dict[str, float] = field(default_factory=lambda: {
        "capacity": 100.0, "precedence": 100.0,
        "sync": 100.0, "time_window": 100.0, "unassigned": 100.0,
    })
    # Adaptive penalty parameters (per-constraint).
    adaptive_penalty: bool = True
    penalty_grow: float = 1.5         # multiplier when violation rate > threshold
    penalty_shrink: float = 0.9       # multiplier when violation rate == 0
    penalty_threshold: float = 0.5    # segment infeasibility share to grow at
    penalty_min: float = 10.0
    penalty_max: float = 10_000.0
    # Ablation: disable the transfer-aware destroy + insertion operators.
    # Falls back to 4 destroy (random, worst_cost, shaw, route) + 3 repair
    # (greedy, regret-2, regret-3). Used to quantify the novelty's contribution.
    disable_transfer_aware: bool = False


@dataclass
class IterationLog:
    iteration: int
    current_cost: float
    best_cost: float
    accepted: bool
    feasible: bool
    destroy: str
    repair: str


@dataclass
class ALNSResult:
    best_solution: Solution
    best_cost: float
    initial_cost: float
    history: List[IterationLog]


# ----------------------------------------------------------------
#                       ALNS implementation
# ----------------------------------------------------------------

class ALNS:
    def __init__(self, instance: Instance, evaluator: Evaluator,
                 params: ALNSParams = ALNSParams()) -> None:
        self.instance = instance
        self.evaluator = evaluator
        self.params = params
        self.rng = random.Random(params.seed)

        self.destroy_ops: List[DestroyOperator] = build_destroy_operators(
            evaluator, disable_transfer_aware=params.disable_transfer_aware)
        self.repair_ops: List[RepairOperator] = build_repair_operators(
            disable_transfer_aware=params.disable_transfer_aware)
        self.w_d = [1.0] * len(self.destroy_ops)
        self.w_r = [1.0] * len(self.repair_ops)
        self.score_d = [0.0] * len(self.destroy_ops)
        self.score_r = [0.0] * len(self.repair_ops)
        self.use_d = [0] * len(self.destroy_ops)
        self.use_r = [0] * len(self.repair_ops)

        # Mutable copy of lambdas so adaptive penalty can scale them in-place.
        self.lambdas: Dict[str, float] = dict(params.lambdas)
        # Per-constraint segment counters: hits = iterations where violation>0,
        # total = iterations in the segment. Reset every segment_length steps.
        self._penalty_keys = ("capacity", "precedence", "sync",
                              "time_window", "unassigned")
        self._penalty_hits: Dict[str, int] = {k: 0 for k in self._penalty_keys}
        self._penalty_total: int = 0

    # ----------------- main loop -----------------

    def run(self) -> ALNSResult:
        sol = greedy_initial_solution(self.instance, self.evaluator, self.rng)
        cost_initial = self._cost(sol)
        best = sol.clone()
        best_cost = cost_initial

        # Calibrate SA temperature so a 5% worsening is accepted at p=0.5 initially.
        T = -self.params.initial_temp_pct * abs(cost_initial) / math.log(0.5)

        history: List[IterationLog] = []
        n_req = len(self.instance.requests)

        current = sol
        current_cost = cost_initial

        for it in range(1, self.params.iterations + 1):
            d_idx = self._choose(self.w_d)
            r_idx = self._choose(self.w_r)
            d_op = self.destroy_ops[d_idx]
            r_op = self.repair_ops[r_idx]

            self.use_d[d_idx] += 1
            self.use_r[r_idx] += 1

            q = max(1, self.rng.randint(
                int(self.params.q_min_frac * n_req),
                max(int(self.params.q_max_frac * n_req), 1),
            ))

            cand = current.clone()
            d_op.apply(cand, q, self.rng)
            r_op.apply(cand, self.evaluator, self.rng)

            cand_eval = self.evaluator.evaluate(cand)
            cand_cost = (cand_eval.base_cost
                         + sum(self.lambdas.get(k, 0.0) * v
                               for k, v in self._violations(cand_eval).items()))
            self._record_violations(cand_eval)

            accepted = False
            reward = 0.0
            if cand_eval.feasible and cand_cost < best_cost:
                best = cand.clone()
                best_cost = cand_cost
                current = cand
                current_cost = cand_cost
                accepted = True
                reward = self.params.sigma_best
            elif cand_cost < current_cost:
                current = cand
                current_cost = cand_cost
                accepted = True
                reward = self.params.sigma_better
            elif self._sa_accept(cand_cost, current_cost, T):
                current = cand
                current_cost = cand_cost
                accepted = True
                reward = self.params.sigma_accepted

            self.score_d[d_idx] += reward
            self.score_r[r_idx] += reward

            T *= self.params.cooling

            history.append(IterationLog(
                iteration=it, current_cost=current_cost, best_cost=best_cost,
                accepted=accepted, feasible=cand_eval.feasible,
                destroy=d_op.name, repair=r_op.name,
            ))

            if it % self.params.segment_length == 0:
                self._update_weights()
                if self.params.adaptive_penalty:
                    self._update_penalties()

        return ALNSResult(best_solution=best, best_cost=best_cost,
                          initial_cost=cost_initial, history=history)

    # ----------------- helpers -----------------

    def _cost(self, sol: Solution) -> float:
        res = self.evaluator.evaluate(sol)
        return res.total_cost(self.lambdas)

    def _violations(self, res) -> Dict[str, float]:
        return {
            "capacity": res.capacity_violation,
            "precedence": res.precedence_violation,
            "sync": res.sync_violation,
            "time_window": res.time_window_violation,
            "unassigned": res.unassigned_violation,
        }

    def _record_violations(self, res) -> None:
        self._penalty_total += 1
        for k, v in self._violations(res).items():
            if v > 0:
                self._penalty_hits[k] += 1

    def _update_penalties(self) -> None:
        if self._penalty_total == 0:
            return
        for k in self._penalty_keys:
            rate = self._penalty_hits[k] / self._penalty_total
            current = self.lambdas.get(k, 100.0)
            if rate > self.params.penalty_threshold:
                self.lambdas[k] = min(current * self.params.penalty_grow,
                                      self.params.penalty_max)
            elif rate == 0.0:
                self.lambdas[k] = max(current * self.params.penalty_shrink,
                                      self.params.penalty_min)
        self._penalty_hits = {k: 0 for k in self._penalty_keys}
        self._penalty_total = 0

    def _sa_accept(self, cand: float, curr: float, T: float) -> bool:
        if T <= 1e-12:
            return False
        delta = cand - curr
        return self.rng.random() < math.exp(-delta / T)

    def _choose(self, weights: List[float]) -> int:
        s = sum(weights)
        if s <= 0:
            return self.rng.randrange(len(weights))
        x = self.rng.random() * s
        acc = 0.0
        for i, w in enumerate(weights):
            acc += w
            if x <= acc:
                return i
        return len(weights) - 1

    def _update_weights(self) -> None:
        rho = self.params.reaction
        for i in range(len(self.w_d)):
            if self.use_d[i] > 0:
                self.w_d[i] = (1 - rho) * self.w_d[i] + rho * (self.score_d[i] / self.use_d[i])
            self.score_d[i] = 0.0
            self.use_d[i] = 0
        for i in range(len(self.w_r)):
            if self.use_r[i] > 0:
                self.w_r[i] = (1 - rho) * self.w_r[i] + rho * (self.score_r[i] / self.use_r[i])
            self.score_r[i] = 0.0
            self.use_r[i] = 0
