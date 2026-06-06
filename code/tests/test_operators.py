"""Smoke tests for destroy + repair operators, and the ablation switch."""
import random

import pytest

from pdpt.evaluator import Evaluator
from pdpt.operators import (
    build_destroy_operators, build_repair_operators,
    greedy_initial_solution,
)


def test_full_operator_set_size(tiny_pdpt):
    ev = Evaluator(tiny_pdpt)
    destroy = build_destroy_operators(ev)
    repair = build_repair_operators()
    assert len(destroy) == 5
    assert len(repair) == 4
    names_d = {o.name for o in destroy}
    names_r = {o.name for o in repair}
    assert "transfer_aware_removal" in names_d
    assert "transfer_aware_insertion" in names_r


def test_ablation_removes_transfer_aware(tiny_pdpt):
    ev = Evaluator(tiny_pdpt)
    destroy = build_destroy_operators(ev, disable_transfer_aware=True)
    repair = build_repair_operators(disable_transfer_aware=True)
    assert len(destroy) == 4
    assert len(repair) == 3
    names_d = {o.name for o in destroy}
    names_r = {o.name for o in repair}
    assert "transfer_aware_removal" not in names_d
    assert "transfer_aware_insertion" not in names_r


def test_destroy_then_repair_preserves_all_requests(tiny_pdpt):
    ev = Evaluator(tiny_pdpt)
    rng = random.Random(7)
    sol = greedy_initial_solution(tiny_pdpt, ev, rng)
    destroy = build_destroy_operators(ev)[0]   # random_removal
    repair = build_repair_operators()[0]       # greedy_insertion
    destroy.apply(sol, q=2, rng=rng)
    repair.apply(sol, ev, rng)
    # Every request must still be in the itinerary table.
    assert set(sol.request_legs.keys()) == {r.id for r in tiny_pdpt.requests}
