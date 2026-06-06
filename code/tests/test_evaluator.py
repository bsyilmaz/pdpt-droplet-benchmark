"""Smoke tests for the Evaluator: cost calculation and feasibility checks."""
import pytest

from pdpt.evaluator import Evaluator
from pdpt.operators import greedy_initial_solution
import random


def test_evaluator_returns_nonneg_cost(tiny_pdpt):
    ev = Evaluator(tiny_pdpt)
    sol = greedy_initial_solution(tiny_pdpt, ev, random.Random(0))
    res = ev.evaluate(sol)
    assert res.base_cost >= 0
    assert isinstance(res.feasible, bool)


def test_evaluator_capacity_violation_detected(tiny_pdpt):
    """Forcing over-capacity must yield capacity_violation > 0."""
    ev = Evaluator(tiny_pdpt)
    # Set demand of one request above any single vehicle's capacity.
    tiny_pdpt.requests[0].demand = 1000.0
    sol = greedy_initial_solution(tiny_pdpt, ev, random.Random(0))
    res = ev.evaluate(sol)
    # Either the operator refused to assign (so unassigned>0) or capacity hit.
    assert res.unassigned_violation > 0 or res.capacity_violation > 0


def test_evaluator_pdptw_mode_enabled(tiny_pdptw):
    """When time windows are enabled, the evaluator records tw violations."""
    ev = Evaluator(tiny_pdptw, enable_time_windows=True)
    sol = greedy_initial_solution(tiny_pdptw, ev, random.Random(0))
    res = ev.evaluate(sol)
    # The field must exist and be a non-negative float.
    assert res.time_window_violation >= 0
