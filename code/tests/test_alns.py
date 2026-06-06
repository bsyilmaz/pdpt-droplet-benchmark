"""End-to-end ALNS smoke tests, including reproducibility and ablation."""
import pytest

from pdpt.alns import ALNS, ALNSParams
from pdpt.evaluator import Evaluator


def _run(inst, *, iterations=50, seed=42, disable_transfer_aware=False,
         enable_tw=False):
    ev = Evaluator(inst, enable_time_windows=enable_tw)
    params = ALNSParams(iterations=iterations, seed=seed,
                        disable_transfer_aware=disable_transfer_aware)
    return ALNS(inst, ev, params).run()


def test_alns_completes(tiny_pdpt):
    res = _run(tiny_pdpt)
    assert res.best_cost > 0
    assert res.best_cost <= res.initial_cost + 1e-6
    assert len(res.history) > 0


def test_alns_reproducible_with_same_seed(tiny_pdpt):
    a = _run(tiny_pdpt, iterations=100, seed=123)
    b = _run(tiny_pdpt, iterations=100, seed=123)
    assert abs(a.best_cost - b.best_cost) < 1e-9


def test_alns_different_seeds_can_differ(tiny_pdpt):
    a = _run(tiny_pdpt, iterations=100, seed=1)
    b = _run(tiny_pdpt, iterations=100, seed=2)
    # Not strictly different (tiny instance), but at least both finished.
    assert a.best_cost > 0 and b.best_cost > 0


def test_ablation_run_completes(tiny_pdpt):
    """Disable transfer-aware operators; ALNS must still produce a feasible
    solution with the remaining 4 destroy + 3 repair set."""
    res = _run(tiny_pdpt, iterations=50, disable_transfer_aware=True)
    assert res.best_cost > 0
    assert res.best_cost <= res.initial_cost + 1e-6


def test_pdptw_mode_runs(tiny_pdptw):
    """Time-window mode end-to-end smoke test."""
    res = _run(tiny_pdptw, iterations=50, enable_tw=True)
    assert res.best_cost > 0
