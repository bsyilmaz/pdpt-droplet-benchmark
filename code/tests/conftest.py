"""Shared fixtures: a tiny PDPT instance + a tiny PDPTW-T instance.

Both built in code, so the tests do not depend on the Mendeley zip.
"""
import sys
from pathlib import Path

# Make `pdpt` importable when pytest is run from the repo root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

from pdpt.instance import Instance, Node, NodeType, Request, Vehicle


def _build_tiny(with_time_windows: bool = False) -> Instance:
    """Two vehicles, three requests, one transfer station, R5-like layout."""
    inf = 1e9
    tw_close = 300.0 if with_time_windows else inf
    nodes_list = [
        Node(id=0, type=NodeType.ORIGIN,      x=0.0,  y=0.0,  tw_start=0, tw_end=inf),
        Node(id=1, type=NodeType.DESTINATION, x=0.0,  y=0.0,  tw_start=0, tw_end=inf),
        Node(id=2, type=NodeType.ORIGIN,      x=10.0, y=0.0,  tw_start=0, tw_end=inf),
        Node(id=3, type=NodeType.DESTINATION, x=10.0, y=0.0,  tw_start=0, tw_end=inf),
        Node(id=10, type=NodeType.PICKUP,   x=2.0, y=2.0, tw_start=0, tw_end=tw_close),
        Node(id=11, type=NodeType.DELIVERY, x=8.0, y=2.0, tw_start=0, tw_end=tw_close),
        Node(id=20, type=NodeType.PICKUP,   x=2.0, y=5.0, tw_start=0, tw_end=tw_close),
        Node(id=21, type=NodeType.DELIVERY, x=8.0, y=5.0, tw_start=0, tw_end=tw_close),
        Node(id=30, type=NodeType.PICKUP,   x=2.0, y=8.0, tw_start=0, tw_end=tw_close),
        Node(id=31, type=NodeType.DELIVERY, x=8.0, y=8.0, tw_start=0, tw_end=tw_close),
        Node(id=40, type=NodeType.TRANSFER, x=5.0, y=5.0, tw_start=0, tw_end=inf),
    ]
    vehicles = [
        Vehicle(id=1, origin=0, destination=1, capacity=20.0, cost_factor=1.0),
        Vehicle(id=2, origin=2, destination=3, capacity=20.0, cost_factor=1.0),
    ]
    requests = [
        Request(id=1, pickup=10, delivery=11, demand=5.0),
        Request(id=2, pickup=20, delivery=21, demand=5.0),
        Request(id=3, pickup=30, delivery=31, demand=5.0),
    ]
    return Instance(nodes={n.id: n for n in nodes_list},
                    vehicles=vehicles, requests=requests)


@pytest.fixture
def tiny_pdpt() -> Instance:
    return _build_tiny(with_time_windows=False)


@pytest.fixture
def tiny_pdptw() -> Instance:
    return _build_tiny(with_time_windows=True)
