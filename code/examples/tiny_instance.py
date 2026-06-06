"""A tiny PDP-T instance for smoke-testing the ALNS scaffold.

  Layout (grid coordinates):
       y
        |
      6 |   D2
      5 |       T1
      4 |   D1     P3
      3 |
      2 |   P1     D3
      1 |       O    (origin = destination depot, shared)
      0 +-----------> x
        0  2  4  6  8

  Vehicles:  2 (both depart and return to node 0 = depot)
  Requests:  3 (P1->D1, P2->D2, P3->D3)
  Transfer:  T1 at (4, 5)
"""

from pdpt.instance import Instance, Node, NodeType, Request, Vehicle


def build() -> Instance:
    nodes = {}

    def add(nid, t, x, y):
        nodes[nid] = Node(id=nid, type=t, x=x, y=y)

    # Single shared depot, but per-vehicle origin/destination ids (the model
    # treats them separately even when they share coordinates).
    add(0, NodeType.ORIGIN, 4, 1)
    add(1, NodeType.DESTINATION, 4, 1)
    add(2, NodeType.ORIGIN, 4, 1)
    add(3, NodeType.DESTINATION, 4, 1)

    # Pickups and deliveries.
    add(10, NodeType.PICKUP,   2, 2)   # P1
    add(11, NodeType.DELIVERY, 2, 4)   # D1
    add(20, NodeType.PICKUP,   2, 2)   # P2 (co-located with P1 for variety)
    add(21, NodeType.DELIVERY, 2, 6)   # D2
    add(30, NodeType.PICKUP,   8, 4)   # P3
    add(31, NodeType.DELIVERY, 8, 2)   # D3

    # Transfer station.
    add(99, NodeType.TRANSFER, 5, 5)

    vehicles = [
        Vehicle(id=1, origin=0, destination=1, capacity=10.0),
        Vehicle(id=2, origin=2, destination=3, capacity=10.0),
    ]

    requests = [
        Request(id=1, pickup=10, delivery=11, demand=3.0),
        Request(id=2, pickup=20, delivery=21, demand=4.0),
        Request(id=3, pickup=30, delivery=31, demand=5.0),
    ]

    return Instance(nodes=nodes, vehicles=vehicles, requests=requests)
