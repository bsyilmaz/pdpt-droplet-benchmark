"""Benchmark instance loaders.

The Lyu & Yu (2023) supplementary distribution publishes 340 PDP-T and 360
PDPTW-T instances; the exact text encoding is not standardized in the paper,
so this module exposes two entry points:

  * `iter_instances(folder)` walks a folder and yields (name, Instance) for
    every recognised instance file. JSON files use `pdpt.parser.load_json`.
    `.txt` / `.dat` files are dispatched to `parse_lyu_yu_txt`.

  * `parse_lyu_yu_txt(path)` is a structured stub that documents the expected
    layout. It will need a 30-minute pass to finalise once a sample file from
    Lyu & Yu's distribution is available; the stub raises a clear error so
    callers know the format has not been wired in yet.

  * `load_known_optimum(path)` reads a sidecar CSV mapping instance names to
    optimum costs (if available) so the benchmark runner can report gap.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterator, Tuple

from .instance import Instance
from .parser import load_json


def iter_instances(folder: Path) -> Iterator[Tuple[str, Instance]]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Benchmark folder not found: {folder}")
    for path in sorted(folder.iterdir()):
        if path.is_dir():
            continue
        suffix = path.suffix.lower()
        if suffix == ".json":
            yield path.stem, load_json(path)
        elif suffix in (".txt", ".dat"):
            yield path.stem, parse_lyu_yu_txt(path)
        # Other suffixes (README, CSV optimum tables, etc.) are skipped.


def parse_lyu_yu_txt(path: Path) -> Instance:
    """Parse a Lyu & Yu (2023) plain-text instance.

    The expected layout (extrapolated from the paper's tables and common
    PDP/PDPTW conventions) is::

        # comment lines start with '#'
        NAME <instance_name>
        VEHICLES <K>
        REQUESTS <R>
        TRANSFERS <T>
        NODES <N>
        # node_id type x y tw_start tw_end service_time
        0 origin 0 0 0 1000000 0
        1 destination 0 0 0 1000000 0
        ...
        # vehicle_id origin destination capacity cost_factor
        VEHICLE 1 0 1 15 1.0
        ...
        # request_id pickup_node delivery_node demand
        REQUEST 1 10 11 3.0
        ...

    Until a sample file from Lyu & Yu's supplementary archive is checked in,
    this function raises NotImplementedError so callers get a clear signal
    rather than a silent partial parse.
    """
    raise NotImplementedError(
        f"Lyu & Yu text format parser not yet wired in for {path.name}. "
        "Convert the instance to JSON (see pdpt/parser.py) or supply a sample "
        "file so the parser can be finalised."
    )


def load_known_optimum(path: Path) -> Dict[str, float]:
    """Read a CSV with columns `instance,optimum` and return a name->cost map."""
    out: Dict[str, float] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("instance") or row.get("name")
            opt = row.get("optimum") or row.get("best_known")
            if name is None or opt is None:
                continue
            try:
                out[name] = float(opt)
            except ValueError:
                continue
    return out
