"""Full end-to-end Lyu and Yu (2023) PDP-T benchmark pipeline.

Single script that:
  1. Locates / extracts the Mendeley zip (w925jygjct).
  2. Converts the Lyu-Yu .txt format into our JSON schema.
  3. Parses the published Gurobi-MILP optima from Results/Gurobi-PDPT-Lyu.txt.
  4. Runs the transfer-aware ALNS on a configurable 55-instance plan that
     spans three configurations (K2-T1, K2-T2, K3-T3) and five sizes (R5,
     R7, R10, R12, R15).
  5. Streams every result to a CSV (resume-safe — re-running skips
     already-completed instances).
  6. Generates three plots: convergence, operator usage, and route map.
  7. Prints a summary table with mean gap, optimal-count, and transfer count
     per configuration.

Usage::

    python -m scripts.run_lyu_benchmark --zip /path/to/w925jygjct.zip \\
        --out-dir results/ --seed 42

Or with the dataset already extracted::

    python -m scripts.run_lyu_benchmark \\
        --raw-dataset /path/to/raw_dataset \\
        --out-dir results/ --seed 42

Disconnect-safe: re-run with the same --out-dir and the script picks up
where it left off.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Make pdpt importable when invoked as a module.
HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
sys.path.insert(0, str(CODE_ROOT))

from pdpt.alns import ALNS, ALNSParams
from pdpt.evaluator import Evaluator
from pdpt.parser import load_json


# =========================================================================
# 1. Lyu & Yu .txt → our JSON schema
# =========================================================================

def parse_lyu_instance(text: str, with_time_windows: bool = False) -> dict:
    """Parse a single Lyu-Yu .txt instance into our JSON schema.

    PDP-T format (with_time_windows=False):  name x y tw_a tw_b demand
    PDPTW-T format (with_time_windows=True): name x y tw_a tw_b demand service
    The first two header lines are: title, then "nr nv nt Q" (PDP-T) or
    "nr nv nt Q horizon" (PDPTW-T). We tolerate either.
    """
    lines = [l for l in text.splitlines() if l.strip()]
    hdr = lines[1].split()
    nr, nv, nt, capacity = int(hdr[0]), int(hdr[1]), int(hdr[2]), int(hdr[3])

    nodes_by_name: Dict[str, Tuple[float, ...]] = {}
    for line in lines[3:]:
        parts = line.split()
        if len(parts) < 6:
            continue
        nodes_by_name[parts[0]] = tuple(float(x) for x in parts[1:])

    nodes: List[dict] = []
    vehicles: List[dict] = []
    requests: List[dict] = []
    next_id = 0
    name_to_id: Dict[str, int] = {}

    def add(name: str, ntype: str) -> None:
        nonlocal next_id
        vals = nodes_by_name[name]
        x, y, a, b = vals[0], vals[1], vals[2], vals[3]
        svc = vals[5] if (with_time_windows and len(vals) >= 6) else 0.0
        nodes.append({
            "id": next_id, "type": ntype,
            "x": x, "y": y,
            "tw_start": a, "tw_end": b, "service_time": svc,
        })
        name_to_id[name] = next_id
        next_id += 1

    for k in range(nv):
        add(f"o{k}", "origin")
        add(f"e{k}", "destination")
        vehicles.append({
            "id": k + 1,
            "origin": name_to_id[f"o{k}"],
            "destination": name_to_id[f"e{k}"],
            "capacity": float(capacity),
            "cost_factor": 1.0,
        })
    for i in range(nr):
        add(f"p{i}", "pickup")
        add(f"d{i}", "delivery")
        requests.append({
            "id": i + 1,
            "pickup": name_to_id[f"p{i}"],
            "delivery": name_to_id[f"d{i}"],
            "demand": float(nodes_by_name[f"p{i}"][4]),
        })
    for j in range(nt):
        add(f"t{j}", "transfer")

    return {"nodes": nodes, "vehicles": vehicles, "requests": requests}


def parse_optima(path: Path) -> Dict[str, float]:
    """Parse a published-optima file → {instance_name (no .txt): optimum}.

    Tolerant of both tab- and whitespace-separated rows, and of the two file
    naming conventions shipped with the Mendeley archive:
      * the original names  (Results-PDPT.txt / Results-PDPTWT.txt)
      * the renamed copies  (Gurobi-PDPT-Lyu.txt / Gurobi-PDPTW-Lyu.txt)
    Rows whose status column is not OPTIMAL are skipped.
    """
    optima: Dict[str, float] = {}
    if not path.exists():
        return optima
    with open(path) as f:
        for line in f:
            # Split on tabs OR runs of whitespace, so both formats parse.
            parts = line.replace("\t", " ").split()
            if len(parts) < 3 or parts[1].strip().upper() != "OPTIMAL":
                continue
            name = parts[0].replace("\\", "/").split("/")[-1].replace(".txt", "")
            try:
                optima[name] = float(parts[2])
            except ValueError:
                continue
    return optima


def extract_and_convert(zip_path: Optional[Path], raw_dir: Path,
                       json_dir: Path) -> Tuple[int, Dict[str, float]]:
    """Extract zip (if given) and convert PDP-T + PDPTW-T instances to JSON.

    Returns (total_converted, merged_optima). Both PDP-T and PDPTW-T are
    converted; PDPTW-T filenames are kept as-is (they start with "PDPTW-").
    """
    if zip_path is not None and not raw_dir.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(raw_dir)
        print(f"  Extracted {zip_path.name} → {raw_dir}")

    json_dir.mkdir(parents=True, exist_ok=True)
    n_total = 0

    pdpt_src = raw_dir / "PDP-T"
    if pdpt_src.is_dir():
        n_pdpt = 0
        for folder in sorted(pdpt_src.iterdir()):
            if not folder.is_dir():
                continue
            for txt_file in sorted(folder.iterdir()):
                if txt_file.suffix != ".txt":
                    continue
                target = json_dir / (txt_file.stem + ".json")
                if not target.exists():  # skip-if-exists: fast resume restarts
                    data = parse_lyu_instance(txt_file.read_text(),
                                              with_time_windows=False)
                    target.write_text(json.dumps(data))
                n_pdpt += 1
        print(f"  Converted {n_pdpt} PDP-T instances → {json_dir}")
        n_total += n_pdpt
    else:
        print(f"  WARN: {pdpt_src} not found — skipping PDP-T conversion.")

    pdptw_src = raw_dir / "PDPTW-T"
    if pdptw_src.is_dir():
        n_pdptw = 0
        for folder in sorted(pdptw_src.iterdir()):
            if not folder.is_dir():
                continue
            for txt_file in sorted(folder.iterdir()):
                if txt_file.suffix != ".txt":
                    continue
                target = json_dir / (txt_file.stem + ".json")
                if not target.exists():  # skip-if-exists: fast resume restarts
                    try:
                        data = parse_lyu_instance(txt_file.read_text(),
                                                  with_time_windows=True)
                    except (ValueError, IndexError) as e:
                        print(f"    WARN: failed to parse {txt_file.name}: {e}")
                        continue
                    target.write_text(json.dumps(data))
                n_pdptw += 1
        print(f"  Converted {n_pdptw} PDPTW-T instances → {json_dir}")
        n_total += n_pdptw
    else:
        print(f"  Note: {pdptw_src} not found — PDPTW-T conversion skipped.")

    # Locate the published-optima files. The Mendeley archive ships them as
    # Results-PDPT.txt / Results-PDPTWT.txt; earlier runs renamed them to
    # Gurobi-PDPT-Lyu.txt / Gurobi-PDPTW-Lyu.txt. Accept either, in any case,
    # anywhere under Results/ — so no manual renaming is ever required.
    results_dir = raw_dir / "Results"
    optima: Dict[str, float] = {}
    if results_dir.is_dir():
        # Candidate name patterns for each problem class.
        pdpt_names  = ("Gurobi-PDPT-Lyu.txt", "Results-PDPT.txt")
        pdptw_names = ("Gurobi-PDPTW-Lyu.txt", "Results-PDPTWT.txt",
                       "Results-PDPTW.txt")

        def _first_existing(names: Tuple[str, ...]) -> Optional[Path]:
            # Exact-name match first.
            for nm in names:
                p = results_dir / nm
                if p.exists():
                    return p
            # Fallback: case-insensitive scan of the directory.
            lowered = {nm.lower(): nm for nm in names}
            for p in results_dir.iterdir():
                if p.is_file() and p.name.lower() in lowered:
                    return p
            return None

        pdpt_file  = _first_existing(pdpt_names)
        pdptw_file = _first_existing(pdptw_names)
        if pdpt_file:
            optima.update(parse_optima(pdpt_file))
            print(f"  PDP-T optima  ← {pdpt_file.name}")
        if pdptw_file:
            optima.update(parse_optima(pdptw_file))
            print(f"  PDPTW-T optima ← {pdptw_file.name}")
        if not pdpt_file and not pdptw_file:
            print(f"  WARN: no optima file found under {results_dir} "
                  f"(looked for {pdpt_names + pdptw_names}).")
    else:
        print(f"  WARN: {results_dir} not found — gaps cannot be computed.")
    print(f"  Loaded {len(optima)} MILP optima (PDP-T + PDPTW-T merged)")

    return n_total, optima


# =========================================================================
# 2. Benchmark plan and runner
# =========================================================================

# (prefix, config_label, n_instances, iterations)
# DEFAULT_PLAN — 55-instance subset (~4 hours on Colab free), good for paper headline.
DEFAULT_PLAN: List[Tuple[str, str, int, int]] = [
    # K2-T1 baseline — 25 instances
    ("PDPT-R5-K2-T1-Q100",  "K2-T1", 5, 2000),
    ("PDPT-R7-K2-T1-Q100",  "K2-T1", 5, 2000),
    ("PDPT-R10-K2-T1-Q100", "K2-T1", 5, 1500),
    ("PDPT-R12-K2-T1-Q100", "K2-T1", 5, 1500),
    ("PDPT-R15-K2-T1-Q100", "K2-T1", 5, 1000),
    # K2-T2 medium — 15 instances
    ("PDPT-R5-K2-T2-Q100",  "K2-T2", 5, 2000),
    ("PDPT-R7-K2-T2-Q100",  "K2-T2", 5, 2000),
    ("PDPT-R10-K2-T2-Q100", "K2-T2", 5, 1500),
    # K3-T3 transfer-rich — 15 instances
    ("PDPT-R5-K3-T3-Q100",  "K3-T3", 5, 2000),
    ("PDPT-R7-K3-T3-Q100",  "K3-T3", 5, 2000),
    ("PDPT-R10-K3-T3-Q100", "K3-T3", 5, 1500),
]

# EXTENDED_PLAN — 120 instances, all 3 configs at every size up to R15 + R20 sample
# (~10-12 hours on Colab free, fits two sessions).
EXTENDED_PLAN: List[Tuple[str, str, int, int]] = [
    # K2-T1 — 40 instances (R5..R20)
    ("PDPT-R5-K2-T1-Q100",  "K2-T1", 5, 2000),
    ("PDPT-R7-K2-T1-Q100",  "K2-T1", 5, 2000),
    ("PDPT-R10-K2-T1-Q100", "K2-T1", 5, 1500),
    ("PDPT-R12-K2-T1-Q100", "K2-T1", 5, 1500),
    ("PDPT-R15-K2-T1-Q100", "K2-T1", 5, 1000),
    ("PDPT-R20-K2-T1-Q100", "K2-T1", 5,  800),
    ("PDPT-R25-K2-T1-Q100", "K2-T1", 5,  600),
    ("PDPT-R30-K2-T1-Q100", "K2-T1", 5,  500),
    # K2-T2 — 40 instances
    ("PDPT-R5-K2-T2-Q100",  "K2-T2", 5, 2000),
    ("PDPT-R7-K2-T2-Q100",  "K2-T2", 5, 2000),
    ("PDPT-R10-K2-T2-Q100", "K2-T2", 5, 1500),
    ("PDPT-R12-K2-T2-Q100", "K2-T2", 5, 1500),
    ("PDPT-R15-K2-T2-Q100", "K2-T2", 5, 1000),
    ("PDPT-R20-K2-T2-Q100", "K2-T2", 5,  800),
    ("PDPT-R25-K2-T2-Q100", "K2-T2", 5,  600),
    ("PDPT-R30-K2-T2-Q100", "K2-T2", 5,  500),
    # K3-T3 — 40 instances
    ("PDPT-R5-K3-T3-Q100",  "K3-T3", 5, 2000),
    ("PDPT-R7-K3-T3-Q100",  "K3-T3", 5, 2000),
    ("PDPT-R10-K3-T3-Q100", "K3-T3", 5, 1500),
    ("PDPT-R12-K3-T3-Q100", "K3-T3", 5, 1500),
    ("PDPT-R15-K3-T3-Q100", "K3-T3", 5, 1000),
    ("PDPT-R20-K3-T3-Q100", "K3-T3", 5,  800),
    ("PDPT-R25-K3-T3-Q100", "K3-T3", 5,  600),
    ("PDPT-R30-K3-T3-Q100", "K3-T3", 5,  500),
]

# PDPTW_PLAN — small validation sample of time-window instances (~1-2 h).
PDPTW_PLAN: List[Tuple[str, str, int, int]] = [
    ("PDPTW-R5-K2-T1-Q100",  "PDPTW-K2-T1", 5, 2000),
    ("PDPTW-R7-K2-T1-Q100",  "PDPTW-K2-T1", 5, 2000),
    ("PDPTW-R5-K2-T2-Q100",  "PDPTW-K2-T2", 3, 2000),
    ("PDPTW-R5-K3-T3-Q100",  "PDPTW-K3-T3", 3, 2000),
]

# FULL_PLAN — sentinel; build_full_plan() scans json_dir and groups everything.
FULL_PLAN: List[Tuple[str, str, int, int]] = []


def _iters_for_size(n_req: int) -> int:
    """Iteration budget that scales with instance size."""
    if n_req <= 5:    return 2000
    if n_req <= 7:    return 2000
    if n_req <= 10:   return 1500
    if n_req <= 12:   return 1500
    if n_req <= 15:   return 1000
    if n_req <= 20:   return  800
    if n_req <= 25:   return  600
    return 500


def build_full_plan(json_dir: Path,
                    include_pdptw: bool = False
                    ) -> List[Tuple[str, str, int, int]]:
    """Scan json_dir, group every Lyu instance by prefix, run them all.

    Auto-discovers sizes (R5..R30), configurations (K2-T1, K2-T2, K3-T3, etc.),
    and capacity variants (Q50, Q100, ...). Iteration budget scales with size.
    Includes both PDP-T (PDPT-*) and PDPTW-T (PDPTW-*) prefixes when
    include_pdptw is True.
    """
    import re
    # PDP-T naming, e.g. "PDPT-R5-K2-T1-Q100-3"
    #   group prefix = PDPT-R5-K2-T1-Q100, size 5, K2, T1
    pdpt_pat = re.compile(r"^(PDPT-R(\d+)-K(\d+)-T(\d+)-Q\d+)-\d+$")
    # Real Lyu PDPTW-T naming as shipped in the Mendeley archive, e.g.
    #   "3R-4K-4T-180L-0"  →  3 requests, 4 vehicles, 4 transfers,
    #                          horizon 180, size class L (S/M/L), index 0.
    # The group prefix keeps everything except the trailing "-<idx>", so all
    # ten replicates of one (R,K,T,horizon,size) cell are batched together.
    pdptw_pat = re.compile(r"^((\d+)R-(\d+)K-(\d+)T-\d+[SML])-\d+$")

    # We scan every *.json in the directory once and classify by which pattern
    # it matches. PDP-T jsons keep their PDPT- prefix; PDPTW-T jsons keep their
    # native 3R-4K-4T-... stem (matching the optima file exactly).
    groups: Dict[str, Dict[str, object]] = {}
    for jf in sorted(json_dir.glob("*.json")):
        stem = jf.stem
        m = pdpt_pat.match(stem)
        if m:
            prefix = m.group(1)
            n_req = int(m.group(2))
            config = f"K{m.group(3)}-T{m.group(4)}"
        elif include_pdptw and pdptw_pat.match(stem):
            mm = pdptw_pat.match(stem)
            prefix = mm.group(1)
            n_req = int(mm.group(2))
            # PDPTW config label MUST start with "PDPTW" so the runner enables
            # time-window constraint C9 for these instances.
            config = f"PDPTW-{mm.group(2)}R-K{mm.group(3)}-T{mm.group(4)}"
        else:
            continue
        if prefix not in groups:
            groups[prefix] = {
                "config": config, "n_req": n_req, "count": 0,
                "iters": _iters_for_size(n_req),
            }
        groups[prefix]["count"] = int(groups[prefix]["count"]) + 1

    plan: List[Tuple[str, str, int, int]] = []
    # Sort PDP-T first, then PDPTW-T; inside each by (config, size).
    for prefix, info in sorted(groups.items(),
                               key=lambda kv: (str(kv[1]["config"]).startswith("PDPTW"),
                                               str(kv[1]["config"]),
                                               int(kv[1]["n_req"]))):
        plan.append((prefix, str(info["config"]), int(info["count"]),
                     int(info["iters"])))
    return plan

CSV_FIELDS = [
    "instance", "n_req", "n_veh", "n_trans", "config", "iters", "seed",
    "ablation", "optimum", "initial", "best", "gap_pct", "improvement_pct",
    "transfers", "feasible", "runtime_s",
]


def run_benchmark(json_dir: Path, optima: Dict[str, float], out_csv: Path,
                  seeds: List[int] = [42],
                  plan: List[Tuple[str, str, int, int]] = DEFAULT_PLAN,
                  ablation: bool = False,
                  shard_index: int = 0,
                  shard_count: int = 1,
                  ) -> Tuple[Optional[Path], Optional[Path]]:
    """Run the benchmark plan, streaming results to out_csv. Returns
    (hist_pickle, sol_pickle) for the first transfer-firing instance if any.

    Multi-seed: every (instance, seed) pair is a distinct row.
    Ablation: when True, transfer-aware operators are disabled (run with the
    fallback 4 destroy + 3 repair operators) — used to quantify novelty.
    PDPTW-T: instances whose config starts with 'PDPTW' are evaluated with
    time-window constraint C9 enabled.
    """
    done: set[Tuple[str, int, bool]] = set()
    if out_csv.exists():
        with open(out_csv) as f:
            for r in csv.DictReader(f):
                # Tolerate legacy CSVs lacking the seed/ablation columns.
                s = int(r.get("seed", 42))
                a = str(r.get("ablation", "False")) == "True"
                done.add((r["instance"], s, a))
        print(f"  Resume: {len(done)} (instance, seed, ablation) tuples already done")
    else:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    transfer_hist_path: Optional[Path] = None
    transfer_sol_path: Optional[Path] = None

    total = sum(n for _, _, n, _ in plan) * len(seeds)
    counter = 0
    t_start = time.perf_counter()

    for prefix, config, n_inst, iters in plan:
        is_pdptw = config.startswith("PDPTW")
        print(f"\n=== {prefix}  ({config}, {iters} iter, "
              f"{n_inst} inst × {len(seeds)} seed{'s' if len(seeds) > 1 else ''}"
              f"{', ABLATION' if ablation else ''}"
              f"{', TIME-WINDOWS' if is_pdptw else ''}) ===")
        for jf in sorted(json_dir.glob(f"{prefix}-*.json"))[:n_inst]:
            name = jf.stem
            inst = load_json(jf)
            for seed in seeds:
                counter += 1
                # Shard: only handle work units assigned to this shard. Run N
                # processes (--shard 0/N .. (N-1)/N) to parallelise across CPUs.
                if (counter - 1) % shard_count != shard_index:
                    continue
                if (name, seed, ablation) in done:
                    print(f"  [{counter:3d}/{total}] {name} s={seed}  SKIP")
                    continue

                ev = Evaluator(inst, enable_time_windows=is_pdptw)
                params = ALNSParams(iterations=iters, seed=seed)
                # Ablation: disable transfer-aware operators.
                if ablation:
                    params.disable_transfer_aware = True
                t0 = time.perf_counter()
                res = ALNS(inst, ev, params).run()
                rt = time.perf_counter() - t0

                feas = ev.evaluate(res.best_solution).feasible
                n_transfers = sum(1 for legs in res.best_solution.request_legs.values()
                                  if len(legs) > 1)
                opt = optima.get(name)
                gap = ((res.best_cost - opt) / opt * 100) if opt else None

                row = {
                    "instance": name,
                    "n_req": len(inst.requests),
                    "n_veh": len(inst.vehicles),
                    "n_trans": len(inst.transfer_stations),
                    "config": config,
                    "iters": iters,
                    "seed": seed,
                    "ablation": ablation,
                    "optimum": round(opt, 3) if opt is not None else "",
                    "initial": round(res.initial_cost, 3),
                    "best": round(res.best_cost, 3),
                    "gap_pct": round(gap, 2) if gap is not None else "",
                    "improvement_pct": (round(100 * (1 - res.best_cost / res.initial_cost), 2)
                                        if res.initial_cost > 0 else 0),
                    "transfers": n_transfers,
                    "feasible": feas,
                    "runtime_s": round(rt, 2),
                }
                with open(out_csv, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)

                opt_str = (f"opt={opt:7.2f} gap={gap:+5.2f}%" if opt is not None
                           else "opt=  ?    gap=  ?   ")
                mark = "★ TRANSFER!" if n_transfers > 0 else ""
                print(f"  [{counter:3d}/{total}] {name:30s} s={seed} "
                      f"best={res.best_cost:7.2f} {opt_str} "
                      f"rt={rt:5.1f}s tr={n_transfers} {mark}")

                # Stash first transfer-firing instance for the route plot.
                if n_transfers > 0 and transfer_hist_path is None and not ablation:
                    transfer_hist_path = out_csv.parent / "transfer_hist.pkl"
                    transfer_sol_path = out_csv.parent / "transfer_sol.pkl"
                    with open(transfer_hist_path, "wb") as f:
                        pickle.dump(res.history, f)
                    with open(transfer_sol_path, "wb") as f:
                        pickle.dump((inst, res.best_solution), f)

    total_min = (time.perf_counter() - t_start) / 60
    print(f"\n✓ Benchmark complete in {total_min:.1f} minutes — CSV: {out_csv}")
    return transfer_hist_path, transfer_sol_path


# =========================================================================
# 3. Summary statistics
# =========================================================================

def _stats(values: List[float]) -> Dict[str, float]:
    """Return mean / median / std / min / max / IQR / outlier count.
    Outlier = beyond 1.5×IQR from Q1/Q3 (Tukey)."""
    import statistics as st
    if not values:
        return {"n": 0, "mean": 0, "median": 0, "std": 0,
                "min": 0, "max": 0, "iqr": 0, "outliers": 0}
    s = sorted(values)
    q1 = s[len(s) // 4] if len(s) >= 4 else s[0]
    q3 = s[(3 * len(s)) // 4] if len(s) >= 4 else s[-1]
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {
        "n": len(s),
        "mean": sum(s) / len(s),
        "median": st.median(s),
        "std": st.pstdev(s) if len(s) > 1 else 0.0,
        "min": s[0], "max": s[-1], "iqr": iqr,
        "outliers": sum(1 for v in s if v < lo or v > hi),
    }


def print_summary(csv_path: Path) -> None:
    """Pretty-print aggregate + per-configuration stats with outlier analysis."""
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    # Separate ablation rows from main rows (column may be missing on legacy CSVs).
    main_rows = [r for r in rows if str(r.get("ablation", "False")) != "True"]
    abl_rows = [r for r in rows if str(r.get("ablation", "False")) == "True"]
    gaps = [float(r["gap_pct"]) for r in main_rows if r["gap_pct"] not in ("", None)]
    st = _stats(gaps)

    print(f"\n=== SUMMARY ({len(main_rows)} main runs"
          f"{f', {len(abl_rows)} ablation runs' if abl_rows else ''}) ===")
    print(f"  Feasible:          {sum(1 for r in main_rows if r['feasible'] == 'True')}/{len(main_rows)}")
    if gaps:
        print(f"  Mean gap:          {st['mean']:.3f}%   (std {st['std']:.2f}, IQR {st['iqr']:.2f})")
        print(f"  Median gap:        {st['median']:.3f}%   (robust to outliers)")
        print(f"  Min / Max gap:     {st['min']:.2f}% / {st['max']:.2f}%")
        n_opt = sum(1 for g in gaps if abs(g) < 0.01)
        print(f"  Exact optima:      {n_opt}/{len(gaps)} ({100*n_opt/len(gaps):.0f}%)")
        print(f"  Outliers (1.5×IQR):{st['outliers']}/{len(gaps)}")
    print(f"  Transfer used:     {sum(1 for r in main_rows if int(r['transfers']) > 0)}/{len(main_rows)}")

    # Multi-seed variance: per-instance gap range across seeds.
    by_inst: Dict[str, List[float]] = defaultdict(list)
    for r in main_rows:
        if r["gap_pct"] not in ("", None):
            by_inst[r["instance"]].append(float(r["gap_pct"]))
    seeds_used = {int(r.get("seed", 42)) for r in main_rows}
    if len(seeds_used) > 1:
        spreads = [max(g) - min(g) for g in by_inst.values() if len(g) > 1]
        if spreads:
            print(f"  Seed variance:     mean spread {sum(spreads)/len(spreads):.2f}% "
                  f"across {len(seeds_used)} seeds")

    # Ablation comparison: same-instance, same-seed deltas.
    if abl_rows:
        main_lookup = {(r["instance"], r.get("seed", "42")): float(r["gap_pct"])
                       for r in main_rows if r["gap_pct"] not in ("", None)}
        abl_lookup = {(r["instance"], r.get("seed", "42")): float(r["gap_pct"])
                      for r in abl_rows if r["gap_pct"] not in ("", None)}
        common = set(main_lookup) & set(abl_lookup)
        if common:
            deltas = [abl_lookup[k] - main_lookup[k] for k in common]
            print(f"\n  ABLATION (transfer-aware OFF vs ON, {len(deltas)} paired runs):")
            print(f"    Mean gap delta:   {sum(deltas)/len(deltas):+.2f}%  "
                  f"(positive = ablation worse)")
            n_worse = sum(1 for d in deltas if d > 0.01)
            print(f"    Ablation worse:   {n_worse}/{len(deltas)}")

    by_cfg: Dict[str, List[dict]] = defaultdict(list)
    for r in main_rows:
        by_cfg[f"R{r['n_req']}-{r['config']}"].append(r)

    print(f"\n  {'Config':<18} {'Runs':>5} {'Mean%':>8} {'Median%':>8} "
          f"{'Optimal':>10} {'Transfers':>10}")
    for key, grp in sorted(by_cfg.items()):
        ggaps = [float(r["gap_pct"]) for r in grp if r["gap_pct"] not in ("", None)]
        gst = _stats(ggaps)
        no = sum(1 for x in ggaps if abs(x) < 0.01)
        nt = sum(1 for r in grp if int(r["transfers"]) > 0)
        print(f"    {key:<16} {len(grp):>5d} {gst['mean']:>7.2f}% {gst['median']:>7.2f}% "
              f"{no:>3d}/{len(grp):<3d} {nt:>10d}")


# =========================================================================
# 4. Plot generation
# =========================================================================

def make_plots(transfer_hist: Optional[Path], transfer_sol: Optional[Path],
               json_dir: Path, out_dir: Path, seed: int = 42) -> None:
    """Run the three plotting scripts. Prefer a transfer-firing instance for
    the route plot; fall back to PDPT-R10-K2-T1-Q100-0 if none was captured."""
    out_dir.mkdir(parents=True, exist_ok=True)

    if transfer_hist is not None and transfer_sol is not None:
        hist_path, sol_path = transfer_hist, transfer_sol
        label = "transfer-firing instance"
    else:
        # Fallback: rerun on a representative instance.
        fallback = json_dir / "PDPT-R10-K2-T1-Q100-0.json"
        if not fallback.exists():
            print("  WARN: no transfer instance and no R10 fallback — skipping plots.")
            return
        print("  No transfer instance captured — running R10-K2-T1-Q100-0 for plots.")
        inst = load_json(fallback)
        ev = Evaluator(inst)
        res = ALNS(inst, ev, ALNSParams(iterations=2000, seed=seed)).run()
        hist_path = out_dir / "_plot_hist.pkl"
        sol_path = out_dir / "_plot_sol.pkl"
        with open(hist_path, "wb") as f:
            pickle.dump(res.history, f)
        with open(sol_path, "wb") as f:
            pickle.dump((inst, res.best_solution), f)
        label = "R10-K2-T1-Q100-0 (fallback)"

    plots = [
        ("convergence.png", "scripts.plot_convergence", hist_path),
        ("operators.png",   "scripts.plot_operator_usage", hist_path),
        ("routes.png",      "scripts.plot_routes", sol_path),
    ]
    for fname, modname, src in plots:
        out_path = out_dir / fname
        os.system(f"cd {CODE_ROOT} && python3 -m {modname} {src} --out {out_path}")
        if out_path.exists():
            print(f"  ✓ {fname}  ({label})")


# =========================================================================
# 5. CLI entry point
# =========================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", type=Path,
                     help="Path to the w925jygjct Mendeley zip.")
    src.add_argument("--raw-dataset", type=Path,
                     help="Path to an already-extracted dataset (must contain "
                          "PDP-T/ and Results/ subfolders).")
    parser.add_argument("--out-dir", type=Path, default=Path("results"),
                        help="Where to write the CSV and plots (default: results/).")
    parser.add_argument("--skip-plots", action="store_true",
                        help="Skip the plot-generation step.")
    parser.add_argument("--plan", choices=("default", "extended", "full",
                                            "pdptw", "full-with-pdptw"),
                        default="default",
                        help="'default' (55), 'extended' (120 incl. R20-R30), "
                             "'full' (all 240 PDP-T, auto-discovered), "
                             "'pdptw' (small PDPTW-T validation sample), "
                             "'full-with-pdptw' (PDP-T + PDPTW-T, auto-discovered).")
    parser.add_argument("--seeds", default="42",
                        help="Comma-separated seeds (e.g. '42,1,7'). Each "
                             "instance is run once per seed.")
    parser.add_argument("--ablation", action="store_true",
                        help="Disable transfer-aware operators. CSV rows are "
                             "marked ablation=True. Run alongside a main run "
                             "(same --out-dir) to enable paired comparison "
                             "in the summary.")
    parser.add_argument("--shard", default="0/1",
                        help="Shard as I/N: this process handles only work "
                             "units where (index %% N) == I. Launch N processes "
                             "(--shard 0/N ... (N-1)/N) to parallelise across "
                             "CPU cores; each writes lyu_results_shardIofN.csv.")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Only extract + convert the dataset (and parse "
                             "optima), then exit. Run once before launching "
                             "shards so they share one converted JSON dir.")
    args = parser.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    try:
        shard_index, shard_count = (int(x) for x in args.shard.split("/"))
    except ValueError:
        parser.error("--shard must look like I/N, e.g. 0/4")
    if not (0 <= shard_index < shard_count):
        parser.error("--shard I/N requires 0 <= I < N")

    print("=" * 70)
    print(" Lyu and Yu (2023) PDP-T benchmark — Transfer-aware ALNS")
    print("=" * 70)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.raw_dataset or (args.out_dir / "raw_dataset")
    json_dir = args.out_dir / "real_pdpt_json"

    print("\n[1/4] Extracting + converting dataset...")
    _, optima = extract_and_convert(args.zip, raw_dir, json_dir)

    if args.prepare_only:
        print("\nPrepare-only: dataset extracted, converted, optima parsed. "
              "Exiting (now launch the shard processes).")
        return 0

    if args.plan == "default":
        plan = DEFAULT_PLAN
    elif args.plan == "extended":
        plan = EXTENDED_PLAN
    elif args.plan == "pdptw":
        plan = PDPTW_PLAN
    elif args.plan == "full":
        plan = build_full_plan(json_dir, include_pdptw=False)
    else:  # full-with-pdptw
        plan = build_full_plan(json_dir, include_pdptw=True)
    n_total = sum(n for _, _, n, _ in plan) * len(seeds)
    print(f"\n[2/4] Running benchmark (plan={args.plan}, "
          f"{len(plan)} groups, {n_total} runs, seeds={seeds}"
          f"{', ABLATION' if args.ablation else ''}"
          f"{f', SHARD {shard_index}/{shard_count}' if shard_count > 1 else ''})...")
    if shard_count > 1:
        out_csv = args.out_dir / f"lyu_results_shard{shard_index}of{shard_count}.csv"
    else:
        out_csv = args.out_dir / "lyu_results.csv"
    transfer_hist, transfer_sol = run_benchmark(
        json_dir, optima, out_csv, seeds=seeds, plan=plan,
        ablation=args.ablation, shard_index=shard_index,
        shard_count=shard_count)

    # In sharded mode each process only sees a slice; the launcher merges all
    # shard CSVs and prints the aggregate summary, so skip per-shard summary/plots.
    if shard_count > 1:
        print(f"\n✓ Shard {shard_index}/{shard_count} complete. CSV: {out_csv}")
        print("  Merge all lyu_results_shard*of*.csv, then run print_summary "
              "on the merged file for aggregate stats.")
        return 0

    print("\n[3/4] Summary statistics:")
    print_summary(out_csv)

    if args.skip_plots:
        print("\n[4/4] Plots skipped (--skip-plots).")
    else:
        print("\n[4/4] Generating plots...")
        make_plots(transfer_hist, transfer_sol, json_dir, args.out_dir,
                   seed=seeds[0])

    print("\n" + "=" * 70)
    print(f" DONE. CSV: {out_csv}")
    print(f"       Plots: {args.out_dir}/{{convergence,operators,routes}}.png")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
