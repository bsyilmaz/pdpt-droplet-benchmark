#!/usr/bin/env bash
# =============================================================================
# Full Lyu & Yu (2023) benchmark on a multi-core box, parallelised by sharding.
#
# Runs: plan=full-with-pdptw (150 PDP-T + 360 PDPTW-T), seeds 42,1,7, with a
# paired ABLATION pass (transfer-aware operators OFF). Work is split into N
# shards (one per CPU core). Fully resume-safe: if the box reboots or you
# Ctrl-C, just run this script again — finished work units are skipped.
#
# Usage:
#   bash scripts/run_full_do.sh /path/to/w925jygjct.zip [N_SHARDS] [SEEDS] [PLAN]
# Examples:
#   bash scripts/run_full_do.sh ~/w925jygjct-2.zip            # 4 shards, seeds 42,1,7
#   bash scripts/run_full_do.sh ~/w925jygjct-2.zip 4 42 full  # quick: 1 seed, PDP-T only
# =============================================================================
set -euo pipefail

ZIP="${1:?usage: bash scripts/run_full_do.sh <dataset.zip> [n_shards] [seeds] [plan]}"
N="${2:-4}"
SEEDS="${3:-42,1,7}"
PLAN="${4:-full-with-pdptw}"
OUT="results"

# cd to the code root (parent of scripts/) so `python3 -m scripts...` works.
cd "$(dirname "$0")/.."
echo "================================================================"
echo " Full benchmark | plan=$PLAN | seeds=$SEEDS | shards=$N"
echo " dataset=$ZIP | out=$OUT"
echo "================================================================"

# --- 1. One-time prep: extract zip + convert all instances to JSON ----------
echo "[prep] extracting + converting dataset (once)..."
python3 -m scripts.run_lyu_benchmark --zip "$ZIP" --out-dir "$OUT" --prepare-only
RAW="$OUT/raw_dataset"

# --- 2. Launch N shards for a pass, wait for all to finish ------------------
run_pass () {
  local ABL="$1" TAG="$2"
  echo "[$TAG] launching $N shards in parallel..."
  local pids=()
  for ((i=0; i<N; i++)); do
    python3 -m scripts.run_lyu_benchmark \
      --raw-dataset "$RAW" --out-dir "$OUT" \
      --plan "$PLAN" --seeds "$SEEDS" $ABL \
      --shard "$i/$N" --skip-plots \
      > "$OUT/log_${TAG}_shard${i}.txt" 2>&1 &
    pids+=($!)
  done
  # If any shard dies, kill the rest so we don't get a half pass.
  local rc=0
  for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
  if [ "$rc" -ne 0 ]; then
    echo "[$TAG] WARNING: a shard exited non-zero (rc=$rc). Re-run this script to resume." >&2
    exit "$rc"
  fi
  echo "[$TAG] all $N shards done."
}

run_pass ""           main       # transfer-aware ON
run_pass "--ablation" ablation   # transfer-aware OFF (paired comparison)

# --- 3. Merge shard CSVs into one lyu_results.csv ---------------------------
echo "[merge] combining shard CSVs -> $OUT/lyu_results.csv"
python3 - "$OUT" <<'PY'
import sys, glob, csv, os
out = sys.argv[1]
files = sorted(glob.glob(os.path.join(out, "lyu_results_shard*of*.csv")))
header, rows = None, []
for fn in files:
    with open(fn) as f:
        r = csv.reader(f)
        header = next(r)
        rows.extend(list(r))
with open(os.path.join(out, "lyu_results.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)
print(f"  merged {len(files)} shard files, {len(rows)} result rows")
PY

# --- 4. Aggregate summary (mean gap, exact optima, ablation delta, etc.) ----
echo "[summary]"
python3 -c "from scripts.run_lyu_benchmark import print_summary; from pathlib import Path; print_summary(Path('$OUT/lyu_results.csv'))"

echo "================================================================"
echo " DONE. Final CSV: $OUT/lyu_results.csv"
echo " Per-shard logs:  $OUT/log_*_shard*.txt"
echo "================================================================"
