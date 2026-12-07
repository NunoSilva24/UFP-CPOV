#!/usr/bin/env bash
# Milestone 2: train k=0,1,2 with the SAME config, benchmark the GPU cost, build the report.
#
#   bash scripts/run_all.sh                        # real runs  -> runs/, results/
#   bash scripts/run_all.sh epochs=10              # shared override (same for every k)
#   RUNS=runs_smoke OUT=results_smoke bash scripts/run_all.sh debug_per_class=4 epochs=2
#
# Run all three strategies on the SAME GPU type: fp16 (T4) vs bf16 (L4/A100) and different
# memory/speed would otherwise be confounded with k.
set -euo pipefail
RUNS=${RUNS:-runs}
OUT=${OUT:-results}
EXTRA=("$@")

for k in 0 1 2; do
  echo "=== strategy k=$k ==="
  python train.py --set k=$k output_dir="$RUNS" ${EXTRA[@]+"${EXTRA[@]}"}
done

echo "=== GPU cost benchmark ==="
python benchmark.py --set output_dir="$RUNS" ${EXTRA[@]+"${EXTRA[@]}"}

echo "=== report ==="
python report.py --runs "$RUNS" --out "$OUT"
