#!/usr/bin/env bash
# Offline run, from any working directory. Each process uses one BLAS/OpenMP thread.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-python}"
workers="${WORKERS:-2}"
out="${OUT_DIR:-results/delaware}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Check for missing Colorado tables or legacy LFS pointers before fitting.
for table in results/split_comparison.csv results/ablation/ablation_results.csv; do
  if [[ ! -s "$table" ]] || grep -q '^version https://git-lfs.github.com/spec/' "$table"; then
    echo "Missing Colorado data in $table. Restore the file from this revision or the offline bundle." >&2
    exit 1
  fi
done

"$python_bin" -m delaware.run --workers "$workers" --out "$out"
"$python_bin" -m delaware.evaluate --graph-only --out "$out"
"$python_bin" -m delaware.run --folds loo --workers "$workers" --out "$out/loo"
"$python_bin" -m delaware.evaluate --graph-only --out "$out/loo"
"$python_bin" -m delaware.run --by-day --workers "$workers" --out "$out/days"
"$python_bin" -m delaware.evaluate --graph-only --out "$out/days"
"$python_bin" -m delaware.gauge_check --out "$out"
"$python_bin" -m delaware.spatial --workers "$workers" --out "$out"
"$python_bin" -m delaware.connectivity --out "$out"
"$python_bin" -m delaware.spatial --ablate --workers "$workers" --out "$out"
"$python_bin" -m delaware.controls --workers "$workers" --out "$out"
"$python_bin" -m delaware.evaluate --out "$out"
"$python_bin" -m delaware.report --out "$out"
"$python_bin" -m delaware.figure --out "$out"
