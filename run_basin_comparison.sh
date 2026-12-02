#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
scope=all
models=""
default_run_dir=results/basin_comparison
if [[ ${1:-} == --graph-only ]]; then
    scope=graph-only
    models=Graph-Laplacian
    default_run_dir=results/basin_comparison_graph_only
    shift
fi
if (( $# > 1 )) || [[ ${1:-} == -* ]]; then
    echo "Usage: bash run_basin_comparison.sh [--graph-only] [output-directory]" >&2
    exit 2
fi
run_dir=${1:-$default_run_dir}
python=${PYTHON:-python}
threads=${THREADS:-4}
if [[ ! "$threads" =~ ^[1-9][0-9]*$ ]]; then
    echo "THREADS must be a positive integer" >&2
    exit 2
fi

# Start both arms with the main benchmark defaults regardless of earlier runs.
while IFS= read -r variable; do
    unset "$variable"
done < <(compgen -e BENCHMARK_ || true)

mkdir -p "$run_dir"
lock="$run_dir/.running"
if ! mkdir "$lock"; then
    echo "Run directory is locked: $run_dir" >&2
    exit 1
fi
trap 'rmdir "$lock"' EXIT

scope_file="$run_dir/.model-scope"
if [[ -f "$scope_file" ]]; then
    if [[ $(cat "$scope_file") != "$scope" ]]; then
        echo "Model scope differs from the existing run. Use a new output directory: $run_dir" >&2
        exit 1
    fi
elif [[ "$scope" == graph-only && -d "$run_dir/parts" ]]; then
    echo "Existing benchmark parts found. Use a new output directory: $run_dir" >&2
    exit 1
else
    printf '%s\n' "$scope" > "$scope_file"
fi

targets=("Water temperature" "DO concentration" "Specific conductance" "pH" "Turbidity")
parts=(water_temperature do_concentration specific_conductance ph turbidity)

for basin in whole upper; do
    part_dir="$run_dir/parts/$basin"
    log_dir="$run_dir/logs/$basin"
    mkdir -p "$part_dir" "$log_dir"
    pids=()
    pending=()

    for i in "${!targets[@]}"; do
        name=${parts[$i]}
        if [[ -f "$part_dir/$name/.complete" ]]; then
            echo "Already finished: $basin / ${targets[$i]}"
            continue
        fi
        echo "Starting: $basin / ${targets[$i]}"
        (
            nice -n 10 env PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$threads" \
                OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" \
                LOKY_MAX_CPU_COUNT="$threads" BENCHMARK_BASIN="$basin" \
                BENCHMARK_MODELS="$models" \
                BENCHMARK_TARGETS="${targets[$i]}" BENCHMARK_RESULTS_DIR="$part_dir/$name" \
                "$python" water_quality_model_benchmark.py && touch "$part_dir/$name/.complete"
        ) > "$log_dir/$name.log" 2>&1 &
        pids+=("$!")
        pending+=("$name")
    done

    failed=0
    for i in "${!pids[@]}"; do
        if ! wait "${pids[$i]}"; then
            echo "Failed: $basin / ${pending[$i]}. See $log_dir/${pending[$i]}.log" >&2
            failed=1
        fi
    done
    if (( failed )); then
        exit 1
    fi

    "$python" merge_target_parts.py "$run_dir/$basin" "$part_dir"
done

"$python" compare_basin_runs.py "$run_dir/whole" "$run_dir/upper" --out-dir "$run_dir"
