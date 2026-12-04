#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
basins=(whole upper)
if [[ ${1:-} == --upper-minus-san-juan ]]; then
    basins=(upper_minus_san_juan)
    shift
fi
scope=all
models=""
case ${1:-} in
    --graph-only) scope=graph-only; models=Graph-Laplacian; shift ;;
    --gb-only) scope=gb-only; models="Gradient Boosting"; shift ;;
    --rf-only) scope=rf-only; models="Random Forest"; shift ;;
    --without-trees)
        scope=without-trees
        models="Dummy,OLS,Ridge,Elastic Net,Spline GAM,Graph-Laplacian"
        shift
        ;;
esac
if (( $# > 1 )) || [[ ${1:-} == -* ]]; then
    echo "Usage: bash run_basin_comparison.sh [--upper-minus-san-juan] [--graph-only | --gb-only | --rf-only | --without-trees] [output-directory]" >&2
    exit 2
fi
default_run_dir=results/basin_comparison
if [[ "$scope" != all ]]; then
    default_run_dir+="_${scope//-/_}"
fi
if [[ ${basins[0]} == upper_minus_san_juan ]]; then
    reference_dir="$default_run_dir/upper"
    default_run_dir+="_upper_minus_san_juan"
fi
run_dir=${1:-$default_run_dir}
python=${PYTHON:-python}
budget=${CPU_BUDGET:-128}
thread_cap=${THREADS:-$budget}
if [[ ! "$budget" =~ ^[1-9][0-9]*$ || ! "$thread_cap" =~ ^[1-9][0-9]*$ ]]; then
    echo "CPU_BUDGET and THREADS must be positive integers" >&2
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
elif [[ "$scope" != all && -d "$run_dir/parts" ]]; then
    echo "Existing benchmark parts found. Use a new output directory: $run_dir" >&2
    exit 1
else
    printf '%s\n' "$scope" > "$scope_file"
fi

targets=("Water temperature" "DO concentration" "Specific conductance" "pH" "Turbidity")
parts=(water_temperature do_concentration specific_conductance ph turbidity)
pending_basins=()
pending_targets=()
job_count=0

for basin in "${basins[@]}"; do
    part_dir="$run_dir/parts/$basin"
    log_dir="$run_dir/logs/$basin"
    mkdir -p "$part_dir" "$log_dir"
    for i in "${!targets[@]}"; do
        name=${parts[$i]}
        if [[ -f "$part_dir/$name/.complete" ]]; then
            echo "Already finished: $basin / ${targets[$i]}"
            continue
        fi
        pending_basins+=("$basin")
        pending_targets+=("$i")
        job_count=$((job_count + 1))
    done
done

failed=0
for ((start=0; start<job_count; start+=count)); do
    count=$((job_count - start))
    if (( count > budget )); then
        count=$budget
    fi
    pids=()
    for ((j=0; j<count; j++)); do
        basin=${pending_basins[start+j]}
        i=${pending_targets[start+j]}
        name=${parts[$i]}
        part_dir="$run_dir/parts/$basin/$name"
        threads=$((budget / count + (j < budget % count)))
        if (( threads > thread_cap )); then
            threads=$thread_cap
        fi
        omp_threads=$threads
        if [[ "$scope" == rf-only ]]; then
            omp_threads=1
        fi
        echo "Starting: $basin / ${targets[$i]} ($threads threads)"
        (
            nice -n 10 env PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$omp_threads" \
                OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
                VECLIB_MAXIMUM_THREADS=1 BENCHMARK_RF_JOBS="$threads" \
                LOKY_MAX_CPU_COUNT="$threads" BENCHMARK_BASIN="$basin" \
                BENCHMARK_MODELS="$models" \
                BENCHMARK_TARGETS="${targets[$i]}" BENCHMARK_RESULTS_DIR="$part_dir" \
                "$python" water_quality_model_benchmark.py && touch "$part_dir/.complete"
        ) > "$run_dir/logs/$basin/$name.log" 2>&1 &
        pids+=("$!")
    done

    for j in "${!pids[@]}"; do
        if ! wait "${pids[$j]}"; then
            basin=${pending_basins[start+j]}
            i=${pending_targets[start+j]}
            name=${parts[$i]}
            echo "Failed: $basin / $name. See $run_dir/logs/$basin/$name.log" >&2
            failed=1
        fi
    done
done
if (( failed )); then
    exit 1
fi

for basin in "${basins[@]}"; do
    "$python" merge_target_parts.py "$run_dir/$basin" "$run_dir/parts/$basin"
done

if [[ ${basins[0]} == upper_minus_san_juan ]]; then
    if [[ -f "$reference_dir/benchmark_config.json" ]]; then
        "$python" compare_basin_runs.py "$reference_dir" "$run_dir/upper_minus_san_juan" --out-dir "$run_dir"
    fi
    exit 0
fi
"$python" compare_basin_runs.py "$run_dir/whole" "$run_dir/upper" --out-dir "$run_dir"
