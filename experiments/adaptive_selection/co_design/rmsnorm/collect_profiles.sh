#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

if [[ -f .archived_evidence ]]; then
    echo "Archived evidence is protected. See docs/REPRODUCE.md for work copies." >&2
    exit 2
fi

tool=${1:?Usage: collect_profiles.sh nsys-or-ncu-or-all [workload] [backend]}
workloads=(decode head medium large)
backends=(liger inductor ai_claude)
operator=${PROFILE_OPERATOR:-rmsnorm}
case "$operator" in
    rmsnorm) output=${RMSNORM_PROFILE_DIR:-results/profiling/rmsnorm} ;;
    swiglu)
        workloads=(decode small medium large)
        output=${SWIGLU_PROFILE_DIR:-results/profiling/swiglu}
        # Emit the Python wrapper on every capture while keeping the ordinary kernel config cache.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        ;;
    *) echo "Unknown operator $operator" >&2; exit 2 ;;
esac
[[ $# -lt 2 ]] || workloads=("$2")
[[ $# -lt 3 ]] || backends=("$3")
nsys=${NSYS_BIN:-nsys}
ncu=${NCU_BIN:-ncu}
python_bin=${PYTHON_BIN:-python}
"$python_bin" reproduction.py output "$output"
mkdir -p "$output"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# CUDA and the profiler use the same unmasked PCI-ordered ordinal.
unset CUDA_VISIBLE_DEVICES
export PROFILE_GPU_ORDINAL=${PROFILE_GPU_ORDINAL:-0}
export NSYS_NVTX_PROFILER_REGISTER_ONLY=0

metrics=(
    dram__bytes_read.sum dram__bytes_write.sum dram__throughput.avg.pct_of_peak_sustained_elapsed
    l1tex__t_sector_hit_rate.pct lts__t_sector_hit_rate.pct lts__t_sectors.sum
    l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
    l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum
    smsp__sass_inst_executed_op_global_ld.sum smsp__sass_inst_executed_op_global_st.sum
    l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
    smsp__sass_inst_executed_op_local_ld.sum smsp__sass_inst_executed_op_local_st.sum
    smsp__sass_inst_executed_op_shared_ld.sum smsp__sass_inst_executed_op_shared_st.sum
    smsp__sass_thread_inst_executed_op_inter_thread_communication_pred_on.sum
    smsp__inst_executed.sum sm__cycles_active.avg.pct_of_peak_sustained_elapsed
)

capture() {
    local kind=$1 workload=$2 backend=$3
    local prefix="$output/${kind}/${workload}_${backend}" log
    local -a target=("$python_bin" -u -m "co_design.$operator.profile" --workload "$workload" --backend "$backend")
    mkdir -p "$output/$kind"
    if [[ -s "$prefix.$kind-rep" ]]; then
        return
    fi
    log="$prefix.log"
    [[ ! -e "$log" ]] || log=$(mktemp "$prefix.retry.XXXXXX.log")
    echo "Capturing $kind $workload $backend"
    if [[ $kind == nsys ]]; then
        if [[ $operator == swiglu && $backend == inductor ]]; then
            target+=(--source-dir "$output/source")
        fi
        "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
            --capture-range=nvtx --nvtx-capture="${operator}_capture" --capture-range-end=stop \
            --output="$prefix" "${target[@]}" > "$log" 2>&1 || return
    else
        "$ncu" --devices "$PROFILE_GPU_ORDINAL" --nvtx --nvtx-include "${operator}_capture/" \
            --replay-mode kernel --clock-control base --cache-control all \
            --section SpeedOfLight --section LaunchStats --section Occupancy \
            --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis \
            --metrics "$(IFS=,; echo "${metrics[*]}")" --export "$prefix" \
            "${target[@]}" --invocations 1 > "$log" 2>&1 || return
    fi
    test -s "$prefix.$kind-rep"
}

case "$tool" in
    nsys|ncu) tools=("$tool") ;;
    all) tools=(nsys ncu) ;;
    *) echo "Unknown profiler $tool" >&2; exit 2 ;;
esac
for kind in "${tools[@]}"; do
    command -v "${!kind}" >/dev/null || { echo "Set ${kind^^}_BIN to a valid executable" >&2; exit 2; }
done
"$python_bin" reproduction.py gpu
failed=0
for kind in "${tools[@]}"; do
    for workload in "${workloads[@]}"; do
        for backend in "${backends[@]}"; do
            capture "$kind" "$workload" "$backend" || failed=1
        done
    done
done
exit "$failed"
