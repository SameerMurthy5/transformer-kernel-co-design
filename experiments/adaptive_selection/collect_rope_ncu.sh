#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ -f .archived_evidence ]]; then
    echo "Archived evidence is protected. See docs/REPRODUCE.md for work copies." >&2
    exit 2
fi

ncu=${NCU_BIN:-ncu}
python_bin=${PYTHON_BIN:-python}
output=${NCU_OUTPUT_DIR:-results/profiling/rope_ncu}
"$python_bin" reproduction.py output "$output"
mkdir -p "$output"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# CUDA and the profiler use the same unmasked PCI-ordered ordinal.
unset CUDA_VISIBLE_DEVICES
export PROFILE_GPU_ORDINAL=${PROFILE_GPU_ORDINAL:-0}

# The GA102 queries confirm the exact suffixes collected in addition to the sections.
metrics=(
    dram__bytes_read.sum dram__bytes_write.sum dram__throughput.avg.pct_of_peak_sustained_elapsed
    l1tex__t_sector_hit_rate.pct lts__t_sector_hit_rate.pct lts__t_sectors.sum
    l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
    l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
    smsp__sass_inst_executed_op_local_ld.sum smsp__sass_inst_executed_op_local_st.sum
    smsp__inst_executed.sum
)

capture() {
    local workload=$1 layout=$2 backend=$3
    local prefix="$output/${workload}_${layout}_${backend}" log
    if [[ -s "$prefix.ncu-rep" ]]; then
        return
    fi
    log="$prefix.log"
    if [[ -e "$log" ]]; then
        log=$(mktemp "$prefix.retry.XXXXXX.log")
    fi
    echo "Profiling $workload $layout $backend"
    "$ncu" --devices "$PROFILE_GPU_ORDINAL" --nvtx --nvtx-include 'rope_capture/' \
        --replay-mode kernel --clock-control "${NCU_CLOCK_CONTROL:-base}" --cache-control all \
        --section SpeedOfLight --section LaunchStats --section Occupancy \
        --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis \
        --metrics "$(IFS=,; echo "${metrics[*]}")" --export "$prefix" \
        "$python_bin" -u profile_rope.py --workload "$workload" --layout "$layout" \
        --backend "$backend" --invocations 1 > "$log" 2>&1 || return
    test -s "$prefix.ncu-rep"
}

command -v "$ncu" >/dev/null || { echo "Set NCU_BIN to a valid executable" >&2; exit 2; }
"$python_bin" reproduction.py gpu

case "${1:-}" in
    pilot)
        capture large bhsd ai_claude
        capture large bhsd inductor
        ;;
    small|medium|large)
        if [[ $# == 3 ]]; then
            capture "$1" "$2" "$3"
            exit
        fi
        failed=0
        for layout in bhsd bshd; do
            for backend in inductor liger ai_claude; do
                capture "$1" "$layout" "$backend" || failed=1
            done
            if [[ "$layout" == bshd ]]; then
                capture "$1" "$layout" liger_preserve || failed=1
            fi
        done
        exit "$failed"
        ;;
    *) echo "Usage: bash collect_rope_ncu.sh {pilot|small|medium|large} [layout backend]" >&2; exit 2 ;;
esac
