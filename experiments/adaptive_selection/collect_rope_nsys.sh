#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ -f .archived_evidence ]]; then
    echo "Archived evidence is protected. See docs/REPRODUCE.md for work copies." >&2
    exit 2
fi

workload=${1:-}
case "$workload" in
    small|medium|large) ;;
    *) echo "Usage: bash collect_rope_nsys.sh {small|medium|large}" >&2; exit 2 ;;
esac

nsys=${NSYS_BIN:-nsys}
python_bin=${PYTHON_BIN:-python}
output=${NSYS_OUTPUT_DIR:-results/profiling/rope_nsys}
"$python_bin" reproduction.py output "$output"
mkdir -p "$output"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# CUDA and the profiler use the same unmasked PCI-ordered ordinal.
unset CUDA_VISIBLE_DEVICES
export PROFILE_GPU_ORDINAL=${PROFILE_GPU_ORDINAL:-0}
export NSYS_NVTX_PROFILER_REGISTER_ONLY=0

command -v "$nsys" >/dev/null || { echo "Set NSYS_BIN to a valid executable" >&2; exit 2; }
"$python_bin" reproduction.py gpu

for layout in bhsd bshd; do
    backends=(inductor liger ai_claude)
    if [[ "$layout" == bshd ]]; then
        backends+=(liger_preserve)
    fi
    for backend in "${backends[@]}"; do
        prefix="$output/${workload}_${layout}_${backend}"
        if [[ -f "$prefix.nsys-rep" ]]; then
            continue
        fi
        echo "Capturing $workload $layout $backend"
        "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
            --capture-range=nvtx --nvtx-capture=rope_capture --capture-range-end=stop \
            --output="$prefix" "$python_bin" -u profile_rope.py \
            --workload "$workload" --layout "$layout" --backend "$backend" \
            > "$prefix.log" 2>&1
        test -s "$prefix.nsys-rep"
    done
done
