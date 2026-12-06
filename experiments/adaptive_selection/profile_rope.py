"""Capture steady-state RoPE calls inside NVTX ranges."""

import argparse

import torch

from reproduction import select_rtx3090

from benchmark_rope_layout import rope_liger_preserve, validate
from generated.rope_claude.implementation import rope_triton
from sweep_rope import generate_inputs, rope_liger, rope_pytorch
from sweep_rope_layout import generate_layouts


WORKLOADS = {
    "small": (1, 128, 16, 4, 64, torch.float16),
    "medium": (1, 2048, 32, 8, 128, torch.bfloat16),
    "large": (4, 8192, 32, 32, 128, torch.bfloat16),
}
BACKENDS = ("inductor", "liger", "liger_preserve", "ai_claude")
WARMUP = 5
INVOCATIONS = 5


@torch.no_grad()
def profile(workload, layout, backend, invocations=INVOCATIONS):
    gpu = select_rtx3090()
    torch.manual_seed(42)
    q_bhsd, k_bhsd, cos, sin = generate_inputs(*WORKLOADS[workload])
    q, k = generate_layouts(q_bhsd, k_bhsd)[layout]
    del q_bhsd, k_bhsd

    if backend == "inductor":
        fn = torch.compile(rope_pytorch, backend="inductor", fullgraph=True, dynamic=False)
    else:
        fn = {"liger": rope_liger, "liger_preserve": rope_liger_preserve, "ai_claude": rope_triton}[backend]
    details = validate(fn, q, k, cos, sin, check_layout=True)
    expected_mutation = backend == "liger" and layout == "bshd"
    if (
        not details["correct"] or details["cos_mutated"] or details["sin_mutated"]
        or details["q_mutated"] != expected_mutation or details["k_mutated"] != expected_mutation
        or details["q_output_layout"] == "unsupported" or details["k_output_layout"] == "unsupported"
    ):
        raise RuntimeError(f"Unexpected preflight result for {backend}: {details}")
    print(f"{gpu.name} | {workload} | {layout} | {backend} | validation={details}", flush=True)

    if expected_mutation:
        q_warm, k_warm = q.clone(), k.clone()
        for _ in range(WARMUP):
            q_warm.copy_(q)
            k_warm.copy_(k)
            fn(q_warm, k_warm, cos, sin)
        # All copies happen before capture. Each invocation mutates its own buffers.
        inputs = [(q.clone(), k.clone()) for _ in range(invocations)]
        assert all(q_in.stride() == q.stride() and k_in.stride() == k.stride() for q_in, k_in in inputs)
    else:
        for _ in range(WARMUP):
            fn(q, k, cos, sin)
        inputs = [(q, k)] * invocations

    torch.cuda.synchronize()
    with torch.cuda.nvtx.range("rope_capture"):
        for index, (q_in, k_in) in enumerate(inputs, start=1):
            name = f"rope/{workload}/{layout}/{backend}/{index}"
            with torch.cuda.nvtx.range(name):
                output = fn(q_in, k_in, cos, sin)
            torch.cuda.synchronize()
            del output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, choices=WORKLOADS)
    parser.add_argument("--layout", required=True, choices=("bhsd", "bshd"))
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument("--invocations", type=int, default=INVOCATIONS)
    args = parser.parse_args()
    if args.backend == "liger_preserve" and args.layout != "bshd":
        parser.error("liger_preserve is only part of the BSHD comparison")
    if args.invocations < 1:
        parser.error("--invocations must be positive")
    profile(args.workload, args.layout, args.backend, args.invocations)
