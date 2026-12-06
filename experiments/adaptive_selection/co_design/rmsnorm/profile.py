"""Run validated, steady-state RMSNorm forwards in Nsight capture ranges."""

import argparse
import json

import torch

from reproduction import select_rtx3090

from co_design.rmsnorm.collect import CASES
from generated.rmsnorm_claude.implementation import rmsnorm_triton
from sweep_rmsnorm import rmsnorm_liger, rmsnorm_pytorch
from sweep_rmsnorm_ai import validate


WORKLOADS = dict(zip(("decode", "head", "medium", "large"), CASES, strict=True))
BACKENDS = ("liger", "inductor", "ai_claude")
NSYS_INVOCATIONS = 5


@torch.no_grad()
def profile(workload, backend, invocations):
    gpu = select_rtx3090()
    torch.manual_seed(42)
    _, n, h, dtype_name, eps, benchmark = WORKLOADS[workload]
    dtype = torch.float16 if dtype_name == "fp16" else torch.bfloat16
    x = torch.randn(n, h, device="cuda", dtype=dtype)
    weight = torch.rand(h, device="cuda", dtype=dtype) + 0.5

    if backend == "inductor":
        fn = torch.compile(rmsnorm_pytorch, backend="inductor", fullgraph=True, dynamic=False)
    else:
        fn = {"liger": rmsnorm_liger, "ai_claude": rmsnorm_triton}[backend]

    xf = x.float()
    reference = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()
    del xf
    checks, contract_ok = validate(fn, x, weight, reference, eps=eps)
    del reference
    print(json.dumps(dict(workload=workload, n=n, h=h, dtype=dtype_name, epsilon=eps,
                          benchmark=benchmark, backend=backend, gpu=gpu.name,
                          checks=checks, contract_ok=contract_ok)), flush=True)
    if not checks["correct"] or not contract_ok:
        raise RuntimeError(f"Preflight failed for {workload}/{backend}: {checks}")

    for _ in range(5):
        fn(x, weight, eps)
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range("rmsnorm_capture"):
        for i in range(1, invocations + 1):
            with torch.cuda.nvtx.range(f"rmsnorm/{workload}/{backend}/{i}"):
                output = fn(x, weight, eps)
            torch.cuda.synchronize()
            del output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--invocations", type=int, default=NSYS_INVOCATIONS)
    args = parser.parse_args()
    if args.invocations < 1:
        parser.error("--invocations must be positive")
    profile(args.workload, args.backend, args.invocations)
