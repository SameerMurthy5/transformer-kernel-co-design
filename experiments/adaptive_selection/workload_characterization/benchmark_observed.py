"""Benchmark only the new configurations in the Transformer trace manifest."""

from reproduction import require_work_copy

import argparse
import json
import random
import statistics

import torch
from torch.nn import functional as F

from benchmark_rope_layout import direct_trial, rope_liger_preserve, validate as validate_rope
from benchmark_utils import benchmark
from generated.rmsnorm_claude.implementation import rmsnorm_triton
from generated.rope_claude.implementation import rope_triton
from generated.swiglu_claude.implementation import swiglu_triton
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from sweep_rmsnorm import rmsnorm_pytorch
from sweep_rmsnorm_ai import validate as validate_rmsnorm
from sweep_rope import generate_inputs, rope_liger, rope_pytorch
from sweep_swiglu import swiglu_liger, swiglu_pytorch, validate as validate_swiglu

from .plan_benchmarks import ROOT


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def rmsnorm_cases(spec):
    dtype = DTYPES[spec["dtype"]]
    width = spec["width"]
    strided = spec["strided"]
    if strided:
        x = torch.empty_strided(strided["shape"], strided["stride"], device="cuda", dtype=dtype).normal_()
    else:
        x = torch.randn(spec["n"], width, device="cuda", dtype=dtype)
    offset = float(spec["casting"] == "gemma")
    epsilon = spec["epsilon"]
    weight = torch.rand(width, device="cuda", dtype=dtype) + (0.5 - offset)
    xf = x.float()
    reference = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + epsilon) * (weight.float() + offset)

    def gemma_pytorch(input, scale, eps):
        xf = input.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * (scale.float() + 1.0)).to(input.dtype)

    def liger(input, scale, eps):
        return LigerRMSNormFunction.apply(input, scale, eps, offset, spec["casting"])

    def claude_gemma(input, scale, eps):
        # Model weight is stored without its unit offset. Include the adapter in timing.
        return rmsnorm_triton(input, scale.float() + 1.0, eps)

    eager = gemma_pytorch if offset else rmsnorm_pytorch
    return (
        (x, weight, epsilon), eager, liger, claude_gemma if offset else rmsnorm_triton,
        lambda fn: validate_rmsnorm(fn, x, weight, reference, eps=epsilon, match_input_layout=bool(strided)),
    )


def swiglu_cases(spec):
    gate = torch.randn(spec["n"], spec["width"], device="cuda", dtype=DTYPES[spec["dtype"]])
    up = torch.randn_like(gate)
    reference = F.silu(gate.float()) * up.float()
    return (
        (gate, up), swiglu_pytorch, swiglu_liger, swiglu_triton,
        lambda fn: validate_swiglu(fn, gate, up, reference),
    )


def rope_cases(spec):
    b, hq, s, d = spec["q_shape"]
    args = generate_inputs(
        b, s, hq, spec["k_shape"][1], d, DTYPES[spec["dtype"]],
        position_start=spec["representative_position"], q_stride=spec["q_stride"], k_stride=spec["k_stride"],
    )
    if list(args[2].shape) != spec["cos_shape"] or list(args[2].stride()) != spec["cos_stride"]:
        raise ValueError(f"{spec['id']}: generated positional tensor differs from the traced layout")

    def check(fn):
        result = validate_rope(fn, *args, check_layout=True)
        layout_ok = not any(result[f"{tensor}_output_layout"] == "unsupported" for tensor in ("q", "k"))
        return result, layout_ok and not (result["cos_mutated"] or result["sin_mutated"])

    return args, rope_pytorch, rope_liger, rope_triton, check


@torch.no_grad()
def run(spec, rng):
    operator = spec["operator"]
    torch.compiler.reset()
    inputs, eager, liger, claude, check = {
        "rmsnorm": rmsnorm_cases, "swiglu": swiglu_cases, "rope": rope_cases,
    }[operator](spec)
    backends = {
        "eager": eager,
        "inductor": torch.compile(eager, fullgraph=True, dynamic=False, backend="inductor"),
        "liger": liger,
        "ai_claude": claude,
    }
    if operator == "rope" and spec["layout"] in ("bshd", "both_singleton"):
        backends["liger_preserve"] = rope_liger_preserve
    rows = {}
    timings = {}
    for name, fn in backends.items():
        row = dict(id=spec["id"], operator=operator, backend=name, eligible=False, eligible_preservation=False)
        rows[name] = row
        try:
            validation, contract = check(fn)
        except Exception as exc:
            row.update(failure_stage="validation_call", failure_detail=f"{type(exc).__name__}: {exc}")
            continue
        row.update(validation)
        mutates = row.get("mutated", False)
        if operator == "rope" and mutates and (name != "liger" or not spec["mutation_safe"]):
            contract = False
        if not contract:
            row["failure_stage"] = "input_or_output_contract"
        elif not row["correct"]:
            row["failure_stage"] = "fp32_correctness"
        if contract and (row["correct"] or name == "eager"):
            timings[name] = []

    del check
    for trial in range(3):
        order = list(timings)
        rng.shuffle(order)
        for name in order:
            fn = backends[name]
            row = rows[name]
            try:
                if operator == "rope":
                    latency, stability = direct_trial(fn, *inputs, row["mutated"])
                    if stability:
                        row.setdefault("stability_trials", []).append(stability)
                    if stability and not (stability["q_finite"] and stability["k_finite"]):
                        row["failure_stage"] = "nonfinite_repeated_rotation"
                        del timings[name]
                        continue
                else:
                    latency = benchmark(lambda: fn(*inputs), warmup=50, rep=100)["median_us"]
                timings[name].append(latency)
            except Exception as exc:
                row.update(failure_stage=f"trial_{trial + 1}", failure_detail=f"{type(exc).__name__}: {exc}")
                del timings[name]
    for name, values in timings.items():
        row = rows[name]
        row.update(
            eligible=name != "eager",
            eligible_preservation=name != "eager" and not row.get("mutated", False),
            latency_us=statistics.median(values), trial_min_us=min(values), trial_max_us=max(values),
        )
    return list(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", required=True, choices=("rmsnorm", "swiglu", "rope"))
    args = parser.parse_args()
    require_work_copy()
    gpu = torch.cuda.get_device_name(0)
    if not gpu.endswith("RTX 3090"):
        raise RuntimeError(f"Expected RTX 3090, got {gpu}")
    torch.manual_seed(42)
    rng = random.Random(42)
    manifest = json.loads((ROOT / "benchmark_manifest.json").read_text())
    selected = [spec for spec in manifest if spec["operator"] == args.operator and not spec["covered"]]
    output = ROOT / f"observed_{args.operator}.jsonl"
    print(f"{gpu} | {args.operator} | {len(selected)} additional workloads", flush=True)
    with output.open("x") as file:
        for spec in selected:
            rows = run(spec, rng)
            for row in rows:
                file.write(json.dumps(row) + "\n")
            file.flush()
            print(spec["id"], [(r["backend"], r.get("latency_us"), r.get("failure_stage")) for r in rows], flush=True)


if __name__ == "__main__":
    main()
