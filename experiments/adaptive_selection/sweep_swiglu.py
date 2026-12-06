"""Benchmark forward SwiGLU on separate, contiguous gate and up tensors."""

from reproduction import require_work_copy

import argparse
import csv
import itertools
import random
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmark_utils import benchmark
from liger_kernel.ops.swiglu import LigerSiLUMulFunction


TOKEN_COUNTS = (128, 512, 2048, 8192)
INTERMEDIATE_DIMS = (4096, 8192, 11008, 14336)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
PILOT = ((128, 4096, "fp16"), (2048, 11008, "bf16"), (8192, 14336, "bf16"))
TRIALS = 3
ATOL = 1e-2
RTOL = 1e-2
BACKENDS = ("eager", "inductor", "liger")
FIELDS = (
    "operator", "gpu", "execution", "N", "I", "dtype", "backend",
    "gate_stride", "up_stride", "output_shape", "output_dtype", "output_stride",
    "output_contiguous", "aliases_gate", "aliases_up", "gate_mutated", "up_mutated",
    "correct", "max_abs_error", "mean_abs_error", "eligible",
    "latency_us", "elements_per_sec", "trial_min_us", "trial_max_us",
    "failure_stage", "failure_detail",
)


def swiglu_pytorch(gate, up):
    # Materialized eager SiLU has the input dtype, matching Liger's cast before multiplication.
    return F.silu(gate) * up


def swiglu_liger(gate, up):
    return LigerSiLUMulFunction.apply(gate, up)


def validate(fn, gate, up, reference):
    gate_work, up_work = gate.clone(), up.clone()
    output = fn(gate_work, up_work)
    gate_mutated = not torch.equal(gate_work, gate)
    up_mutated = not torch.equal(up_work, up)
    output_storage = output.untyped_storage().data_ptr()
    aliases_gate = output_storage == gate_work.untyped_storage().data_ptr()
    aliases_up = output_storage == up_work.untyped_storage().data_ptr()
    contiguous = output.is_contiguous()
    output_matches = output.shape == gate.shape and output.dtype == gate.dtype and output.device == gate.device
    correct = False
    max_error = mean_error = None
    if output.shape == reference.shape and output.device == reference.device:
        output_fp32 = output.float()
        correct = output_matches and torch.allclose(output_fp32, reference, atol=ATOL, rtol=RTOL)
        error = (output_fp32 - reference).abs()
        max_error, mean_error = error.max().item(), error.mean().item()

    layout_and_mutation_ok = (
        output_matches and contiguous and not (gate_mutated or up_mutated or aliases_gate or aliases_up)
    )
    return {
        "output_shape": tuple(output.shape),
        "output_dtype": str(output.dtype),
        "output_stride": output.stride(),
        "output_contiguous": contiguous,
        "aliases_gate": aliases_gate,
        "aliases_up": aliases_up,
        "gate_mutated": gate_mutated,
        "up_mutated": up_mutated,
        "correct": correct,
        "max_abs_error": max_error,
        "mean_abs_error": mean_error,
    }, layout_and_mutation_ok


@torch.no_grad()
def run_configuration(n, width, dtype_name, gpu, rng, *, ai_claude=None):
    dtype = DTYPES[dtype_name]
    gate = torch.randn(n, width, device="cuda", dtype=dtype)
    up = torch.randn_like(gate)
    # Promote the supplied values before SiLU and keep the product in FP32.
    reference = F.silu(gate.float()) * up.float()
    torch.compiler.reset()
    backends = {
        "eager": swiglu_pytorch,
        "inductor": torch.compile(swiglu_pytorch, backend="inductor", fullgraph=True, dynamic=False),
        "liger": swiglu_liger,
    }
    if ai_claude is not None:
        backends["ai_claude"] = ai_claude
    checks = {}
    timings = {}
    for name, fn in backends.items():
        try:
            result, layout_and_mutation_ok = validate(fn, gate, up, reference)
        except Exception as exc:
            checks[name] = {
                "eligible": False, "failure_stage": "validation_call",
                "failure_detail": f"{type(exc).__name__}: {exc}",
            }
            continue
        result["eligible"] = False
        if not layout_and_mutation_ok:
            result["failure_stage"] = "output_or_input_contract"
        elif not result["correct"]:
            result["failure_stage"] = "fp32_correctness"
        checks[name] = result
        if layout_and_mutation_ok and (result["correct"] or name == "eager"):
            timings[name] = []
    del reference

    for trial in range(TRIALS):
        names = list(timings)
        rng.shuffle(names)
        for name in names:
            fn = backends[name]
            try:
                result = benchmark(lambda: fn(gate, up), warmup=50, rep=100)
                timings[name].append(result["median_us"])
            except Exception as exc:
                del timings[name]
                checks[name].update(
                    failure_stage=f"trial_{trial + 1}",
                    failure_detail=f"{type(exc).__name__}: {exc}",
                )

    rows = []
    for name in backends:
        samples = timings.get(name)
        latency = statistics.median(samples) if samples else None
        rows.append({
            "operator": "swiglu", "gpu": gpu, "execution": "forward",
            "N": n, "I": width, "dtype": dtype_name, "backend": name,
            "gate_stride": gate.stride(), "up_stride": up.stride(),
            **checks[name],
            "eligible": name != "eager" and latency is not None,
            "latency_us": latency,
            "elements_per_sec": n * width * 1e6 / latency if latency else None,
            "trial_min_us": min(samples) if samples else None,
            "trial_max_us": max(samples) if samples else None,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run the full grid instead of the pilot.")
    parser.add_argument("--ai-claude", action="store_true", help="Include the archived Claude implementation.")
    args = parser.parse_args()
    require_work_copy()
    configurations = tuple(itertools.product(TOKEN_COUNTS, INTERMEDIATE_DIMS, DTYPES)) if args.full else PILOT
    ai_claude = None
    if args.ai_claude:
        from generated.swiglu_claude.implementation import swiglu_triton

        ai_claude = swiglu_triton
    label = "_ai_claude" if ai_claude is not None else ""
    suffix = "" if args.full else "_pilot"
    filename = f"swiglu{label}{suffix}.csv"
    path = Path(__file__).parent / "results" / filename
    path.parent.mkdir(exist_ok=True)
    torch.manual_seed(42)
    rng = random.Random(42)
    gpu = torch.cuda.get_device_name()
    if ai_claude is not None and not gpu.endswith("RTX 3090"):
        raise RuntimeError(f"Expected RTX 3090 for the Claude comparison, found {gpu}")
    backend_count = len(BACKENDS) + (ai_claude is not None)
    print(f"{gpu} | {len(configurations)} workloads | {len(configurations) * backend_count} expected rows")

    failures = []
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for n, width, dtype in configurations:
            print(f"N={n}, I={width}, dtype={dtype}", flush=True)
            rows = run_configuration(n, width, dtype, gpu, rng, ai_claude=ai_claude)
            writer.writerows(rows)
            file.flush()
            for row in rows:
                latency = row["latency_us"]
                timing = f"{latency:.3f} µs" if latency is not None else "no latency"
                print(f"  {row['backend']:>9}  {timing}  correct={row.get('correct')}  "
                      f"eligible={row['eligible']}  status={row.get('failure_stage', 'ok')}")
                if latency is None:
                    failures.append((n, width, dtype, row["backend"]))
    print(f"Results saved to {path}")
    if not args.full and failures:
        raise RuntimeError(f"Pilot produced untimed rows: {failures}")


if __name__ == "__main__":
    main()
