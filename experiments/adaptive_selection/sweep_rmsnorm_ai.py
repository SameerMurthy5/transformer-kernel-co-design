"""Benchmark the original Claude RMSNorm implementation and existing baselines."""

from reproduction import require_work_copy

import argparse
import csv
import importlib.util
import itertools
import random
import statistics
from pathlib import Path

import torch

from benchmark_utils import benchmark
from sweep_rmsnorm import DTYPES, EPS, HIDDEN_DIMS, TOKEN_COUNTS, TRIALS, rmsnorm_liger, rmsnorm_pytorch


ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "generated" / "rmsnorm_claude" / "implementation.py"
PILOT = ((128, 1024, "fp16"), (2048, 4096, "bf16"), (8192, 8192, "bf16"))
ATOL = RTOL = 1e-2
FIELDS = (
    "operator", "gpu", "execution", "N", "H", "dtype", "backend",
    "correct", "max_abs_error", "mean_abs_error", "x_preserved", "weight_preserved",
    "output_shape", "output_dtype", "output_stride", "output_contiguous", "eligible",
    "latency_us", "elements_per_sec", "trial_min_us", "trial_max_us",
    "failure_stage", "failure_detail",
)


def load_candidate(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing complete original Claude implementation: {path}")
    spec = importlib.util.spec_from_file_location("rmsnorm_claude_original", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "rmsnorm_triton", None)
    if not callable(fn):
        raise ValueError("Original implementation must define rmsnorm_triton(x, weight, eps)")
    return fn


def validate(fn, x, weight, reference, *, eps=EPS, match_input_layout=False):
    x_work, weight_work = x.clone(), weight.clone()
    output = fn(x_work, weight_work, eps)
    torch.cuda.synchronize(x.device)
    shape_and_device_ok = output.shape == x.shape and output.device == x.device
    correct = False
    max_error = mean_error = None
    if shape_and_device_ok:
        output_fp32 = output.float()
        correct = torch.allclose(output_fp32, reference, atol=ATOL, rtol=RTOL)
        error = (output_fp32 - reference).abs()
        max_error, mean_error = error.max().item(), error.mean().item()
    checks = {
        "correct": correct,
        "max_abs_error": max_error,
        "mean_abs_error": mean_error,
        "x_preserved": torch.equal(x_work, x),
        "weight_preserved": torch.equal(weight_work, weight),
        "output_shape": tuple(output.shape),
        "output_dtype": str(output.dtype),
        "output_stride": output.stride(),
        "output_contiguous": output.is_contiguous(),
    }
    layout_ok = checks["output_contiguous"]
    if match_input_layout and shape_and_device_ok:
        layout_ok = all(size == 1 or left == right for size, left, right in zip(x.shape, x.stride(), output.stride()))
    contract_ok = (
        shape_and_device_ok and output.dtype == x.dtype and layout_ok
        and checks["x_preserved"] and checks["weight_preserved"]
    )
    return checks, contract_ok


@torch.no_grad()
def run_configuration(n, h, dtype_name, gpu, ai_claude, rng):
    dtype = DTYPES[dtype_name]
    torch.compiler.reset()
    x = torch.randn(n, h, device="cuda", dtype=dtype)
    weight = torch.rand(h, device="cuda", dtype=dtype) + 0.5
    x_fp32 = x.float()
    reference = x_fp32 * torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + EPS) * weight.float()
    del x_fp32

    backends = {
        "eager": rmsnorm_pytorch,
        "inductor": torch.compile(rmsnorm_pytorch, backend="inductor", fullgraph=True, dynamic=False),
        "liger": rmsnorm_liger,
        "ai_claude": ai_claude,
    }
    rows = {}
    timings = {}
    for name, fn in backends.items():
        row = {
            "operator": "rmsnorm", "gpu": gpu, "execution": "forward",
            "N": n, "H": h, "dtype": dtype_name, "backend": name,
            "eligible": False,
        }
        rows[name] = row
        try:
            checks, contract_ok = validate(fn, x, weight, reference)
        except Exception as exc:
            row.update(failure_stage="first_call", failure_detail=f"{type(exc).__name__}: {exc}")
            continue
        row.update(checks)
        if not contract_ok:
            row.update(failure_stage="output_or_input_contract")
        elif not checks["correct"]:
            row.update(failure_stage="fp32_correctness")
        if contract_ok and (checks["correct"] or name == "eager"):
            timings[name] = []
    del reference

    for trial in range(TRIALS):
        names = list(timings)
        rng.shuffle(names)
        for name in names:
            fn = backends[name]
            try:
                timings[name].append(benchmark(lambda: fn(x, weight, EPS), warmup=50, rep=100)["median_us"])
            except Exception as exc:
                rows[name].update(failure_stage=f"trial_{trial + 1}", failure_detail=f"{type(exc).__name__}: {exc}")
                del timings[name]

    for name, samples in timings.items():
        latency = statistics.median(samples)
        rows[name].update(
            eligible=name != "eager",
            latency_us=latency,
            elements_per_sec=n * h * 1e6 / latency,
            trial_min_us=min(samples),
            trial_max_us=max(samples),
        )
    return list(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run all 32 workloads instead of the pilot.")
    args = parser.parse_args()
    require_work_copy()
    ai_claude = load_candidate(ORIGINAL)
    gpu = torch.cuda.get_device_name()
    if "RTX 3090" not in gpu or "3090 Ti" in gpu:
        raise RuntimeError(f"Expected RTX 3090, found {gpu}")
    configurations = tuple(itertools.product(TOKEN_COUNTS, HIDDEN_DIMS, DTYPES)) if args.full else PILOT
    suffix = "" if args.full else "_pilot"
    path = ROOT / "results" / f"rmsnorm_ai_claude{suffix}.csv"
    torch.manual_seed(42)
    rng = random.Random(42)
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for n, h, dtype in configurations:
            print(f"N={n}, H={h}, dtype={dtype}", flush=True)
            rows = run_configuration(n, h, dtype, gpu, ai_claude, rng)
            writer.writerows(rows)
            file.flush()
            for row in rows:
                latency = row.get("latency_us")
                timing = f"{latency:.3f} µs" if latency is not None else "untimed"
                print(f"  {row['backend']}: {timing}, eligible={row['eligible']}, "
                      f"status={row.get('failure_stage', 'ok')}")
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
