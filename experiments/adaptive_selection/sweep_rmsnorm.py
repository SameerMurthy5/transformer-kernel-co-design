
from reproduction import require_work_copy

import csv
import itertools
import random
import statistics
from pathlib import Path

import torch

from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from benchmark_utils import benchmark


# Experiment configurations
TOKEN_COUNTS = [128, 512, 2048, 8192]
HIDDEN_DIMS = [1024, 2048, 4096, 8192]

DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}

EPS = 1e-6
DEVICE = "cuda"
TRIALS = 3

torch.manual_seed(42)
rng = random.Random(42)

# PyTorch eager implementation
def rmsnorm_pytorch(x, weight, eps):
    input_dtype = x.dtype
    x = x.float()

    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)

    return x.to(input_dtype) * weight


# Liger Triton implementation
def rmsnorm_liger(x, weight, eps):
    return LigerRMSNormFunction.apply(
        x, weight, eps, 0.0, "llama"
    )


def run_configuration(n, h, dtype_name, dtype):

    torch.compiler.reset()

    compiled_fn = torch.compile(
        rmsnorm_pytorch,
        backend="inductor",
        fullgraph=True,
        dynamic=False,
    )

    x = torch.randn(
        n, h,
        device=DEVICE,
        dtype=dtype
    )

    weight = torch.rand(
        h,
        device=DEVICE,
        dtype=dtype
    ) + 0.5

    backends = {
        "eager": lambda: rmsnorm_pytorch(x, weight, EPS),
        "inductor": lambda: compiled_fn(x, weight, EPS),
        "liger": lambda: rmsnorm_liger(x, weight, EPS),
    }

    # validate correctness
    errors = {}
    valid_backends = {}

    with torch.no_grad():
        reference = rmsnorm_pytorch(x, weight, EPS)

        for name, fn in backends.items():
            output = fn()

            error = (output.float() - reference.float()).abs()

            correct = torch.allclose(
                output,
                reference,
                atol=1e-2,
                rtol=1e-2,
            )

            errors[name] = {
                "correct": correct,
                "max_abs_error": error.max().item(),
                "mean_abs_error": error.mean().item(),
            }

            if correct:
                valid_backends[name] = fn

        del reference, output, error
    
    # Print correctness results
    for name, result in errors.items():
        print(
            f"  {name}: "
            f"correct={result['correct']}, "
            f"max_error={result['max_abs_error']:.6f}, "
            f"mean_error={result['mean_abs_error']:.6f}"
        )
    
    # Benchmark valid implementations
    timings = {
        name: [] for name in valid_backends
    }

    for trial in range(TRIALS):
        names = list(valid_backends)
        rng.shuffle(names)

        for name in names:
            result = benchmark(
                valid_backends[name],
                warmup=50,
                rep=100,
            )

            timings[name].append(
                result["median_us"]
            )

    
    # Construct result rows
    rows = []

    for name in backends:
        samples = timings.get(name, [])

        latency = (
            statistics.median(samples)
            if samples else None
        )

        rows.append({
            "operator": "rmsnorm",
            "gpu": torch.cuda.get_device_name(0),
            "execution": "forward",
            "N": n,
            "H": h,
            "dtype": dtype_name,
            "backend": name,
            "latency_us": latency,
            "elements_per_sec": (
                n * h / (latency * 1e-6)
                if latency else None
            ),
            "trial_min_us": min(samples) if samples else None,
            "trial_max_us": max(samples) if samples else None,
            **errors[name],
        })

    return rows




def main():
    require_work_copy()
    output_path = Path(__file__).parent / "results" / "rmsnorm.csv"
    output_path.parent.mkdir(exist_ok=True)

    configurations = list(itertools.product(
        TOKEN_COUNTS,
        HIDDEN_DIMS,
        DTYPES.items(),
    ))

    fieldnames = [
        "operator",
        "gpu",
        "execution",
        "N",
        "H",
        "dtype",
        "backend",
        "latency_us",
        "elements_per_sec",
        "trial_min_us",
        "trial_max_us",
        "correct",
        "max_abs_error",
        "mean_abs_error",
    ]

    print("GPU:", torch.cuda.get_device_name(0))
    print("Total configurations:", len(configurations))

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for i, (n, h, dtype_config) in enumerate(configurations):
            dtype_name, dtype = dtype_config

            print(
                f"\n[{i + 1}/{len(configurations)}] "
                f"N={n}, H={h}, dtype={dtype_name}",
                flush=True,
            )

            rows = run_configuration(
                n, h, dtype_name, dtype
            )

            for row in rows:
                writer.writerow(row)

                latency = row["latency_us"]

                if latency is not None:
                    print(
                        f"  {row['backend']:<10} "
                        f"{latency:>10.3f} us"
                    )
                else:
                    print(
                        f"  {row['backend']:<10} "
                        "FAILED CORRECTNESS"
                    )

            f.flush()

            # Identify fastest optimized backend
            optimized = [
                row for row in rows
                if row["correct"]
                and row["backend"] != "eager"
                and row["latency_us"] is not None
            ]

            if optimized:
                winner = min(
                    optimized,
                    key=lambda row: row["latency_us"]
                )

                print("  Winner:", winner["backend"])

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()



