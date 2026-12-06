
from reproduction import require_work_copy

import csv
import itertools
import random
import statistics
from pathlib import Path

import torch

from liger_kernel.ops.rope import LigerRopeFunction
from benchmark_utils import benchmark


# Experiment configurations
BATCH_SIZES = [1, 4]
SEQ_LENGTHS = [128, 512, 2048, 8192]

HEAD_CONFIGS = [
    (16, 4),
    (32, 8),
    (32, 32),
]

HEAD_DIMS = [64, 128]

DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}

BASE = 10000.0
DEVICE = "cuda"
TRIALS = 3

ATOL = 1e-2
RTOL = 1e-2

torch.manual_seed(42)
rng = random.Random(42)


def generate_inputs(b, s, h_q, h_kv, d, dtype, *, position_start=0, q_stride=None, k_stride=None):

    def normal(heads, stride):
        shape = (b, heads, s, d)
        if stride is not None:
            return torch.empty_strided(shape, stride, device=DEVICE, dtype=dtype).normal_()
        return torch.randn(shape, device=DEVICE, dtype=dtype)

    q = normal(h_q, q_stride)
    k = normal(h_kv, k_stride)

    inv_freq = 1.0 / (
        BASE ** (
            torch.arange(
                0, d, 2,
                device=DEVICE,
                dtype=torch.float32
            ) / d
        )
    )

    positions = torch.arange(
        position_start, position_start + s,
        device=DEVICE,
        dtype=torch.float32
    )

    freqs = torch.outer(positions, inv_freq)

    emb = torch.cat((freqs, freqs), dim=-1)

    cos = emb.cos().to(dtype).unsqueeze(0)
    sin = emb.sin().to(dtype).unsqueeze(0)

    return q, k, cos, sin

def rotate_half(x):
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]

    return torch.cat((-x2, x1), dim=-1)


def rope_pytorch(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)

    return q_embed, k_embed


def rope_reference_fp32(q, k, cos, sin):
    q = q.float()
    k = k.float()

    cos = cos.float().unsqueeze(1)
    sin = sin.float().unsqueeze(1)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)

    return q_embed, k_embed


def rope_liger(q, k, cos, sin):
    return LigerRopeFunction.apply(
        q, k, cos, sin, None, 1
    )


def run_configuration(b, s, h_q, h_kv, d, dtype_name, dtype):

    torch.compiler.reset()

    compiled_fn = torch.compile(
        rope_pytorch,
        backend="inductor",
        fullgraph=True,
        dynamic=False,
    )

    q, k, cos, sin = generate_inputs(
        b, s, h_q, h_kv, d, dtype
    )

    backends = {
        "eager": rope_pytorch,
        "inductor": compiled_fn,
        "liger": rope_liger,
    }

    # Validate correctness
    errors = {}
    valid_backends = {}

    with torch.no_grad():

        q_ref, k_ref = rope_reference_fp32(
            q, k, cos, sin
        )

        for name, fn in backends.items():

            q_input = q.clone()
            k_input = k.clone()
            cos_input = cos.clone()
            sin_input = sin.clone()

            q_out, k_out = fn(
                q_input, k_input, cos_input, sin_input
            )

            assert q_out.shape == q.shape
            assert k_out.shape == k.shape

            assert q_out.dtype == dtype
            assert k_out.dtype == dtype

            q_error = (
                q_out.float() - q_ref
            ).abs()

            k_error = (
                k_out.float() - k_ref
            ).abs()

            q_correct = torch.allclose(
                q_out.float(),
                q_ref,
                atol=ATOL,
                rtol=RTOL,
            )

            k_correct = torch.allclose(
                k_out.float(),
                k_ref,
                atol=ATOL,
                rtol=RTOL,
            )

            correct = q_correct and k_correct

            mutated = (
                not torch.equal(q_input, q)
                or not torch.equal(k_input, k)
                or not torch.equal(cos_input, cos)
                or not torch.equal(sin_input, sin)
            )

            errors[name] = {
                "correct": correct,
                "mutated": mutated,
                "q_max_abs_error": q_error.max().item(),
                "q_mean_abs_error": q_error.mean().item(),
                "k_max_abs_error": k_error.max().item(),
                "k_mean_abs_error": k_error.mean().item(),
            }

            if not mutated and (correct or name == "eager"):
                valid_backends[name] = fn

            print(
                f"  {name}: "
                f"correct={correct}, "
                f"mutated={mutated}, "
                f"q_mean_error={errors[name]['q_mean_abs_error']:.8f}, "
                f"k_mean_error={errors[name]['k_mean_abs_error']:.8f}"
            )

            del q_input, k_input, cos_input, sin_input
            del q_out, k_out
            del q_error, k_error

        del q_ref, k_ref

    # Benchmark valid implementations
    timings = {
        name: [] for name in valid_backends
    }

    for trial in range(TRIALS):

        names = list(valid_backends)
        rng.shuffle(names)

        for name in names:

            fn = valid_backends[name]

            result = benchmark(
                lambda: fn(q, k, cos, sin),
                warmup=50,
                rep=100,
            )

            timings[name].append(
                result["median_us"]
            )

    # Construct result rows
    rows = []

    total_elements = b * s * (h_q + h_kv) * d

    for name in backends:

        samples = timings.get(name, [])

        latency = (
            statistics.median(samples)
            if samples else None
        )

        rows.append({
            "operator": "rope",
            "gpu": torch.cuda.get_device_name(0),
            "execution": "forward",
            "B": b,
            "S": s,
            "H_Q": h_q,
            "H_KV": h_kv,
            "D": d,
            "dtype": dtype_name,
            "backend": name,
            "latency_us": latency,
            "elements_per_sec": (
                total_elements / (latency * 1e-6)
                if latency else None
            ),
            "trial_min_us": min(samples) if samples else None,
            "trial_max_us": max(samples) if samples else None,
            **errors[name],
        })

    return rows

def main():
    require_work_copy()

    output_path = (
        Path(__file__).parent / "results" / "rope.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    configurations = list(itertools.product(
        BATCH_SIZES,
        SEQ_LENGTHS,
        HEAD_CONFIGS,
        HEAD_DIMS,
        DTYPES.items(),
    ))

    fieldnames = [
        "operator",
        "gpu",
        "execution",
        "B",
        "S",
        "H_Q",
        "H_KV",
        "D",
        "dtype",
        "backend",
        "latency_us",
        "elements_per_sec",
        "trial_min_us",
        "trial_max_us",
        "correct",
        "mutated",
        "q_max_abs_error",
        "q_mean_abs_error",
        "k_max_abs_error",
        "k_mean_abs_error",
    ]

    print("GPU:", torch.cuda.get_device_name(0))
    print("Total configurations:", len(configurations))

    with output_path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for i, config in enumerate(configurations):

            b, s, heads, d, dtype_config = config

            h_q, h_kv = heads
            dtype_name, dtype = dtype_config

            print(
                f"\n[{i + 1}/{len(configurations)}] "
                f"B={b}, S={s}, "
                f"H_Q={h_q}, H_KV={h_kv}, "
                f"D={d}, dtype={dtype_name}",
                flush=True,
            )

            rows = run_configuration(
                b, s, h_q, h_kv, d,
                dtype_name, dtype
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
                        "INELIGIBLE"
                    )

            f.flush()

            # Identify eligible optimized backends
            optimized = [
                row for row in rows
                if row["backend"] != "eager"
                and row["correct"]
                and not row["mutated"]
                and row["latency_us"] is not None
            ]

            optimized.sort(
                key=lambda row: row["latency_us"]
            )

            if len(optimized) == 2:

                fastest = optimized[0]
                slowest = optimized[1]

                relative_gap = (
                    slowest["latency_us"]
                    / fastest["latency_us"]
                ) - 1

                if relative_gap <= 0.03:
                    print("  Winner: tie")
                else:
                    print(
                        "  Winner:", fastest["backend"]
                    )

            elif len(optimized) == 1:
                print(
                    "  Only eligible backend:",
                    optimized[0]["backend"]
                )

            else:
                print("  No eligible optimized backends")

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
