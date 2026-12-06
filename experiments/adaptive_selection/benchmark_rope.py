
import torch

from liger_kernel.ops.rope import LigerRopeFunction
from benchmark_utils import benchmark


# Experiment configuration
B = 1
S = 2048
H_Q = 32
H_KV = 8
D = 128

BASE = 10000.0
DTYPE = torch.bfloat16
DEVICE = "cuda"

ATOL = 1e-2
RTOL = 1e-2

torch.manual_seed(42)


# Generate input tensors
q = torch.randn(
    B, H_Q, S, D,
    device=DEVICE,
    dtype=DTYPE
)

k = torch.randn(
    B, H_KV, S, D,
    device=DEVICE,
    dtype=DTYPE
)


# Generate positional embeddings
inv_freq = 1.0 / (
    BASE ** (
        torch.arange(
            0, D, 2,
            device=DEVICE,
            dtype=torch.float32
        ) / D
    )
)

positions = torch.arange(
    S,
    device=DEVICE,
    dtype=torch.float32
)

freqs = torch.outer(positions, inv_freq)
emb = torch.cat((freqs, freqs), dim=-1)

cos = emb.cos().to(DTYPE).unsqueeze(0)
sin = emb.sin().to(DTYPE).unsqueeze(0)


# Rotate half of the features
def rotate_half(x):
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]

    return torch.cat((-x2, x1), dim=-1)


# PyTorch eager implementation
def rope_pytorch(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)

    return q_embed, k_embed


# FP32 numerical reference
def rope_reference_fp32(q, k, cos, sin):
    q = q.float()
    k = k.float()

    cos = cos.float().unsqueeze(1)
    sin = sin.float().unsqueeze(1)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)

    return q_embed, k_embed


# TorchInductor implementation
rope_compiled = torch.compile(
    rope_pytorch,
    backend="inductor",
    fullgraph=True,
    dynamic=False,
)


# Liger Triton implementation
def rope_liger(q, k, cos, sin):
    return LigerRopeFunction.apply(
        q, k, cos, sin, None, 1
    )


# Register backend implementations
backends = {
    "eager": rope_pytorch,
    "inductor": rope_compiled,
    "liger": rope_liger,
}


# Print experiment configuration
print("GPU:", torch.cuda.get_device_name(0))
print("Datatype:", DTYPE)
print("Query shape:", q.shape)
print("Key shape:", k.shape)


# Validate correctness
valid_backends = {}

with torch.no_grad():

    q_ref, k_ref = rope_reference_fp32(
        q, k, cos, sin
    )

    for name, fn in backends.items():

        q_input = q.clone()
        k_input = k.clone()

        q_out, k_out = fn(
            q_input, k_input, cos, sin
        )

        assert q_out.shape == q.shape
        assert k_out.shape == k.shape

        assert q_out.dtype == DTYPE
        assert k_out.dtype == DTYPE

        # Compare against FP32 reference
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

        # Check input mutation
        q_mutated = not torch.equal(q_input, q)
        k_mutated = not torch.equal(k_input, k)

        mutated = q_mutated or k_mutated

        print(f"\nBackend: {name}")
        print("Correct against FP32:", correct)
        print("Query max error:", q_error.max().item())
        print("Query mean error:", q_error.mean().item())
        print("Key max error:", k_error.max().item())
        print("Key mean error:", k_error.mean().item())
        print("Input mutated:", mutated)

        # Eager remains the performance baseline
        if not mutated and (correct or name == "eager"):
            valid_backends[name] = fn

    del q_ref, k_ref
    del q_out, k_out
    del q_input, k_input
    del q_error, k_error


# Benchmark implementations
results = {}

print("\nBenchmark results:")

for name, fn in valid_backends.items():

    result = benchmark(
        lambda: fn(q, k, cos, sin),
        warmup=100,
        rep=500,
    )

    results[name] = result

    print(f"\nBackend: {name}")

    print(
        f"  Median: {result['median_us']:.3f} us"
    )

    print(
        f"  P20:    {result['p20_us']:.3f} us"
    )

    print(
        f"  P80:    {result['p80_us']:.3f} us"
    )


# Calculate speedups
if "eager" in results:

    eager_latency = results["eager"]["median_us"]

    print("\nSpeedup over PyTorch eager:")

    for name, result in results.items():

        latency = result["median_us"]
        speedup = eager_latency / latency

        print(f"  {name}: {speedup:.3f}x")


# Compare optimized backends
if "inductor" in results and "liger" in results:

    inductor_latency = results["inductor"]["median_us"]
    liger_latency = results["liger"]["median_us"]

    ratio = inductor_latency / liger_latency

    print("\nLiger vs. Inductor:")
    print(f"  Inductor / Liger: {ratio:.4f}x")

    if liger_latency < inductor_latency:
        print("  Winner: Liger")

    elif inductor_latency < liger_latency:
        print("  Winner: Inductor")

    else:
        print("  Winner: Tie")
