
import torch

from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from benchmark_utils import benchmark


# Experiment configuration
N = 2048
H = 4096
DTYPE = torch.bfloat16
EPS = 1e-6
DEVICE = "cuda"

torch.manual_seed(42)


# PyTorch eager
def rmsnorm_pytorch(x, weight, eps):
    input_dtype = x.dtype
    x = x.float()

    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)

    return x.to(input_dtype) * weight


# TorchInductor
rmsnorm_compiled = torch.compile(
    rmsnorm_pytorch,
    backend="inductor",
    fullgraph=True
)


# Liger Triton
def rmsnorm_liger(x, weight, eps):
    return LigerRMSNormFunction.apply(
        x, weight, eps, 0.0, "llama"
    )


# Identical inputs for all implementations
x = torch.randn(N, H, device=DEVICE, dtype=DTYPE)
weight = torch.rand(H, device=DEVICE, dtype=DTYPE) + 0.5


# Register implementations
backends = {
    "PyTorch Eager": lambda: rmsnorm_pytorch(x, weight, EPS),
    "TorchInductor": lambda: rmsnorm_compiled(x, weight, EPS),
    "Liger Triton": lambda: rmsnorm_liger(x, weight, EPS)
}


print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Input shape: {x.shape}")
print(f"Datatype: {DTYPE}")
print()


# Verify correctness
with torch.no_grad():
    reference = rmsnorm_pytorch(x, weight, EPS)

    for name, fn in backends.items():
        torch.testing.assert_close(
            fn(),
            reference,
            atol=1e-2,
            rtol=1e-2
        )


# Benchmark implementations
results = {}

for name, fn in backends.items():
    results[name] = benchmark(fn)


# Report results
eager_latency = results["PyTorch Eager"]["median_us"]

print(
    f"{'Backend':<20}"
    f"{'Median (us)':>15}"
    f"{'P20 (us)':>12}"
    f"{'P80 (us)':>12}"
    f"{'Speedup':>12}"
)

print("-" * 71)

for name, result in results.items():
    speedup = eager_latency / result["median_us"]

    print(
        f"{name:<20}"
        f"{result['median_us']:>15.3f}"
        f"{result['p20_us']:>12.3f}"
        f"{result['p80_us']:>12.3f}"
        f"{speedup:>11.2f}x"
    )


winner = min(
    results,
    key=lambda name: results[name]["median_us"]
)

print(f"\nFastest backend: {winner}")

liger_latency = results["Liger Triton"]["median_us"]
inductor_latency = results["TorchInductor"]["median_us"]

print(
    f"Liger speedup over Inductor: "
    f"{inductor_latency / liger_latency:.3f}x"
)

