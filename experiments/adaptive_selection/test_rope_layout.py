
import torch

from liger_kernel.ops.rope import _token_row
from benchmark_utils import benchmark


# Original RoPE benchmark configuration
B = 1
S = 2048
H_Q = 32
H_KV = 8
D = 128

DEVICE = "cuda"
DTYPE = torch.bfloat16

torch.manual_seed(42)


# Layout A: contiguous BHSD
q_a = torch.randn(
    B, H_Q, S, D,
    device=DEVICE,
    dtype=DTYPE
)

k_a = torch.randn(
    B, H_KV, S, D,
    device=DEVICE,
    dtype=DTYPE
)


# Layout B: physically BSHD, logically BHSD
# Preserve the exact same numerical values
q_b = q_a.transpose(1, 2).contiguous().transpose(1, 2)
k_b = k_a.transpose(1, 2).contiguous().transpose(1, 2)


def inspect_tensor(name, x):

    print(f"\n{name}")
    print("  Shape:", tuple(x.shape))
    print("  Strides:", x.stride())
    print("  Contiguous:", x.is_contiguous())

    transposed = x.transpose(1, 2)

    print("  Transposed shape:", tuple(transposed.shape))
    print("  Transposed strides:", transposed.stride())
    print("  Transposed contiguous:", transposed.is_contiguous())

    converted, row_stride = _token_row(transposed)

    copied = converted.data_ptr() != transposed.data_ptr()

    print("  Token row stride:", row_stride)
    print("  Memory copied:", copied)


def convert_layout(q, k):

    q_out, _ = _token_row(q.transpose(1, 2))
    k_out, _ = _token_row(k.transpose(1, 2))

    return q_out, k_out


print("GPU:", torch.cuda.get_device_name(0))
print("Datatype:", DTYPE)

print("\nNumerical equivalence:")
print("Q equal:", torch.equal(q_a, q_b))
print("K equal:", torch.equal(k_a, k_b))


# Inspect both memory layouts
print("\n=== Layout A: Contiguous BHSD ===")

inspect_tensor("Query A", q_a)
inspect_tensor("Key A", k_a)


print("\n=== Layout B: Physical BSHD ===")

inspect_tensor("Query B", q_b)
inspect_tensor("Key B", k_b)


# Benchmark layout conversion only
print("\n=== Layout Conversion Benchmark ===")

results_a = benchmark(
    lambda: convert_layout(q_a, k_a),
    warmup=100,
    rep=500,
)

results_b = benchmark(
    lambda: convert_layout(q_b, k_b),
    warmup=100,
    rep=500,
)

latency_a = results_a["median_us"]
latency_b = results_b["median_us"]

print(f"Layout A: {latency_a:.3f} us")
print(f"Layout B: {latency_b:.3f} us")

print(
    f"Additional layout conversion time: "
    f"{latency_a - latency_b:.3f} us"
)


# Calculate logical copy traffic
total_bytes = (
    q_a.numel() + k_a.numel()
) * q_a.element_size()

copy_traffic_bytes = 2 * total_bytes

print("\n=== Memory Traffic ===")

print(
    f"Input size: "
    f"{total_bytes / 2**20:.3f} MiB"
)

print(
    f"Logical copy traffic (read + write): "
    f"{copy_traffic_bytes / 2**20:.3f} MiB"
)
