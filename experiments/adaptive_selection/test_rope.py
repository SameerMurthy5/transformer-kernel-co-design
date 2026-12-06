
import torch

from liger_kernel.ops.rope import LigerRopeFunction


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


# Generate query and key tensors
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


# Generate RoPE positional embeddings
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


# Helper function for correctness analysis
def analyze_output(name, output, reference, reference_fp32):

    output_fp32 = output.float()
    reference = reference.float()

    # Error against eager reference
    error = (output_fp32 - reference).abs()

    close = torch.isclose(
        output_fp32,
        reference,
        atol=ATOL,
        rtol=RTOL,
    )

    failed = ~close

    # Error against FP32 reference
    fp32_error = (
        output_fp32 - reference_fp32
    ).abs()

    fp32_close = torch.isclose(
        output_fp32,
        reference_fp32,
        atol=ATOL,
        rtol=RTOL,
    )

    # Compare against correctly rounded FP32 reference
    rounded_reference = reference_fp32.to(output.dtype)

    rounded_error = (
        output_fp32 - rounded_reference.float()
    ).abs()

    print(f"\n{name} results:")

    print("Against eager reference:")
    print("  Correct:", close.all().item())
    print(f"  Max error: {error.max().item():.8f}")
    print(f"  Mean error: {error.mean().item():.8f}")

    print("  Total elements:", output.numel())
    print("  Failed elements:", failed.sum().item())

    print(
        f"  Failed percentage: "
        f"{100 * failed.float().mean().item():.8f}%"
    )

    print("\nAgainst FP32 reference:")
    print("  Correct:", fp32_close.all().item())

    print(
        f"  Max error: "
        f"{fp32_error.max().item():.8f}"
    )

    print(
        f"  Mean error: "
        f"{fp32_error.mean().item():.8f}"
    )

    print(
        "  Failed elements:",
        (~fp32_close).sum().item()
    )

    print("\nAgainst rounded FP32 reference:")

    print(
        f"  Max error: "
        f"{rounded_error.max().item():.8f}"
    )

    print(
        f"  Mean error: "
        f"{rounded_error.mean().item():.8f}"
    )

    print(
        f"  Exact match percentage: "
        f"{100 * (output == rounded_reference).float().mean().item():.6f}%"
    )

    # Inspect examples that failed the eager comparison
    if failed.any().item():

        print("\n  Examples of failed elements:")

        print(
            "    Eager reference:",
            reference[failed][:5].tolist()
        )

        print(
            "    Backend output:",
            output_fp32[failed][:5].tolist()
        )

        print(
            "    FP32 reference:",
            reference_fp32[failed][:5].tolist()
        )

        print(
            "    Rounded FP32 reference:",
            rounded_reference[failed][:5].tolist()
        )

        print(
            "    Absolute errors:",
            error[failed][:5].tolist()
        )

        print(
            "    Allowed errors:",
            (
                ATOL + RTOL * reference[failed][:5].abs()
            ).tolist()
        )

    return close.all().item(), fp32_close.all().item()


# Print experiment configuration
print("GPU:", torch.cuda.get_device_name(0))
print("Datatype:", DTYPE)
print("Query shape:", q.shape)
print("Key shape:", k.shape)
print("Cosine shape:", cos.shape)
print("Sine shape:", sin.shape)


# Validate correctness
with torch.no_grad():

    # Generate both numerical references
    q_ref, k_ref = rope_pytorch(
        q, k, cos, sin
    )

    q_ref_fp32, k_ref_fp32 = rope_reference_fp32(
        q, k, cos, sin
    )

    for name, fn in backends.items():

        # Isolate inputs for each backend
        q_input = q.clone()
        k_input = k.clone()

        # Execute backend
        q_out, k_out = fn(
            q_input, k_input, cos, sin
        )

        # Validate output shapes and datatypes
        assert q_out.shape == q.shape
        assert k_out.shape == k.shape

        assert q_out.dtype == DTYPE
        assert k_out.dtype == DTYPE

        print("\n" + "=" * 60)
        print(f"Backend: {name}")
        print("=" * 60)

        # Analyze query correctness
        q_correct, q_fp32_correct = analyze_output(
            "Query",
            q_out,
            q_ref,
            q_ref_fp32
        )

        # Analyze key correctness
        k_correct, k_fp32_correct = analyze_output(
            "Key",
            k_out,
            k_ref,
            k_ref_fp32
        )

        # Check input mutation
        q_mutated = not torch.equal(q_input, q)
        k_mutated = not torch.equal(k_input, k)

        print("\nBackend summary:")
        print(
            "Correct against eager:",
            q_correct and k_correct
        )

        print(
            "Correct against FP32:",
            q_fp32_correct and k_fp32_correct
        )

        print("Query mutated:", q_mutated)
        print("Key mutated:", k_mutated)
