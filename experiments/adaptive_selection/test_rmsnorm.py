
import torch

from liger_kernel.ops.rms_norm import LigerRMSNormFunction


# Experiment configuration
N = 2048
H = 4096

DTYPE = torch.bfloat16
DEVICE = "cuda"

EPS = 1e-6
ATOL = 1e-2
RTOL = 1e-2

torch.manual_seed(42)


# Generate input tensors
x = torch.randn(
    N, H,
    device=DEVICE,
    dtype=DTYPE
)

weight = torch.rand(
    H,
    device=DEVICE,
    dtype=DTYPE
) + 0.5


# PyTorch eager implementation (Llama casting)
def rmsnorm_pytorch(x, weight, eps):
    input_dtype = x.dtype
    x = x.float()

    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)

    return x.to(input_dtype) * weight


# High-precision numerical reference
def rmsnorm_reference_fp32(x, weight, eps):
    x = x.float()
    weight = weight.float()

    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)

    return x * weight


# TorchInductor implementation
rmsnorm_compiled = torch.compile(
    rmsnorm_pytorch,
    backend="inductor",
    fullgraph=True,
    dynamic=False,
)


# Liger Triton implementation
def rmsnorm_liger(x, weight, eps):
    return LigerRMSNormFunction.apply(
        x, weight, eps, 0.0, "llama"
    )


# Register backends
backends = {
    "eager": rmsnorm_pytorch,
    "inductor": rmsnorm_compiled,
    "liger": rmsnorm_liger,
}


# Helper function for numerical analysis
def analyze_output(output, reference, reference_fp32):

    output_fp32 = output.float()
    reference = reference.float()

    # Compare against eager reference
    error = (output_fp32 - reference).abs()

    close = torch.isclose(
        output_fp32,
        reference,
        atol=ATOL,
        rtol=RTOL,
    )

    failed = ~close

    # Compare against FP32 reference
    fp32_error = (
        output_fp32 - reference_fp32
    ).abs()

    fp32_close = torch.isclose(
        output_fp32,
        reference_fp32,
        atol=ATOL,
        rtol=RTOL,
    )

    # Compare against rounded FP32 reference
    rounded_reference = reference_fp32.to(output.dtype)

    rounded_error = (
        output_fp32 - rounded_reference.float()
    ).abs()

    rounded_close = torch.isclose(
        output_fp32,
        rounded_reference.float(),
        atol=ATOL,
        rtol=RTOL,
    )

    print("\nAgainst eager reference:")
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
    print("  Correct:", rounded_close.all().item())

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

    if failed.any().item():

        print("\nExamples of failed elements:")

        print(
            "  Eager reference:",
            reference[failed][:5].tolist()
        )

        print(
            "  Backend output:",
            output_fp32[failed][:5].tolist()
        )

        print(
            "  FP32 reference:",
            reference_fp32[failed][:5].tolist()
        )

        print(
            "  Rounded FP32 reference:",
            rounded_reference[failed][:5].tolist()
        )

    return (
        close.all().item(),
        fp32_close.all().item(),
        rounded_close.all().item(),
    )


# Print experiment configuration
print("GPU:", torch.cuda.get_device_name(0))
print("Datatype:", DTYPE)
print("Input shape:", x.shape)
print("Weight shape:", weight.shape)


# Validate correctness
with torch.no_grad():

    reference = rmsnorm_pytorch(
        x, weight, EPS
    )

    reference_fp32 = rmsnorm_reference_fp32(
        x, weight, EPS
    )

    for name, fn in backends.items():

        x_input = x.clone()
        weight_input = weight.clone()

        output = fn(
            x_input, weight_input, EPS
        )

        assert output.shape == x.shape
        assert output.dtype == DTYPE

        print("\n" + "=" * 60)
        print(f"Backend: {name}")
        print("=" * 60)

        eager_correct, fp32_correct, rounded_correct = (
            analyze_output(
                output,
                reference,
                reference_fp32
            )
        )

        print("\nBackend summary:")
        print("Correct against eager:", eager_correct)
        print("Correct against FP32:", fp32_correct)

        print(
            "Correct against rounded FP32:",
            rounded_correct
        )

        print(
            "Input mutated:",
            not torch.equal(x_input, x)
        )

        print(
            "Weight mutated:",
            not torch.equal(weight_input, weight)
        )
