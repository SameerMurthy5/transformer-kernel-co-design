"""
RMSNorm forward pass in Triton.

    Y = X / sqrt(mean(X^2, dim=-1, keepdim=True) + eps) * W

Target: NVIDIA GeForce RTX 3090 (Ampere, sm_86), PyTorch 2.8.0, Triton 3.4.0.
Workloads: N in {128, 512, 2048, 8192}, H in {1024, 2048, 4096, 8192}, FP16 / BF16.
"""

import torch
import triton
import triton.language as tl


# --------------------------------------------------------------------------------------
# Kernel 1: single-pass, whole row held in registers (used for every target config).
# --------------------------------------------------------------------------------------
@triton.jit
def _rmsnorm_fwd_fused(
    X, W, Y,
    stride_x_row, stride_y_row,
    H, eps,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    x_ptrs = X + row * stride_x_row + cols
    y_ptrs = Y + row * stride_y_row + cols

    if EVEN_H:
        # No mask: lets the compiler emit unpredicated 128-bit vector loads/stores.
        x = tl.load(x_ptrs, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(W + cols, eviction_policy="evict_last").to(tl.float32)
    else:
        mask = cols < H
        x = tl.load(x_ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

    # FP32 reduction and normalization.
    mean_sq = tl.sum(x * x, axis=0) / H
    rstd = tl.rsqrt(mean_sq + eps)
    y = (x * rstd * w).to(Y.dtype.element_ty)

    if EVEN_H:
        tl.store(y_ptrs, y)
    else:
        tl.store(y_ptrs, y, mask=mask)


# --------------------------------------------------------------------------------------
# Kernel 2: two-pass chunked fallback for very wide rows that would spill registers.
# Not used by the target configurations; keeps the wrapper general.
# --------------------------------------------------------------------------------------
@triton.jit
def _rmsnorm_fwd_looped(
    X, W, Y,
    stride_x_row, stride_y_row,
    H, eps,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * stride_x_row
    y_row = Y + row * stride_y_row

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for off in range(0, H, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        mask = cols < H
        # Keep the row in L2 for the second pass.
        x = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        acc += x * x
    rstd = tl.rsqrt(tl.sum(acc, axis=0) / H + eps)

    for off in range(0, H, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        tl.store(y_row + cols, (x * rstd * w).to(Y.dtype.element_ty), mask=mask)


# --------------------------------------------------------------------------------------
# Launch configuration (static heuristic, cached per H).
# --------------------------------------------------------------------------------------
_MAX_FUSED_BLOCK = 16384   # max row width (in elements) kept entirely in registers
_LOOP_BLOCK = 4096         # chunk width for the looped fallback
_CONFIG_CACHE = {}


def _get_config(H: int):
    cfg = _CONFIG_CACHE.get(H)
    if cfg is None:
        block = triton.next_power_of_2(H)
        if block <= _MAX_FUSED_BLOCK:
            # ~8 elements per thread (one 16-byte vector for 16-bit dtypes), 4..16 warps:
            #   H=1024 -> 4 warps, 2048 -> 8, 4096 -> 16, 8192 -> 16 (16 elems/thread)
            num_warps = min(16, max(4, block // 256))
            cfg = (True, block, block == H, num_warps)
        else:
            cfg = (False, _LOOP_BLOCK, False, 16)
        _CONFIG_CACHE[H] = cfg
    return cfg


def rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm forward. x: (..., H) fp16/bf16 CUDA tensor, weight: (H,). Returns a new
    contiguous tensor with x's shape and dtype. Inputs are never modified."""
    H = x.shape[-1]
    if weight.dim() != 1 or weight.shape[0] != H:
        raise ValueError(f"weight must have shape ({H},), got {tuple(weight.shape)}")
    if not (x.is_cuda and weight.is_cuda):
        raise ValueError("x and weight must be CUDA tensors")

    orig_shape = x.shape
    x2d = x.reshape(-1, H)               # view for contiguous inputs; copy otherwise
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()

    N = x2d.shape[0]
    y = torch.empty((N, H), dtype=x.dtype, device=x.device)
    if N == 0 or H == 0:
        return y.view(orig_shape)

    fused, block, even, num_warps = _get_config(H)
    grid = (N,)

    def _launch():
        if fused:
            _rmsnorm_fwd_fused[grid](
                x2d, w, y,
                x2d.stride(0), y.stride(0),
                H, float(eps),
                BLOCK_H=block, EVEN_H=even,
                num_warps=num_warps, num_stages=1,
            )
        else:
            _rmsnorm_fwd_looped[grid](
                x2d, w, y,
                x2d.stride(0), y.stride(0),
                H, float(eps),
                BLOCK_H=block,
                num_warps=num_warps, num_stages=2,
            )

    if x.device.index is not None and x.device.index != torch.cuda.current_device():
        with torch.cuda.device(x.device):
            _launch()
    else:
        _launch()

    return y.view(orig_shape)


# --------------------------------------------------------------------------------------
# Correctness self-check (no timing).
# --------------------------------------------------------------------------------------
def _reference(x, weight, eps):
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(x.dtype)


if __name__ == "__main__":
    torch.manual_seed(0)
    for dtype in (torch.float16, torch.bfloat16):
        for N in (128, 512, 2048, 8192):
            for H in (1024, 2048, 4096, 8192):
                x = torch.randn(N, H, device="cuda", dtype=dtype)
                w = torch.randn(H, device="cuda", dtype=dtype)
                x_copy, w_copy = x.clone(), w.clone()
                y = rmsnorm_triton(x, w, 1e-6)
                ref = _reference(x, w, 1e-6)
                assert y.shape == x.shape and y.dtype == x.dtype and y.is_contiguous()
                assert torch.equal(x, x_copy) and torch.equal(w, w_copy), "inputs modified"
                tol = 1e-2 if dtype == torch.float16 else 2e-2
                torch.testing.assert_close(y, ref, atol=tol, rtol=tol)
    # Non-power-of-two and very wide rows (exercise the masked and looped paths).
    for H in (1000, 3000, 20000):
        x = torch.randn(64, H, device="cuda", dtype=torch.float16)
        w = torch.randn(H, device="cuda", dtype=torch.float16)
        torch.testing.assert_close(rmsnorm_triton(x, w), _reference(x, w, 1e-6), atol=1e-2, rtol=1e-2)
    print("All correctness checks passed.")
