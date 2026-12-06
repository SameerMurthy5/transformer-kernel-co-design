"""
SwiGLU forward (Y = SiLU(G) * U) as a Triton kernel.

Target: NVIDIA GeForce RTX 3090 (GA102, Ampere, sm_86), PyTorch 2.8.0, Triton 3.4.0.

    swiglu_triton(gate, up) -> Tensor

* gate, up: same shape, same dtype (fp16 / bf16; fp32 also accepted), CUDA.
* All arithmetic is done in FP32; the result is rounded once to the input dtype.
* Inputs are never written. Output is a new contiguous tensor of the input shape/dtype.
"""

import functools

import torch
import triton
import triton.language as tl

# log2(e): SiLU uses exp2, which lowers to a single MUFU ex2.approx.f32 instruction.
_LOG2E = 1.4426950408889634

# RTX 3090 L2 = 6 MB. If the kernel's total traffic (G + U + Y) is well above this,
# nothing the inputs leave in L2 will be reused, so the input loads are marked
# evict-first. Smaller working sets keep the default policy so they can stay in L2.
_L2_BYTES = 6 * 1024 * 1024
_STREAM_THRESHOLD_BYTES = 2 * _L2_BYTES

_INT32_MAX = 2**31 - 1
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


# --------------------------------------------------------------------------------------
# Kernel
# --------------------------------------------------------------------------------------
@triton.jit
def _load_tile(ptrs, mask, EVEN: tl.constexpr, STREAM: tl.constexpr):
    # Compile-time selection of the load variant. When EVEN, the masked branch is never
    # emitted, so the loads are unpredicated 128-bit vector loads.
    if EVEN:
        if STREAM:
            x = tl.load(ptrs, eviction_policy="evict_first")
        else:
            x = tl.load(ptrs)
    else:
        if STREAM:
            x = tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
        else:
            x = tl.load(ptrs, mask=mask, other=0.0)
    return x


@triton.jit
def _swiglu_fwd_kernel(
    g_ptr,
    u_ptr,
    y_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,       # n_elements % BLOCK == 0  -> no bounds masks at all
    USE_INT64: tl.constexpr,  # offsets may exceed int32 range
    STREAM: tl.constexpr,     # evict-first hint on the (single-use) input loads
    LOG2E: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_INT64:
        start = pid.to(tl.int64) * BLOCK
    else:
        start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < n_elements  # dead code (eliminated) when EVEN

    g = _load_tile(g_ptr + offs, mask, EVEN, STREAM).to(tl.float32)
    u = _load_tile(u_ptr + offs, mask, EVEN, STREAM).to(tl.float32)

    # SiLU(g) = g * sigmoid(g) = g / (1 + exp(-g)), entirely in FP32.
    #   g -> +inf : exp2 -> 0,   result -> g
    #   g -> -inf : exp2 -> inf, result -> -0
    # This never forms inf/inf or 0*inf, so it produces no NaNs for finite inputs.
    silu = g / (1.0 + tl.exp2(g * (-LOG2E)))
    y = (silu * u).to(y_ptr.dtype.element_ty)  # single round-to-nearest to fp16/bf16

    # Output store keeps the default cache policy: in a real MLP, Y is read next by
    # the down-projection GEMM, so leaving it in L2 is the useful choice.
    if EVEN:
        tl.store(y_ptr + offs, y)
    else:
        tl.store(y_ptr + offs, y, mask=mask)


# --------------------------------------------------------------------------------------
# Launch configuration (pure function of problem size -> cached)
# --------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _launch_config(n_elements: int, elem_size: int):
    """
    Returns (grid, BLOCK, num_warps, EVEN, USE_INT64, STREAM).

    Sizing rationale (GA102: 82 SMs, 1536 threads/SM, 16 CTAs/SM max):
      * Each thread handles 8-16 contiguous elements -> one or two 128-bit loads per
        input tensor (16 B = 8 x fp16/bf16). That is plenty of bytes in flight per SM
        to cover DRAM latency at ~936 GB/s.
      * Small problems (latency / launch bound) use smaller CTAs so there are enough
        CTAs to cover all 82 SMs several times over.
      * Large problems use bigger CTAs to cut the number of CTAs and per-CTA overhead.
    """
    if n_elements <= (1 << 21):        # <= 2M elems  (e.g. N=128, N=512 x I=4096)
        block, num_warps = 1024, 4     # 8 elem/thread -> 1 x LDG.128 per input
    elif n_elements <= (1 << 24):      # <= 16M elems (N=512, N=2048 x I<=8192)
        block, num_warps = 2048, 4     # 16 elem/thread -> 2 x LDG.128 per input
    else:                              # large, purely bandwidth-bound
        block, num_warps = 4096, 8     # 16 elem/thread, 256-thread CTAs

    grid = (triton.cdiv(n_elements, block),)
    even = (n_elements % block) == 0
    use_int64 = (n_elements + block) > _INT32_MAX
    stream = 3 * n_elements * elem_size > _STREAM_THRESHOLD_BYTES
    return grid, block, num_warps, even, use_int64, stream


# --------------------------------------------------------------------------------------
# Public wrapper
# --------------------------------------------------------------------------------------
def swiglu_triton(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Y = SiLU(gate) * up, computed in FP32, returned contiguous in the input dtype."""
    if gate.shape != up.shape:
        raise ValueError(f"gate and up must have the same shape, got {tuple(gate.shape)} "
                         f"and {tuple(up.shape)}")
    if gate.dtype != up.dtype:
        raise TypeError(f"gate and up must have the same dtype, got {gate.dtype} and {up.dtype}")
    if gate.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"unsupported dtype {gate.dtype}; expected fp16, bf16 or fp32")
    if not (gate.is_cuda and up.is_cuda) or gate.device != up.device:
        raise ValueError("gate and up must be CUDA tensors on the same device")

    # Contiguous inputs pass through untouched. Strided inputs are copied, never
    # modified in place, so the caller's tensors are always left as they were.
    g = gate if gate.is_contiguous() else gate.contiguous()
    u = up if up.is_contiguous() else up.contiguous()

    y = torch.empty(g.shape, dtype=g.dtype, device=g.device)  # contiguous
    n = g.numel()
    if n == 0:
        return y

    grid, block, num_warps, even, use_int64, stream = _launch_config(n, g.element_size())

    def _launch():
        _swiglu_fwd_kernel[grid](
            g, u, y, n,
            BLOCK=block,
            EVEN=even,
            USE_INT64=use_int64,
            STREAM=stream,
            LOG2E=_LOG2E,
            num_warps=num_warps,
            num_stages=1,  # no K-loop to pipeline; avoids needless smem reservation
        )

    if g.device.index == torch.cuda.current_device():
        _launch()
    else:
        with torch.cuda.device(g.device):
            _launch()
    return y


# --------------------------------------------------------------------------------------
# Correctness self-check (no timing)
# --------------------------------------------------------------------------------------
def _reference(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g = gate.float()
    return (torch.nn.functional.silu(g) * up.float()).to(gate.dtype)


if __name__ == "__main__":
    torch.manual_seed(0)
    tol = {torch.float16: dict(rtol=2e-3, atol=1e-3),
           torch.bfloat16: dict(rtol=2e-2, atol=1e-2)}
    for dtype in (torch.float16, torch.bfloat16):
        for N in (128, 512, 2048, 8192):
            for I in (4096, 8192, 11008, 14336):
                gate = torch.randn(N, I, device="cuda", dtype=dtype) * 4
                up = torch.randn(N, I, device="cuda", dtype=dtype)
                g0, u0 = gate.clone(), up.clone()
                out = swiglu_triton(gate, up)
                assert out.shape == gate.shape and out.dtype == dtype and out.is_contiguous()
                assert torch.equal(gate, g0) and torch.equal(up, u0), "inputs modified"
                torch.testing.assert_close(out, _reference(gate, up), **tol[dtype])
        # Ragged size exercises the masked (non-EVEN) path.
        gate = torch.randn(3, 1001, device="cuda", dtype=dtype)
        up = torch.randn(3, 1001, device="cuda", dtype=dtype)
        torch.testing.assert_close(swiglu_triton(gate, up), _reference(gate, up), **tol[dtype])
    print("all correctness checks passed")
