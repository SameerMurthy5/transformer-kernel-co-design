"""
Fused RoPE (rotary position embedding) forward pass for Q and K in Triton.

    Q_out = Q * cos + rotate_half(Q) * sin
    K_out = K * cos + rotate_half(K) * sin
    rotate_half(X) = cat(-X[..., D/2:], X[..., :D/2])

Shapes (logical): Q (B, H_Q, S, D), K (B, H_KV, S, D), cos/sin (1, S, D).
Q/K may be stored as contiguous BHSD, or as contiguous BSHD seen through a
transpose(1, 2). Outputs use the same physical layout as their inputs.

Target: NVIDIA RTX 3090 (sm_86), PyTorch 2.8, Triton 3.4.
"""

import functools
import math

import torch
import triton
import triton.language as tl


# -----------------------------------------------------------------------------
# Kernel
# -----------------------------------------------------------------------------
@triton.jit
def _rope_heads(
    x_ptr, o_ptr,                 # input / output base pointers of one tensor (Q or K)
    b, h0, H, S,                  # batch index, first head of this group, #heads, seq len
    sx_b, sx_h, sx_s,             # input strides (elements); stride over D is 1
    so_b, so_h, so_s,             # output strides (elements); stride over D is 1
    s3, d3,                       # [1, BS, 1] seq indices, [1, 1, HP] half-dim indices
    c1, c2, s1, s2,               # fp32 cos/sin tiles [1, BS, HP] (first/second half)
    HALF: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_HC: tl.constexpr,
    EVEN: tl.constexpr,
):
    b64 = b.to(tl.int64)
    x_base = x_ptr + b64 * sx_b
    o_base = o_ptr + b64 * so_b
    x_sd = s3 * sx_s + d3                         # [1, BS, HP]
    o_sd = s3 * so_s + d3
    h_ar = tl.arange(0, BLOCK_H)[:, None, None]   # [BH, 1, 1]

    # Loop over head chunks: cos/sin stay in registers for every chunk.
    for i in range(NUM_HC):
        hh = h0 + i * BLOCK_H + h_ar              # [BH, 1, 1]
        x_off = hh * sx_h + x_sd                  # [BH, BS, HP]
        o_off = hh * so_h + o_sd
        if EVEN:
            x1 = tl.load(x_base + x_off, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(x_base + (x_off + HALF), eviction_policy="evict_first").to(tl.float32)
        else:
            m = (hh < H) & (s3 < S) & (d3 < HALF)
            x1 = tl.load(x_base + x_off, mask=m, other=0.0,
                         eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(x_base + (x_off + HALF), mask=m, other=0.0,
                         eviction_policy="evict_first").to(tl.float32)

        # rotate_half: first half gets -x2, second half gets x1
        o1 = x1 * c1 - x2 * s1
        o2 = x2 * c2 + x1 * s2

        o1 = o1.to(o_ptr.dtype.element_ty)
        o2 = o2.to(o_ptr.dtype.element_ty)
        if EVEN:
            tl.store(o_base + o_off, o1)
            tl.store(o_base + (o_off + HALF), o2)
        else:
            tl.store(o_base + o_off, o1, mask=m)
            tl.store(o_base + (o_off + HALF), o2, mask=m)


@triton.jit
def _rope_fwd_kernel(
    q_ptr, k_ptr, qo_ptr, ko_ptr, cos_ptr, sin_ptr,
    S, HQ, HK,
    n_sblk, groups_q, groups_k,
    sq_b, sq_h, sq_s,
    sk_b, sk_h, sk_s,
    sqo_b, sqo_h, sqo_s,
    sko_b, sko_h, sko_s,
    sc_s, ss_s,
    HALF: tl.constexpr,       # D // 2
    HALF_P: tl.constexpr,     # next power of two >= HALF
    BLOCK_H: tl.constexpr,    # heads processed simultaneously (tile dim)
    BLOCK_S: tl.constexpr,    # sequence positions per program
    NUM_HC: tl.constexpr,     # head chunks per program (cos/sin reuse)
    EVEN: tl.constexpr,       # no masking needed
):
    # 1-D grid; head-group index varies fastest so programs that run at the
    # same time share the same cos/sin rows (L1/L2 hits) and, for BSHD
    # storage, touch neighbouring memory.
    pid = tl.program_id(0)
    n_groups = groups_q + groups_k
    g = pid % n_groups
    t = pid // n_groups
    sblk = t % n_sblk
    b = t // n_sblk

    offs_s = sblk * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HALF_P)
    s3 = offs_s[None, :, None]        # [1, BS, 1]
    d3 = offs_d[None, None, :]        # [1, 1, HP]

    # cos / sin: load once per program in fp32, reuse for all heads.
    c_off = s3 * sc_s + d3
    s_off = s3 * ss_s + d3
    if EVEN:
        c1 = tl.load(cos_ptr + c_off, eviction_policy="evict_last").to(tl.float32)
        c2 = tl.load(cos_ptr + (c_off + HALF), eviction_policy="evict_last").to(tl.float32)
        s1 = tl.load(sin_ptr + s_off, eviction_policy="evict_last").to(tl.float32)
        s2 = tl.load(sin_ptr + (s_off + HALF), eviction_policy="evict_last").to(tl.float32)
    else:
        cm = (s3 < S) & (d3 < HALF)
        c1 = tl.load(cos_ptr + c_off, mask=cm, other=0.0,
                     eviction_policy="evict_last").to(tl.float32)
        c2 = tl.load(cos_ptr + (c_off + HALF), mask=cm, other=0.0,
                     eviction_policy="evict_last").to(tl.float32)
        s1 = tl.load(sin_ptr + s_off, mask=cm, other=0.0,
                     eviction_policy="evict_last").to(tl.float32)
        s2 = tl.load(sin_ptr + (s_off + HALF), mask=cm, other=0.0,
                     eviction_policy="evict_last").to(tl.float32)

    G: tl.constexpr = BLOCK_H * NUM_HC
    # Uniform (per-program) branch: Q head groups first, then K head groups.
    if g < groups_q:
        _rope_heads(q_ptr, qo_ptr, b, g * G, HQ, S,
                    sq_b, sq_h, sq_s, sqo_b, sqo_h, sqo_s,
                    s3, d3, c1, c2, s1, s2,
                    HALF, BLOCK_H, NUM_HC, EVEN)
    else:
        _rope_heads(k_ptr, ko_ptr, b, (g - groups_q) * G, HK, S,
                    sk_b, sk_h, sk_s, sko_b, sko_h, sko_s,
                    s3, d3, c1, c2, s1, s2,
                    HALF, BLOCK_H, NUM_HC, EVEN)


# -----------------------------------------------------------------------------
# Launch-configuration heuristic (deterministic, no autotuning)
# -----------------------------------------------------------------------------
def _next_pow2(x: int) -> int:
    return 1 << (max(1, x) - 1).bit_length()


def _largest_pow2_divisor(x: int) -> int:
    return x & (-x) if x > 0 else 1


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(device_index).multi_processor_count
    return 82  # RTX 3090


@functools.lru_cache(maxsize=None)
def _select_config(B, S, HQ, HK, D, n_sm):
    half = D // 2
    half_p = _next_pow2(half)
    dp = 2 * half_p                                   # padded row length

    TILE = 4096                                       # elements per loop iteration
    MIN_TILE = 1024

    # Heads per tile: power of two dividing both head counts (no head masking).
    block_h = min(_largest_pow2_divisor(math.gcd(HQ, HK)), 4, max(1, TILE // dp))
    block_s = min(max(1, TILE // (block_h * dp)), _next_pow2(S))

    def n_prog(bs, g):
        return triton.cdiv(S, bs) * B * (triton.cdiv(HQ, g) + triton.cdiv(HK, g))

    # Small problems: shrink the tile so the work spreads over all SMs.
    while n_prog(block_s, block_h) < 2 * n_sm and block_s * block_h * dp > MIN_TILE:
        if block_s > 1:
            block_s //= 2
        elif block_h > 1:
            block_h //= 2
        else:
            break

    tile = block_s * block_h * dp
    num_warps = max(1, min(4, tile // 512))          # >= 16 elements per thread

    # Large problems: loop over several head chunks per program so cos/sin
    # are reused from registers, while keeping many programs (>= 32 / SM)
    # to hide latency and avoid tail effects.
    num_hc = 1
    target = 32 * n_sm
    while num_hc < 8:
        g2 = block_h * num_hc * 2
        if HQ % g2 or HK % g2 or n_prog(block_s, g2) < target:
            break
        num_hc *= 2

    G = block_h * num_hc
    groups_q = triton.cdiv(HQ, G)
    groups_k = triton.cdiv(HK, G)
    n_sblk = triton.cdiv(S, block_s)
    even = (S % block_s == 0) and (HQ % G == 0) and (HK % G == 0) and (half_p == half)
    grid = (n_sblk * B * (groups_q + groups_k),)
    return dict(
        half=half, half_p=half_p, block_h=block_h, block_s=block_s, num_hc=num_hc,
        num_warps=num_warps, even=even, n_sblk=n_sblk,
        groups_q=groups_q, groups_k=groups_k, grid=grid,
    )


# -----------------------------------------------------------------------------
# Public wrapper
# -----------------------------------------------------------------------------
def _cs_2d(t: torch.Tensor, S: int, D: int) -> torch.Tensor:
    """View cos/sin as (S_c, D) with unit stride on D (S_c >= S)."""
    if t.dim() != 2:
        if t.dim() < 2 or any(x != 1 for x in t.shape[:-2]):
            raise ValueError("cos/sin must have shape (1, S, D)")
        t = t.reshape(t.shape[-2], t.shape[-1])
    if t.shape[-1] != D or t.shape[-2] < S:
        raise ValueError("cos/sin shape does not match q/k")
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t


def rope_triton(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """
    Apply LLaMA-style RoPE to q (B, H_Q, S, D) and k (B, H_KV, S, D).

    Accepts contiguous BHSD tensors or BSHD tensors viewed as BHSD. Returns
    (q_out, k_out) with the same logical shapes, dtypes and physical layouts
    as the inputs. Inputs are not modified. Arithmetic is done in FP32.
    """
    if q.dim() != 4 or k.dim() != 4:
        raise ValueError("q and k must be 4-D (B, H, S, D)")
    B, HQ, S, D = q.shape
    Bk, HK, Sk, Dk = k.shape
    if (Bk, Sk, Dk) != (B, S, D):
        raise ValueError("q and k must share B, S and D")
    if D % 2:
        raise ValueError("head dim must be even")

    # The kernel needs unit stride on D (true for both supported layouts).
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    cos2 = _cs_2d(cos, S, D)
    sin2 = _cs_2d(sin, S, D)

    # empty_like keeps the input's physical layout (BHSD or BSHD-transposed).
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    if q.numel() == 0 and k.numel() == 0:
        return q_out, k_out

    dev_idx = q.device.index if q.device.type == "cuda" else 0
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    cfg = _select_config(B, S, HQ, HK, D, _num_sms(dev_idx))

    _rope_fwd_kernel[cfg["grid"]](
        q, k, q_out, k_out, cos2, sin2,
        S, HQ, HK,
        cfg["n_sblk"], cfg["groups_q"], cfg["groups_k"],
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        q_out.stride(0), q_out.stride(1), q_out.stride(2),
        k_out.stride(0), k_out.stride(1), k_out.stride(2),
        cos2.stride(0), sin2.stride(0),
        HALF=cfg["half"], HALF_P=cfg["half_p"],
        BLOCK_H=cfg["block_h"], BLOCK_S=cfg["block_s"], NUM_HC=cfg["num_hc"],
        EVEN=cfg["even"],
        num_warps=cfg["num_warps"], num_stages=1,
    )
    return q_out, k_out


# -----------------------------------------------------------------------------
# Reference (for correctness checks only)
# -----------------------------------------------------------------------------
def _rope_reference(q, k, cos, sin):
    def rot(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)
    c = cos.float()
    s = sin.float()
    qo = (q.float() * c + rot(q.float()) * s).to(q.dtype)
    ko = (k.float() * c + rot(k.float()) * s).to(k.dtype)
    return qo, ko
