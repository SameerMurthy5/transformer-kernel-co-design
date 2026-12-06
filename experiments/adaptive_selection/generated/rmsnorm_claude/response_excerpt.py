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
