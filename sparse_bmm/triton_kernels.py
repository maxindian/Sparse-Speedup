import triton
import triton.language as tl


@triton.jit
def blocksparse_bmm_kernel(
    values_ptr,
    col_idx_ptr,
    row_nnz_ptr,
    x_ptr,
    y_ptr,
    B: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    MB: tl.constexpr,
    MAX_NNZ: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vmb: tl.constexpr,
    stride_vt: tl.constexpr,
    stride_vm: tl.constexpr,
    stride_vk: tl.constexpr,
    stride_cb: tl.constexpr,
    stride_cmb: tl.constexpr,
    stride_ct: tl.constexpr,
    stride_rnb: tl.constexpr,
    stride_rnmb: tl.constexpr,
    stride_xb: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_xn: tl.constexpr,
    stride_yb: tl.constexpr,
    stride_ym: tl.constexpr,
    stride_yn: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_mb = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    m = pid_mb * BLOCK_M + rm
    n = pid_n * BLOCK_N + rn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    nnz = tl.load(row_nnz_ptr + pid_b * stride_rnb + pid_mb * stride_rnmb).to(tl.int32)

    for t in tl.static_range(0, MAX_NNZ):
        active = t < nnz
        k_block = tl.load(
            col_idx_ptr + pid_b * stride_cb + pid_mb * stride_cmb + t * stride_ct,
            mask=active,
            other=0,
        ).to(tl.int32)

        rk = tl.arange(0, BLOCK_K)
        k = k_block * BLOCK_K + rk

        w_ptrs = (
            values_ptr
            + pid_b * stride_vb
            + pid_mb * stride_vmb
            + t * stride_vt
            + rm[:, None] * stride_vm
            + rk[None, :] * stride_vk
        )
        x_ptrs = (
            x_ptr
            + pid_b * stride_xb
            + k[:, None] * stride_xk
            + n[None, :] * stride_xn
        )

        w = tl.load(w_ptrs, mask=(m[:, None] < M), other=0.0)
        x = tl.load(x_ptrs, mask=(k[:, None] < K) & (n[None, :] < N), other=0.0)
        acc += tl.dot(w, x) * active.to(tl.float32)

    y = acc.to(OUT_DTYPE)

    y_ptrs = (
        y_ptr
        + pid_b * stride_yb
        + m[:, None] * stride_ym
        + n[None, :] * stride_yn
    )
    tl.store(y_ptrs, y, mask=(m[:, None] < M) & (n[None, :] < N))
