from __future__ import annotations

from typing import Optional

import torch

from .blocksparse import BlockSparseBCSR

try:
    import triton
    import triton.language as tl

    from .triton_kernels import blocksparse_bmm_kernel

    _TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    blocksparse_bmm_kernel = None
    _TRITON_AVAILABLE = False


def _torch_dtype_to_tl(dtype: torch.dtype):
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    if dtype == torch.float16:
        return tl.float16
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float32:
        return tl.float32
    raise ValueError(f"unsupported dtype: {dtype}")


class _BlockSparseBMMFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        values: torch.Tensor,
        col_indices: torch.Tensor,
        row_nnz: torch.Tensor,
        X: torch.Tensor,
        block_m: int,
        block_k: int,
        M: int,
        K: int,
        block_n: int,
        num_warps: int,
    ) -> torch.Tensor:
        if (not _TRITON_AVAILABLE) or (not X.is_cuda):
            bcsr = BlockSparseBCSR(
                values=values,
                col_indices=col_indices,
                row_nnz=row_nnz,
                block_m=block_m,
                block_k=block_k,
                M=M,
                K=K,
            )
            W_dense = bcsr.to_dense()
            Y = torch.bmm(W_dense, X)
            ctx.save_for_backward(values, col_indices, row_nnz, X)
            ctx.meta = (block_m, block_k, M, K)
            return Y

        if not X.is_contiguous():
            X = X.contiguous()

        B, _, N = X.shape
        out = torch.empty((B, M, N), device=X.device, dtype=X.dtype)

        bcsr = BlockSparseBCSR(
            values=values,
            col_indices=col_indices,
            row_nnz=row_nnz,
            block_m=block_m,
            block_k=block_k,
            M=M,
            K=K,
        )

        grid = (triton.cdiv(N, block_n), bcsr.MB, B)

        blocksparse_bmm_kernel[grid](
            values,
            col_indices,
            row_nnz,
            X,
            out,
            B=B,
            M=M,
            K=K,
            N=N,
            MB=bcsr.MB,
            MAX_NNZ=bcsr.max_nnz_per_row,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            BLOCK_N=block_n,
            OUT_DTYPE=_torch_dtype_to_tl(X.dtype),
            stride_vb=values.stride(0),
            stride_vmb=values.stride(1),
            stride_vt=values.stride(2),
            stride_vm=values.stride(3),
            stride_vk=values.stride(4),
            stride_cb=col_indices.stride(0),
            stride_cmb=col_indices.stride(1),
            stride_ct=col_indices.stride(2),
            stride_rnb=row_nnz.stride(0),
            stride_rnmb=row_nnz.stride(1),
            stride_xb=X.stride(0),
            stride_xk=X.stride(1),
            stride_xn=X.stride(2),
            stride_yb=out.stride(0),
            stride_ym=out.stride(1),
            stride_yn=out.stride(2),
            num_warps=num_warps,
        )

        ctx.save_for_backward(values, col_indices, row_nnz, X)
        ctx.meta = (block_m, block_k, M, K)
        return out

    @staticmethod
    def backward(ctx, dY: torch.Tensor):  # type: ignore[override]
        values, col_indices, row_nnz, X = ctx.saved_tensors
        block_m, block_k, M, K = ctx.meta

        bcsr = BlockSparseBCSR(
            values=values,
            col_indices=col_indices,
            row_nnz=row_nnz,
            block_m=block_m,
            block_k=block_k,
            M=M,
            K=K,
        )
        W_dense = bcsr.to_dense()
        dX = torch.bmm(W_dense.transpose(1, 2), dY)
        dW_dense = torch.bmm(dY, X.transpose(1, 2))
        dValues = bcsr.values_from_dense(dW_dense)

        return dValues, None, None, dX, None, None, None, None, None, None


def blocksparse_bmm(
    W_bcsr: BlockSparseBCSR,
    X: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    block_n: int = 128,
    num_warps: int = 8,
) -> torch.Tensor:
    if X.ndim != 3:
        raise ValueError("X must be a 3D tensor of shape (B, K, N)")
    if W_bcsr.B != X.shape[0]:
        raise ValueError("batch size mismatch between W and X")
    if W_bcsr.K != X.shape[1]:
        raise ValueError("K mismatch between W and X")

    if (not X.is_cuda) or (not W_bcsr.values.is_cuda) or (not _TRITON_AVAILABLE):
        W_dense = W_bcsr.to_dense()
        return torch.bmm(W_dense, X)

    if X.dtype != W_bcsr.values.dtype:
        raise ValueError("W and X must have the same dtype")
    if X.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("only float16/bfloat16/float32 are supported")

    if not X.is_contiguous():
        X = X.contiguous()

    B, K, N = X.shape
    M = W_bcsr.M
    MB = W_bcsr.MB

    if (X.requires_grad or W_bcsr.values.requires_grad) and out is None:
        return _BlockSparseBMMFn.apply(
            W_bcsr.values,
            W_bcsr.col_indices,
            W_bcsr.row_nnz,
            X,
            W_bcsr.block_m,
            W_bcsr.block_k,
            W_bcsr.M,
            W_bcsr.K,
            block_n,
            num_warps,
        )

    if out is None:
        out = torch.empty((B, M, N), device=X.device, dtype=X.dtype)
    else:
        if out.shape != (B, M, N):
            raise ValueError("out has incorrect shape")
        if out.dtype != X.dtype or out.device != X.device:
            raise ValueError("out must be on same device and dtype as X")

    grid = (triton.cdiv(N, block_n), MB, B)

    blocksparse_bmm_kernel[grid](
        W_bcsr.values,
        W_bcsr.col_indices,
        W_bcsr.row_nnz,
        X,
        out,
        B=B,
        M=M,
        K=K,
        N=N,
        MB=MB,
        MAX_NNZ=W_bcsr.max_nnz_per_row,
        BLOCK_M=W_bcsr.block_m,
        BLOCK_K=W_bcsr.block_k,
        BLOCK_N=block_n,
        OUT_DTYPE=_torch_dtype_to_tl(X.dtype),
        stride_vb=W_bcsr.values.stride(0),
        stride_vmb=W_bcsr.values.stride(1),
        stride_vt=W_bcsr.values.stride(2),
        stride_vm=W_bcsr.values.stride(3),
        stride_vk=W_bcsr.values.stride(4),
        stride_cb=W_bcsr.col_indices.stride(0),
        stride_cmb=W_bcsr.col_indices.stride(1),
        stride_ct=W_bcsr.col_indices.stride(2),
        stride_rnb=W_bcsr.row_nnz.stride(0),
        stride_rnmb=W_bcsr.row_nnz.stride(1),
        stride_xb=X.stride(0),
        stride_xk=X.stride(1),
        stride_xn=X.stride(2),
        stride_yb=out.stride(0),
        stride_ym=out.stride(1),
        stride_yn=out.stride(2),
        num_warps=num_warps,
    )
    return out
