from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .blocksparse import BlockSparseBCSR, sparsify_to_bcsr
from .ops import blocksparse_bmm


class BlockSparseLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_m: int = 128,
        block_k: int = 64,
        rule: str = "checkerboard",
        keep_ratio: float = 0.5,
        bias: bool = True,
        dtype: torch.dtype = torch.float16,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.block_m = int(block_m)
        self.block_k = int(block_k)

        if out_features % block_m != 0:
            raise ValueError("out_features must be divisible by block_m")
        if in_features % block_k != 0:
            raise ValueError("in_features must be divisible by block_k")

        W0 = torch.randn((1, out_features, in_features), device=device, dtype=dtype)
        bcsr, _ = sparsify_to_bcsr(
            W0,
            block_m=block_m,
            block_k=block_k,
            rule=rule,  # type: ignore[arg-type]
            keep_ratio=keep_ratio,
            seed=0,
        )

        self.values = nn.Parameter(bcsr.values)
        self.register_buffer("col_indices", bcsr.col_indices, persistent=True)
        self.register_buffer("row_nnz", bcsr.row_nnz, persistent=True)

        if bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), device=device, dtype=dtype))
        else:
            self.bias = None

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"block_m={self.block_m}, block_k={self.block_k}, bias={self.bias is not None}"
        )

    def weight_bcsr_for_batch(self, batch: int) -> BlockSparseBCSR:
        values = self.values.expand(batch, *self.values.shape[1:])
        col_indices = self.col_indices.expand(batch, *self.col_indices.shape[1:])
        row_nnz = self.row_nnz.expand(batch, *self.row_nnz.shape[1:])
        return BlockSparseBCSR(
            values=values,
            col_indices=col_indices,
            row_nnz=row_nnz,
            block_m=self.block_m,
            block_k=self.block_k,
            M=self.out_features,
            K=self.in_features,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("x must have shape (B, S, in_features)")
        B, S, K = x.shape
        if K != self.in_features:
            raise ValueError("in_features mismatch")

        X = x.transpose(1, 2).contiguous()
        W_bcsr = self.weight_bcsr_for_batch(B)
        Y = blocksparse_bmm(W_bcsr, X)
        y = Y.transpose(1, 2).contiguous()
        if self.bias is not None:
            y = y + self.bias.view(1, 1, -1)
        return y
