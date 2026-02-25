from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import torch


@dataclass(frozen=True)
class BlockSparseBCSR:
    values: torch.Tensor
    col_indices: torch.Tensor
    row_nnz: torch.Tensor
    block_m: int
    block_k: int
    M: int
    K: int

    @property
    def B(self) -> int:
        return int(self.values.shape[0])

    @property
    def MB(self) -> int:
        return int(self.values.shape[1])

    @property
    def max_nnz_per_row(self) -> int:
        return int(self.values.shape[2])

    def to_dense(self) -> torch.Tensor:
        B = self.B
        MB = self.MB
        max_nnz = self.max_nnz_per_row
        bm = self.block_m
        bk = self.block_k
        M = self.M
        K = self.K
        device = self.values.device

        t = torch.arange(max_nnz, device=device).view(1, 1, max_nnz)
        active = t < self.row_nnz.to(device=device).unsqueeze(-1)

        mb_idx = torch.arange(MB, device=device).view(1, MB, 1, 1, 1)
        rm = torch.arange(bm, device=device).view(1, 1, 1, bm, 1)
        rk = torch.arange(bk, device=device).view(1, 1, 1, 1, bk)

        kb = self.col_indices.to(device=device).view(B, MB, max_nnz, 1, 1).to(torch.int64)
        m = mb_idx.to(torch.int64) * bm + rm.to(torch.int64)
        k = kb * bk + rk.to(torch.int64)
        lin = m * K + k

        lin_flat = lin.reshape(B, -1)
        src_flat = self.values.reshape(B, -1)
        active_flat = (
            active.view(B, MB, max_nnz, 1, 1)
            .expand(B, MB, max_nnz, bm, bk)
            .reshape(B, -1)
        )

        lin_flat = torch.where(active_flat, lin_flat, torch.zeros_like(lin_flat))
        src_flat = torch.where(active_flat, src_flat, torch.zeros_like(src_flat))

        W_flat = torch.zeros((B, M * K), device=device, dtype=self.values.dtype)
        W_flat.scatter_add_(1, lin_flat, src_flat)
        return W_flat.view(B, M, K)

    def values_from_dense(self, dW: torch.Tensor) -> torch.Tensor:
        if dW.ndim != 3 or dW.shape[0] != self.B or dW.shape[1] != self.M or dW.shape[2] != self.K:
            raise ValueError("dW must have shape (B, M, K)")

        B = self.B
        MB = self.MB
        max_nnz = self.max_nnz_per_row
        bm = self.block_m
        bk = self.block_k
        K = self.K
        device = dW.device

        t = torch.arange(max_nnz, device=device).view(1, 1, max_nnz)
        active = t < self.row_nnz.to(device=device).unsqueeze(-1)

        mb_idx = torch.arange(MB, device=device).view(1, MB, 1, 1, 1)
        rm = torch.arange(bm, device=device).view(1, 1, 1, bm, 1)
        rk = torch.arange(bk, device=device).view(1, 1, 1, 1, bk)

        kb = self.col_indices.to(device=device).view(B, MB, max_nnz, 1, 1).to(torch.int64)
        m = mb_idx.to(torch.int64) * bm + rm.to(torch.int64)
        k = kb * bk + rk.to(torch.int64)
        lin = m * K + k

        lin_flat = lin.reshape(B, -1)
        active_flat = (
            active.view(B, MB, max_nnz, 1, 1)
            .expand(B, MB, max_nnz, bm, bk)
            .reshape(B, -1)
        )
        lin_flat = torch.where(active_flat, lin_flat, torch.zeros_like(lin_flat))

        dW_flat = dW.reshape(B, -1)
        gathered = dW_flat.gather(1, lin_flat)
        gathered = torch.where(active_flat, gathered, torch.zeros_like(gathered))
        return gathered.view(B, MB, max_nnz, bm, bk)


def _make_block_mask(
    MB: int,
    KB: int,
    *,
    rule: Literal["random", "checkerboard", "keep_every_p"],
    keep_ratio: float,
    seed: int,
    p: int,
) -> torch.Tensor:
    if rule == "checkerboard":
        ii = torch.arange(MB)[:, None]
        jj = torch.arange(KB)[None, :]
        mask = ((ii + jj) % 2 == 0)
        if keep_ratio >= 0.999:
            return mask
        if keep_ratio <= 0.001:
            return torch.zeros((MB, KB), dtype=torch.bool)
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        rnd = torch.rand((MB, KB), generator=g)
        return mask & (rnd < (keep_ratio / 0.5))

    if rule == "keep_every_p":
        if p <= 0:
            raise ValueError("p must be > 0")
        ii = torch.arange(MB)[:, None]
        jj = torch.arange(KB)[None, :]
        return ((ii * KB + jj) % p) != 0

    if rule == "random":
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        return torch.rand((MB, KB), generator=g) < keep_ratio

    raise ValueError(f"unknown rule: {rule}")


def sparsify_to_bcsr(
    W: torch.Tensor,
    *,
    block_m: int,
    block_k: int,
    rule: Literal["random", "checkerboard", "keep_every_p"] = "checkerboard",
    keep_ratio: float = 0.5,
    seed: int = 0,
    p: int = 4,
    block_mask: Optional[torch.Tensor] = None,
) -> Tuple[BlockSparseBCSR, torch.Tensor]:
    if W.ndim != 3:
        raise ValueError("W must be a 3D tensor of shape (B, M, K)")
    if not W.is_contiguous():
        W = W.contiguous()

    B, M, K = W.shape
    if M % block_m != 0:
        raise ValueError("M must be divisible by block_m")
    if K % block_k != 0:
        raise ValueError("K must be divisible by block_k")

    MB = M // block_m
    KB = K // block_k

    if block_mask is None:
        block_mask = _make_block_mask(
            MB,
            KB,
            rule=rule,
            keep_ratio=keep_ratio,
            seed=seed,
            p=p,
        )
    else:
        if block_mask.shape != (MB, KB):
            raise ValueError("block_mask shape must be (MB, KB)")
        block_mask = block_mask.to(dtype=torch.bool, device="cpu")

    row_nnz_cpu = block_mask.sum(dim=1).to(dtype=torch.int32)
    max_nnz = int(row_nnz_cpu.max().item()) if MB > 0 else 0
    if max_nnz <= 0:
        max_nnz = 1

    col_indices = torch.zeros((B, MB, max_nnz), device=W.device, dtype=torch.int32)
    row_nnz = row_nnz_cpu[None, :].repeat(B, 1).to(device=W.device)
    values = torch.zeros((B, MB, max_nnz, block_m, block_k), device=W.device, dtype=W.dtype)

    W_masked = torch.zeros_like(W)

    col_lists = [torch.nonzero(block_mask[r], as_tuple=False).flatten().to(dtype=torch.int32) for r in range(MB)]
    for b in range(B):
        for mb in range(MB):
            cols = col_lists[mb]
            nnz = int(cols.numel())
            if nnz == 0:
                continue
            col_indices[b, mb, :nnz] = cols.to(device=W.device)
            for t in range(nnz):
                kb = int(cols[t].item())
                w_block = W[
                    b,
                    mb * block_m : (mb + 1) * block_m,
                    kb * block_k : (kb + 1) * block_k,
                ]
                values[b, mb, t] = w_block
                W_masked[
                    b,
                    mb * block_m : (mb + 1) * block_m,
                    kb * block_k : (kb + 1) * block_k,
                ] = w_block

    bcsr = BlockSparseBCSR(
        values=values,
        col_indices=col_indices,
        row_nnz=row_nnz,
        block_m=block_m,
        block_k=block_k,
        M=M,
        K=K,
    )
    return bcsr, W_masked
