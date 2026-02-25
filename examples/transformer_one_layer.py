import argparse
import math
import os
import sys
import time

import torch
from torch import nn

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from sparse_bmm import BlockSparseLinear


class DenseLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, *, bias: bool = True, device=None, dtype=None):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class TinyTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        linear_cls,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv = linear_cls(d_model, 3 * d_model, device=device, dtype=dtype)
        self.proj = linear_cls(d_model, d_model, device=device, dtype=dtype)

        self.ff1 = linear_cls(d_model, d_ff, device=device, dtype=dtype)
        self.ff2 = linear_cls(d_ff, d_model, device=device, dtype=dtype)

        self.ln1 = nn.LayerNorm(d_model, device=device, dtype=dtype)
        self.ln2 = nn.LayerNorm(d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape

        h = self.ln1(x)
        qkv = self.qkv(h)
        q, k, v = qkv.split(self.d_model, dim=-1)

        q = q.view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, S, self.n_heads, self.d_head).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = torch.softmax(attn, dim=-1)
        y = torch.matmul(attn, v)
        y = y.transpose(1, 2).contiguous().view(B, S, D)
        y = self.proj(y)
        x = x + y

        h = self.ln2(x)
        y = self.ff2(torch.nn.functional.gelu(self.ff1(h)))
        x = x + y
        return x


def bench_train_step(model: nn.Module, x: torch.Tensor, target: torch.Tensor, iters: int, warmup: int):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    if x.is_cuda:
        for _ in range(warmup):
            opt.zero_grad(set_to_none=True)
            y = model(x)
            loss = loss_fn(y, target)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            y = model(x)
            loss = loss_fn(y, target)
            loss.backward()
            opt.step()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / iters
        return ms, float(loss.detach().cpu())

    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        y = model(x)
        loss = loss_fn(y, target)
        loss.backward()
        opt.step()

    t0 = time.time()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        y = model(x)
        loss = loss_fn(y, target)
        loss.backward()
        opt.step()
    ms = (time.time() - t0) * 1000.0 / iters
    return ms, float(loss.detach().cpu())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="sparse", choices=["sparse", "dense"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--B", type=int, default=8)
    parser.add_argument("--S", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=1024)
    parser.add_argument("--n-heads", type=int, default=16)
    parser.add_argument("--d-ff", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--keep-ratio", type=float, default=0.5)
    parser.add_argument("--block-m", type=int, default=128)
    parser.add_argument("--block-k", type=int, default=64)
    args = parser.parse_args()

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    torch.manual_seed(0)

    if args.mode == "dense":
        linear_cls = lambda in_f, out_f, device=None, dtype=None: DenseLinear(
            in_f, out_f, device=device, dtype=dtype
        )
    else:
        linear_cls = lambda in_f, out_f, device=None, dtype=None: BlockSparseLinear(
            in_f,
            out_f,
            block_m=args.block_m,
            block_k=args.block_k,
            keep_ratio=args.keep_ratio,
            rule="checkerboard",
            device=device,
            dtype=dtype,
        )

    model = TinyTransformerBlock(
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        linear_cls=linear_cls,
        device=device,
        dtype=dtype,
    )

    x = torch.randn((args.B, args.S, args.d_model), device=device, dtype=dtype)
    target = torch.randn((args.B, args.S, args.d_model), device=device, dtype=dtype)

    ms, loss = bench_train_step(model, x, target, iters=args.iters, warmup=args.warmup)
    print(f"mode={args.mode} device={args.device} dtype={args.dtype}")
    print(f"B={args.B} S={args.S} d_model={args.d_model} n_heads={args.n_heads} d_ff={args.d_ff}")
    if args.mode == "sparse":
        print(f"keep_ratio={args.keep_ratio} block_m={args.block_m} block_k={args.block_k}")
    print(f"train_step: {ms:.3f} ms/iter, loss={loss:.6f}")


if __name__ == "__main__":
    main()
