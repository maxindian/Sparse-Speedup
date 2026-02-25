import argparse
import os
import sys
import time

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from sparse_bmm import blocksparse_bmm, sparsify_to_bcsr


def bench(fn, iters: int = 200, warmup: int = 50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    return ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--B", type=int, default=8)
    parser.add_argument("--M", type=int, default=4096)
    parser.add_argument("--K", type=int, default=4096)
    parser.add_argument("--N", type=int, default=1024)
    parser.add_argument("--block-m", type=int, default=128)
    parser.add_argument("--block-k", type=int, default=64)
    parser.add_argument("--block-n", type=int, default=128)
    parser.add_argument("--keep-ratio", type=float, default=0.5)
    parser.add_argument("--rule", type=str, default="checkerboard", choices=["random", "checkerboard", "keep_every_p"])
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this benchmark")

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    device = torch.device("cuda")
    torch.manual_seed(0)

    B, M, K, N = args.B, args.M, args.K, args.N
    W = torch.randn((B, M, K), device=device, dtype=dtype)
    X = torch.randn((B, K, N), device=device, dtype=dtype)

    bcsr, W_masked = sparsify_to_bcsr(
        W,
        block_m=args.block_m,
        block_k=args.block_k,
        rule=args.rule,
        keep_ratio=args.keep_ratio,
        seed=0,
    )

    with torch.no_grad():
        y_ref = torch.bmm(W_masked, X)
        y_opt = blocksparse_bmm(bcsr, X, block_n=args.block_n)
        max_err = (y_ref - y_opt).abs().max().item()

    def ref():
        torch.bmm(W_masked, X)

    def opt():
        blocksparse_bmm(bcsr, X, block_n=args.block_n)

    ms_ref = bench(ref, iters=args.iters)
    ms_opt = bench(opt, iters=args.iters)

    print("==== shapes ====")
    print(f"B={B} M={M} K={K} N={N} dtype={args.dtype}")
    print(f"block_m={args.block_m} block_k={args.block_k} block_n={args.block_n}")
    print(f"keep_ratio={args.keep_ratio} rule={args.rule} max_nnz_per_row={bcsr.max_nnz_per_row}")
    print("==== correctness ====")
    print(f"max_abs_err: {max_err:.4e}")
    print("==== performance ====")
    print(f"torch.bmm (dense-zeros): {ms_ref:.3f} ms")
    print(f"blocksparse_bmm (triton): {ms_opt:.3f} ms")
    print(f"speedup: {ms_ref / ms_opt:.2f}x")


if __name__ == "__main__":
    t0 = time.time()
    main()
    torch.cuda.synchronize()
    print(f"total_time: {time.time() - t0:.2f} s")
