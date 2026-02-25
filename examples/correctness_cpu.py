import argparse
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from sparse_bmm import blocksparse_bmm, sparsify_to_bcsr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--B", type=int, default=2)
    parser.add_argument("--M", type=int, default=256)
    parser.add_argument("--K", type=int, default=256)
    parser.add_argument("--N", type=int, default=128)
    parser.add_argument("--block-m", type=int, default=64)
    parser.add_argument("--block-k", type=int, default=64)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device("cpu")
    dtype = torch.float32

    W = torch.randn((args.B, args.M, args.K), device=device, dtype=dtype)
    X = torch.randn((args.B, args.K, args.N), device=device, dtype=dtype)

    bcsr, W_masked = sparsify_to_bcsr(
        W.cuda() if torch.cuda.is_available() else W,
        block_m=args.block_m,
        block_k=args.block_k,
        rule="checkerboard",
        keep_ratio=0.5,
        seed=0,
    )

    bcsr_dense = bcsr.to_dense().cpu()
    max_block_err = (bcsr_dense - W_masked.cpu()).abs().max().item()

    y_ref = torch.bmm(W_masked.cpu(), X)
    y_opt = blocksparse_bmm(bcsr, X.cuda() if torch.cuda.is_available() else X).cpu()
    max_err = (y_ref - y_opt).abs().max().item()

    print(f"max_abs_err(W_dense): {max_block_err:.4e}")
    print(f"max_abs_err(Y):       {max_err:.4e}")


if __name__ == "__main__":
    main()
