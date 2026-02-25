# Sparse-Speedup: 块稀疏 torch.bmm 加速算子（Triton）

目标：对“按规则切块并将部分块直接置零”的参数矩阵 `W`，实现一个跳过零块的 GPU 算子，用于加速 `torch.bmm(W, X)` 的计算。

本工程提供：
- 块稀疏权重的 BCSR（block-compressed sparse row）打包
- Triton 实现的 `blocksparse_bmm`（接口与 `torch.bmm` 对齐：`(B, M, K) @ (B, K, N) -> (B, M, N)`）
- correctness 校验与性能 benchmark 示例（对比 `torch.bmm`）

## 1. 安装

建议在已安装 CUDA 版 PyTorch 的环境中使用。

```bash
pip install -e .
```

依赖：
- `torch`
- `triton`（Linux + NVIDIA CUDA 环境；在 macOS 下会自动跳过并回退到 `torch.bmm`）

## 2. 编译与执行（5090 / Linux + CUDA）

本工程为 Python + Triton 实现，不需要额外 C++ 编译；Triton kernel 会在首次运行时进行即时编译（JIT），后续会复用缓存。

### 2.1 环境准备

建议 Python 3.10/3.11。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

安装 CUDA 版 PyTorch（示例：CUDA 12.4；请按你的 CUDA 版本选择）：

```bash
pip install --index-url https://download.pytorch.org/whl/cu124 torch
```

安装 Triton：

```bash
pip install triton
```

安装本工程（开发态可编辑安装）：

```bash
cd /path/to/Sparse-Speedup
pip install -e .
```

验证环境：

```bash
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0))"
python -c "import triton; print('triton', triton.__version__)"
```

### 2.2 执行样例（随机初始化 W 与 X）

样例脚本会随机初始化参数矩阵与激活：
- `W = torch.randn((B, M, K), device='cuda', dtype=...)`
- `X = torch.randn((B, K, N), device='cuda', dtype=...)`

运行 correctness + 性能对比（对比 `torch.bmm(W_masked, X)` 与新算子）：

```bash
python examples/benchmark_bmm.py \
  --B 8 --M 4096 --K 4096 --N 1024 \
  --block-m 128 --block-k 64 --block-n 128 \
  --keep-ratio 0.5 --rule checkerboard \
  --dtype fp16 --iters 200
```

只跑 correctness（更小尺寸，快速验证）：

```bash
python examples/correctness_cpu.py --B 2 --M 128 --K 128 --N 64 --block-m 64 --block-k 64
```

### 2.3 快速开始（简化入口）

运行 benchmark（会做正确性校验 + 计时对比）：

```bash
python examples/benchmark_bmm.py
```

你可以在脚本里调整：
- `B, M, K, N`
- 块大小 `BLOCK_M, BLOCK_K`
- 稀疏规则（示例为规则置零 + 可控稀疏率）

## 3. 5090 参数选择建议（推理场景）

- dtype：优先 `fp16` 或 `bf16`，更容易触发高吞吐路径
- 块大小：`block-m=128, block-k=64` 是通用起点（需满足 `M % block_m == 0` 且 `K % block_k == 0`）
- 输出 tile：固定 `block-m/block-k` 后扫描 `block-n`（如 64/128/256）找到最优
- 稀疏率：`keep-ratio` 越低（更稀疏），跳过的块越多，越可能获得加速

## 4. 训练支持

`blocksparse_bmm` 已支持训练模式：当输入 `X` 或稀疏权重的 `values` 需要梯度时，会走可反传路径，能够对：
- `X`（激活）反传 `dX`
- `values`（非零块参数）反传 `dValues`

说明：
- 结构化稀疏的 pattern（`row_nnz/col_indices`）在训练中视为常量；只有非零块的数值参数参与训练
- 推理场景建议提前打包并复用；训练场景可将 `values` 作为 `nn.Parameter` 使用

## 5. 单层 Transformer 使用案例

提供了一个单层 Transformer block 的训练 step 示例，线性层可选择：
- dense：`nn.Linear`
- sparse：`BlockSparseLinear`（内部用 `blocksparse_bmm` 做投影）

CPU 上也可跑通训练逻辑；性能对比请在 5090（Linux + CUDA）上运行。

```bash
python examples/transformer_one_layer.py \
  --mode sparse --device cuda --dtype fp16 \
  --B 8 --S 256 --d-model 1024 --n-heads 16 --d-ff 4096 \
  --keep-ratio 0.5 --block-m 128 --block-k 64
```

对照 dense：

```bash
python examples/transformer_one_layer.py \
  --mode dense --device cuda --dtype fp16 \
  --B 8 --S 256 --d-model 1024 --n-heads 16 --d-ff 4096
```

## 6. 设计说明（简述）

### 3.1 稀疏格式

将 `W[b] (M x K)` 按 `(BLOCK_M x BLOCK_K)` 切块，按规则将部分块置零。

然后将非零块按“块 CSR”打包：
- 每个 `m_block`（行块）保存其非零 `k_block` 列索引列表（padding 到 `max_nnz_per_row`）
- 存储对应的 `W_block (BLOCK_M x BLOCK_K)` 值

这种格式允许 kernel 在 K 维循环中跳过全零块。

### 3.2 Triton kernel

每个 program 负责一个输出 tile：`(batch, m_block, n_tile)`，并：
- 遍历该 `m_block` 的非零 `k_block` 列表
- 取 `W_block` 与 `X` 的对应 `K` slice 做 `tl.dot` 累加

`tl.dot` 会在满足对齐与 tile 尺寸约束时走 tensor core 路径（fp16/bf16），适配高端 GPU（如 5090）的大吞吐特性。

## 7. 注意事项

- 该实现针对“块结构化稀疏”有效：零是按块置零，而非元素级随机稀疏。
- `W` 的稀疏 pattern 在推理中通常是常量；建议提前打包 BCSR 后反复复用。
- 当前实现优先覆盖推理场景（一般 `B` 不大），如需训练支持（反向传播）可以继续扩展 autograd。
