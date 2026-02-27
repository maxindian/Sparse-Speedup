# 3. Method: Hardware-Efficient Block-Sparse Operator

## 3.1 Problem Formulation
Standard Batched Matrix Multiplication (BMM) computes $Y = WX$, where $W \in \mathbb{R}^{B \times M \times K}$ represents the model weights and $X \in \mathbb{R}^{B \times K \times N}$ represents the input activations. In modern Large Language Models (LLMs), $W$ often exhibits high redundancy. We introduce a block-wise sparsity mask $\mathcal{M} \in \{0, 1\}^{B \times (M/B_m) \times (K/B_k)}$, where $B_m$ and $B_k$ denote the block size dimensions. The sparse computation is defined as:

$$
Y_{b, i, j} = \sum_{k=1}^{K} (W_{b, i, k} \cdot \mathcal{M}_{b, \lfloor i/B_m \rfloor, \lfloor k/B_k \rfloor}) \cdot X_{b, k, j}
$$

Unlike fine-grained (element-wise) sparsity, block sparsity aligns with the tiling mechanisms of modern GPUs (e.g., Tensor Cores), allowing for sustained high arithmetic intensity.

## 3.2 Block-Compressed Sparse Row (BCSR) Representation
To efficiently store and retrieve the sparse weights without the overhead of explicit zero-checks during computation, we adopt a modified Block-Compressed Sparse Row (BCSR) format. The dense weight tensor $W$ is compressed into three compact structures:

1.  **Values ($\mathcal{V}$)**: A tensor containing only the non-zero blocks, flattened into a dense list per block-row.
    $$ \mathcal{V} \in \mathbb{R}^{B \times (M/B_m) \times \text{nnz}_{max} \times B_m \times B_k} $$
2.  **Column Indices ($\mathcal{C}$)**: Stores the column block index for each stored block.
    $$ \mathcal{C} \in \mathbb{Z}^{B \times (M/B_m) \times \text{nnz}_{max}} $$
3.  **Row Counts ($\mathcal{R}$)**: The actual number of non-zero blocks per row, enabling dynamic loop bounds.
    $$ \mathcal{R} \in \mathbb{Z}^{B \times (M/B_m)} $$

This format decouples the sparsity pattern from the computation kernel, reducing the memory footprint from $O(BMK)$ to $O(B \cdot \rho \cdot MK)$, where $\rho$ is the density ratio.

## 3.3 Triton-based Kernel Implementation
We implement the operator using OpenAI Triton to explicitly manage the GPU memory hierarchy. The computation grid is parallelized over the batch dimension $B$, the output rows $M$, and the output columns $N$.

**Tiling Strategy**:
Each thread block (Program ID) computes a strictly defined output tile of size $B_m \times B_n$. The execution flow follows:
1.  **Pointer Arithmetic**: Compute base pointers for $W$ (sparse) and $X$ (dense) in High Bandwidth Memory (HBM).
2.  **Sparse Gathering**: For a given block-row $u$, the kernel iterates only over the valid indices $v \in \mathcal{C}[u]$.
3.  **Tensor Core Accumulation**:
    $$ \text{Acc} \leftarrow \text{Acc} + \text{dot}(\mathcal{V}[u, v], X[v \cdot B_k : (v+1) \cdot B_k, :]) $$
    By enforcing $B_m, B_k \ge 16$ (e.g., $64, 128$), we ensure the operations map directly to hardware MMA (Matrix-Multiply-Accumulate) instructions.
4.  **Epilogue**: The accumulated result in SRAM is written back to $Y$ in global memory with coalesced access.

## 3.4 Theoretical Complexity Analysis
Let $\rho$ be the sparsity density ($0 < \rho \le 1$). The theoretical FLOPs reduction is linear with respect to sparsity:
$$ \text{FLOPs}_{sparse} = \rho \cdot \text{FLOPs}_{dense} = 2 \cdot B \cdot N \cdot (M \cdot K \cdot \rho) $$
However, the actual speedup depends on the arithmetic intensity. By skipping entire blocks of zeros, we effectively reduce the memory bandwidth requirement for $W$ by a factor of $1/\rho$, moving the bottleneck from memory (in low-batch inference) to compute, while maintaining Tensor Core utilization.
