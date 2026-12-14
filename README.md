# parallel-gemm

Three fused BF16 kernels for NVLink-connected B300 GPUs. All three share a persistent two-SM GEMM.

| Operation | Communication | Input per rank | Weight per rank | Output per rank |
|---|---|---|---|---|
| GEMM-RS | TMA reduce-add into the owning rank | `[M, K]` | `[N, K]` | `[M/P, N]` |
| AG-GEMM, multicast | Dedicated SMs push strips through NVSwitch | `[M/P, K]` | `[N, K]` | `[M, N]` |
| AG-GEMM, copy engine | A side stream pulls chunks from each peer | `[M/P, K]` | `[N, K]` | `[M, N]` |

Weights are stored as rows. Each GEMM computes `x @ w.T`. For GEMM-RS, K is local to the rank. For AG-GEMM, N is local to the rank.

## Run

Use PyTorch with CUDA symmetric memory, a CUDA 13 toolkit with `nvcc` on `PATH`, and Ninja. Multicast requires NVSwitch multicast support. The extension builds on first use. Tested on 2, 4 and 8 GPUs with PyTorch 2.15 and CUDA 13.0.

```sh
torchrun --standalone --nproc-per-node=4 test.py
```

## Use

Set the current CUDA device and initialize the distributed process group on each rank. Construct and call the operators in the same order on all ranks.

```python
from parallel_gemm import AllGatherGemm, GemmRS

qkv = AllGatherGemm(8192, 2560, 8192, mode="multicast")
gate_up = AllGatherGemm(8192, 14336, 8192, mode="copy_engine")
down = GemmRS(8192, 8192, 7168)

qkv_out, x_full = qkv(x_shard, w_qkv)
gate_up_out, h_full = gate_up(h_shard, w_gate_up)
y_shard = down(activations, w_down, residual=residual_shard)
```
