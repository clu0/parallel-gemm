import os

import torch
import torch.distributed as dist

from parallel_gemm import AllGatherGemm, GemmRS


def rand(rows, cols):
    return torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)


def check(name, actual, expected, limit):
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    dist.all_reduce(error, op=dist.ReduceOp.MAX)
    assert error.item() < limit, (name, error.item())
    if dist.get_rank() == 0:
        print(f"{name}: {error.item():.2e} relative error")


def projections(size):
    m = 8192
    for n, k in [(8192, 2048), (8192, 7168)]:
        op = GemmRS(m, n, k)
        x, w = rand(m, k), rand(n, k)
        expected = torch.empty_like(op.out)
        dist.reduce_scatter_tensor(expected, x @ w.T)
        check(f"GEMM-RS K={k}", op(x, w), expected, 1e-2)
        residual = rand(m // size, n)
        check(f"GEMM-RS K={k} + residual", op(x, w, residual), expected + residual, 1e-2)

    x = rand(m // size, 8192)
    full = torch.empty(m, 8192, dtype=x.dtype, device=x.device)
    dist.all_gather_into_tensor(full, x)
    for n in (2560, 14336):
        w = rand(n, 8192)
        expected = full @ w.T
        for mode in ("multicast", "copy_engine"):
            op = AllGatherGemm(m, n, 8192, mode)
            out, gathered = op(x, w)
            assert torch.equal(gathered, full)
            check(f"AG-GEMM {mode} N={n}", out, expected, 1e-3)


def repeated_calls(rank, size):
    m, n, k = size * 512, 512, 512
    w = torch.ones(n, k, dtype=torch.bfloat16, device="cuda")
    rs = GemmRS(m, n, k)
    mc = AllGatherGemm(m, n, k, "multicast")
    ce = AllGatherGemm(m, n, k, "copy_engine")

    # Start two calls before rollover, including each protocol's signals per epoch.
    for op, signals in [(rs, size - 1), (mc, 16), (ce, 1)]:
        op.epoch = 2**32 - 2
        op.flags[:size].fill_(-2)
        op.flags[size:].fill_(-2 * signals)
    dist.barrier()

    errors = []
    for i in range(12):
        x = torch.full((m, k), i + rank, dtype=w.dtype, device=w.device)
        reduced = rs(x, w)
        errors.append((reduced != k * (size * i + sum(range(size)))).any())
        for op in (mc, ce):
            shard = op.input_buffer()
            shard.fill_(i + rank)
            out, _ = op(shard, w)
            expected = (torch.arange(size, device=w.device) + i) * k
            errors.append((out.view(size, -1) != expected[:, None]).any())
    assert not torch.stack(errors).any().item()


if __name__ == "__main__":
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        torch.manual_seed(42 + dist.get_rank())
        projections(dist.get_world_size())
        repeated_calls(dist.get_rank(), dist.get_world_size())
        if dist.get_rank() == 0:
            print("All tests passed")
    finally:
        dist.destroy_process_group()
