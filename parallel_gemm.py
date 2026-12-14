from functools import cache, partial
from pathlib import Path
from typing import Literal

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.utils.cpp_extension import load


@cache
def _extension():
    source = Path(__file__).resolve().parent / "csrc" / "bindings.cu"
    return load(
        name="parallel_gemm_cuda",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_103a,code=sm_103a"],
        extra_ldflags=["-lcuda"],
    )


def _gather_order(rank, size, m, n, tile_m, multicast):
    rows = m // size
    local = range(rank * rows, (rank + 1) * rows, tile_m)
    peers = [(rank + i) % size for i in range(1, size)]
    chunks = []
    flags = {}
    if multicast:
        remote = [p * rows + r for r in range(0, rows, tile_m) for p in peers]
        flags.update((row, row // 256) for row in remote)
    else:
        remote = []
        chunks = [(p, p * rows, rows) for p in peers]
        if n <= 4096 and rows >= 4 * tile_m:
            p, start, count = chunks.pop()
            cut = count - 2 * tile_m
            chunks.extend([(p, start, cut), (p, start + cut, count - cut)])
        for flag, (_, start, count) in enumerate(chunks):
            for row in range(start, start + count, tile_m):
                flags[row] = flag
                remote.append(row)

    width = n if n <= 4096 else 8 * 256
    queues = [[], []]
    for phase in (local, remote):
        for die, queue in enumerate(queues):
            for col in range(0, n, width):
                for row in phase[die::2]:
                    for c in range(col, min(col + width, n), 256):
                        queue.append((row, c, flags.get(row, -1)))
    return queues, chunks


def _scatter_order(rank, size, m, n, k, tile_m):
    rows = m // size
    first = (rank + 1) * rows
    queues = [[], []]
    if k <= 4096:
        for r in range(0, rows, tile_m):
            for i in range(size):
                row = (first + r + i * rows) % m
                for c in range(0, n, 256):
                    queues[int(c >= n // 2)].append((row, c, -1))
    else:
        for col in range(0, n, 8 * 256):
            for r in range(0, m, tile_m):
                row = (first + r) % m
                for c in range(col, min(n, col + 8 * 256), 256):
                    queues[int(r >= m // 2)].append((row, c, -1))
    return queues


def _schedule(queues, clusters, tile_m, k, device):
    blocks = k // 64
    total = sum(map(len, queues))
    tail = total % clusters
    parts = min(4, clusters // tail, blocks // 4) if tail and total > clusters else 1
    if parts == 1:
        tail = 0

    # Split only the incomplete final wave. Each tile's last part sums the others in FP32.
    split = []
    first = round(tail * len(queues[0]) / total)
    for queue, count in zip(queues, (first, tail - first)):
        if count:
            split.extend(queue[-count:])
            del queue[-count:]
    tasks = [(*tile, 0, blocks, 0, 0, 1) for queue in queues for tile in queue]
    for slot, tile in enumerate(split):
        for i in range(parts):
            tasks.append((*tile, i * blocks // parts, (i + 1) * blocks // parts, slot, i, parts))

    offsets = (0, len(queues[0]), total - tail, len(tasks))
    tiles = torch.tensor(tasks, device=device, dtype=torch.int32)
    counters = torch.zeros(4 + tail, device=device, dtype=torch.int32)
    partials = torch.empty((tail, parts - 1, tile_m, 256), device=device, dtype=torch.float32)
    return tiles, offsets, counters, partials


class _Gemm:
    def __init__(self, m, n, k, group, mode):
        group = group if group is not None else dist.group.WORLD
        self.rank, self.size = group.rank(), group.size()
        self.group = group.group_name
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.m, self.n, self.k = m, n, k
        if not 2 <= self.size <= 8 or min(m, n, k) <= 0:
            raise ValueError("Expected 2–8 ranks and positive dimensions")
        if m % (256 * self.size) or n % 256 or k % 512:
            raise ValueError("M/P and N must be multiples of 256, K a multiple of 512")
        self.rows = m // self.size
        self.epoch = 0
        self.stream = torch.cuda.current_stream()

        large = k >= 7168 and m // 512 * (n // 256) >= 400
        tm = 2 if large and self.rows % 512 == 0 else 1
        tile_m = 256 * tm
        multicast = mode == "multicast"
        comm_sms = (8 if n <= 4096 else 4) if multicast else 0
        spread = 0
        if mode == "gemm_rs":
            queues = _scatter_order(self.rank, self.size, m, n, k, tile_m)
            if k <= 4096:
                spread = 120 if m <= 16384 else 90
        else:
            queues, self.chunks = _gather_order(self.rank, self.size, m, n, tile_m, multicast)

        props = torch.cuda.get_device_properties(self.device)
        clusters = (props.multi_processor_count - comm_sms) // 2
        schedule = _schedule(queues, clusters, tile_m, k, self.device)
        self.flags, self.signals = self._symmetric((self.size + m // 256,), torch.int32)
        self.flags.zero_()
        self.signals.barrier()
        flags_mc = self.signals.multicast_ptr if multicast else 0
        if multicast and not flags_mc:
            raise RuntimeError("Multicast requires NVSwitch multicast support")
        self._run = partial(
            getattr(_extension(), mode),
            self.rank,
            self.signals.buffer_ptrs,
            flags_mc,
            *schedule,
            tm,
            comm_sms,
            spread,
        )

    def _symmetric(self, shape, dtype=torch.bfloat16):
        t = symm_mem.empty(shape, dtype=dtype, device=self.device)
        return t, symm_mem.rendezvous(t, self.group)

    def _check(self, t, rows, cols):
        if t.shape != (rows, cols) or t.device != self.device or t.dtype != torch.bfloat16:
            raise ValueError(f"Expected a BF16 tensor of shape {(rows, cols)} on {self.device}")
        if not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError("Expected contiguous, 16-byte aligned storage")

    def _inputs(self, x, w, rows):
        if torch.cuda.current_stream() != self.stream or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Use the original CUDA stream in eager mode")
        self._check(x, rows, self.k)
        self._check(w, self.n, self.k)


class GemmRS(_Gemm):
    def __init__(self, m: int, n: int, k: int, group: dist.ProcessGroup | None = None):
        super().__init__(m, n, k, group, "gemm_rs")
        self.out, self.handle = self._symmetric((self.rows, n))

    @torch.no_grad()
    def __call__(
        self, x: torch.Tensor, w: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor:
        self._inputs(x, w, self.m)
        if residual is None:
            self.out.zero_()
        else:
            self._check(residual, self.rows, self.n)
            self.out.copy_(residual)
        self.epoch = (self.epoch + 1) & 0xFFFFFFFF
        self._run(self.epoch, x, w, self.handle.buffer_ptrs, 0)
        return self.out


class AllGatherGemm(_Gemm):
    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        mode: Literal["multicast", "copy_engine"],
        group: dist.ProcessGroup | None = None,
    ):
        if mode not in ("multicast", "copy_engine"):
            raise ValueError("Choose 'multicast' or 'copy_engine'")
        super().__init__(m, n, k, group, mode)
        self.copy_stream = torch.cuda.Stream() if mode == "copy_engine" else None
        # A peer may still be reading this call's shard when we start the next call.
        self.buffers = [self._symmetric((m, k)) for _ in range(2)]

    def input_buffer(self) -> torch.Tensor:
        x, _ = self.buffers[self.epoch % 2]
        return x.narrow(0, self.rank * self.rows, self.rows)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._inputs(x, w, self.rows)
        full, handle = self.buffers[self.epoch % 2]
        dst = self.input_buffer()
        if x.data_ptr() != dst.data_ptr():
            dst.copy_(x)
        self.epoch = (self.epoch + 1) & 0xFFFFFFFF
        out = torch.empty((self.m, self.n), device=self.device, dtype=torch.bfloat16)
        if self.copy_stream is None:
            self._run(self.epoch, full, w, [out.data_ptr()], handle.multicast_ptr)
        else:
            self.copy_stream.wait_stream(self.stream)
            _extension().pull(
                self.copy_stream.cuda_stream,
                self.rank,
                self.epoch,
                self.k,
                self.signals.buffer_ptrs,
                handle.buffer_ptrs,
                self.chunks,
            )
            self._run(self.epoch, full, w, [out.data_ptr()], 0)
            self.stream.wait_stream(self.copy_stream)
        return out, full
