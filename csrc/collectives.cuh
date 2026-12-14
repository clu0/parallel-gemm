#pragma once

#include "ptx.cuh"

namespace pg {

enum class Op { ReduceScatter, Multicast, CopyEngine };
constexpr int MaxRanks = 8;
constexpr int StripRows = 256;
constexpr int PieceRows = 16;
constexpr int Workers = 4;
constexpr int BoxBytes = 16 * 1024;
constexpr int Buffers = 3;

struct Peers {
    int rank, size, rows, k;
    uint32_t epoch;
    int *flags[MaxRanks];
    int *multicast_flags;
    uint8_t *input, *multicast_input;

    __device__ int *local() const { return flags[rank]; }
    __device__ int *ready() const { return local() + size; }

    __device__ void arrive() const {
        for (int peer = 0; peer < size; ++peer)
            if (peer != rank) st_release_sys(flags[peer] + rank, epoch);
    }
};

__device__ inline void wait_epoch(const int *flag, uint32_t target) {
    // The distance stays below half the counter range, including at rollover.
    while (uint32_t(ld_acquire_sys(flag)) - target >= 0x80000000u)
        __nanosleep(64);
}

__device__ inline void scatter(const Peers &peers, const CUtensorMap *out, const void *src, int row, int col,
                               unsigned &arrived) {
    int peer = row / peers.rows;
    if (peer != peers.rank && !(arrived & (1u << peer))) {
        wait_epoch(peers.local() + peer, peers.epoch);
        fence_proxy_async_global();
        arrived |= 1u << peer;
    }
    tma_reduce_add_2d(&out[peer], src, col, row % peers.rows);
}

__device__ inline void finish_scatter(const Peers &peers) {
    fence_acq_rel_sys();
    for (int peer = 0; peer < peers.size; ++peer)
        if (peer != peers.rank) red_add_relaxed_sys(peers.flags[peer] + peers.size, 1);
    wait_epoch(peers.ready(), (peers.size - 1) * peers.epoch);
}

__device__ inline void multicast(const Peers &peers, uint8_t *smem, int comm_sms, uint64_t policy) {
    if (blockIdx.x == 0 && threadIdx.x == 0) peers.arrive();
    if (warp_id() >= Workers || !elect_one()) return;

    const int worker = blockIdx.x * Workers + warp_id();
    const int stride = comm_sms * Workers;
    const int pieces = peers.rows / PieceRows;
    if (worker >= pieces) return;
    for (int peer = 0; peer < peers.size; ++peer)
        if (peer != peers.rank) wait_epoch(peers.local() + peer, peers.epoch);

    auto *buf = smem + warp_id() * Buffers * BoxBytes;
    auto *bars = reinterpret_cast<uint64_t *>(smem + Workers * Buffers * BoxBytes) + warp_id() * Buffers;
    for (int b = 0; b < Buffers; ++b)
        mbar_init(bars + b, 1);
    fence_barrier_init();

    const int boxes = PieceRows * peers.k * 2 / BoxBytes;
    const int count = ((pieces - 1 - worker) / stride + 1) * boxes;
    auto piece = [&](int i) { return peers.rank * pieces + worker + (i / boxes) * stride; };
    auto offset = [&](int i) { return (int64_t(piece(i)) * boxes + i % boxes) * BoxBytes; };
    auto load = [&](int i) {
        const int b = i % Buffers;
        mbar_arrive_expect_tx(bars + b, BoxBytes);
        bulk_load_hint(buf + b * BoxBytes, peers.input + offset(i), BoxBytes, bars + b, policy);
    };
    auto publish = [&](int i) {
        fence_proxy_async_global();
        int strip = piece(i) / (StripRows / PieceRows);
        int *flag = peers.multicast_flags + peers.size + strip;
        asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;" ::"l"(flag) : "memory");
    };

    for (int i = 0; i < min(count, Buffers); ++i)
        load(i);
    for (int i = 0; i < count; ++i) {
        const int b = i % Buffers;
        mbar_wait(bars + b, (i / Buffers) & 1);
        bulk_store_hint(peers.multicast_input + offset(i), buf + b * BoxBytes, BoxBytes, policy);
        tma_store_commit();

        // Publish the previous piece one box late so the last store can stay in flight.
        if (i > 0 && i % boxes == 0) {
            tma_store_wait_all<1>();
            publish(i - 1);
        } else {
            tma_store_wait_read<1>();
        }
        if (i > 0 && i + Buffers - 1 < count) load(i + Buffers - 1);
    }
    tma_store_wait_all<0>();
    publish(count - 1);
}

template <Op op, int TM> __device__ inline void wait_input(const Peers &peers, int flag) {
    if constexpr (op == Op::Multicast) {
        for (int i = 0; i < TM; ++i)
            wait_epoch(peers.ready() + flag + i, peers.epoch * (StripRows / PieceRows));
    } else {
        wait_epoch(peers.ready() + flag, peers.epoch);
    }
    fence_proxy_async_global();
}

} // namespace pg
