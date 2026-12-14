#pragma once

#include "collectives.cuh"

namespace pg {

constexpr int BM = 256, BN = 256, BK = 64;
constexpr int QueueDepth = 16;
constexpr int OperandBytes = 128 * BK * 2;
constexpr int StoreBytes = 32 * 64 * 2;

struct Tile {
    int row, col, flag;
    int begin, end;
    int split, part, parts;

    __device__ bool contributor() const { return part + 1 < parts; }
};

struct Counters {
    unsigned head[3], done;
};

struct Params {
    CUtensorMap a, b, out[MaxRanks];
    Peers peers;
    uint64_t die_mask[3];
    uint64_t policy_a, policy_b;
    int comm_sms, spread;
    const Tile *tiles;
    int offsets[4];
    Counters *counters;
    int *split_ready;
    float *partials;
};

template <int TM> struct Shared {
    static constexpr int Accumulators = 2 / TM;
    static constexpr int Stages = TM == 1 ? 6 : 4;
    uint8_t a[Stages][TM][OperandBytes];
    uint8_t b[Stages][OperandBytes];
    uint8_t store[4][2][StoreBytes];
    uint64_t full[Stages], empty[Stages], ready[2], free[2];
    uint64_t published[QueueDepth];
    int slots[QueueDepth];
    uint32_t tmem;

    __device__ void init() {
        for (int s = 0; s < Stages; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], 1);
        }
        for (int s = 0; s < 2; ++s) {
            mbar_init(&ready[s], 1);
            mbar_init(&free[s], 8);
        }
        for (auto &bar : published)
            mbar_init(&bar, 1);
        fence_barrier_init();
    }

    __device__ void publish(int i, int task) {
        int s = i % QueueDepth;
        slots[s] = task;
        mbar_arrive(&published[s]);
        uint32_t bar = mapa_shared(smem_u32(&published[s]), 1);
        uint32_t dst = mapa_shared(smem_u32(&slots[s]), 1);
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], 4;" ::"r"(bar)
                     : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.s32 [%0], %1, [%2];" ::"r"(dst),
                     "r"(task), "r"(bar)
                     : "memory");
    }

    __device__ int read(int i) {
        mbar_wait(&published[i % QueueDepth], (i / QueueDepth) & 1);
        return *reinterpret_cast<volatile int *>(&slots[i % QueueDepth]);
    }
};

__device__ inline int claim(const Params &p, int die, int &queue) {
    // Drain the local die, steal whole tiles, then share the split-K tail.
    for (; queue < 3; ++queue) {
        int q = queue == 2 ? 2 : die ^ queue;
        int i = p.offsets[q] + atomicAdd(p.counters->head + q, 1u);
        if (i < p.offsets[q + 1]) return i;
    }
    return -1;
}

template <Op op, int TM> __device__ inline void produce(const Params &p, Shared<TM> &s, int cta) {
    uint32_t sm = smid();
    int die = (p.die_mask[sm / 64] >> (sm % 64)) & 1;
    int queue = 0, stage = 0, phase = 0, last_flag = -1;
    int task = cta == 0 ? claim(p, die, queue) : -1;
    for (int i = 0;; ++i) {
        if (cta == 0)
            s.publish(i, task);
        else
            task = s.read(i);
        if (task < 0) break;
        const Tile tile = p.tiles[task];

        if constexpr (op != Op::ReduceScatter) {
            if (tile.flag >= 0 && tile.flag != last_flag) {
                wait_input<op, TM>(p.peers, tile.flag);
                last_flag = tile.flag;
            }
        }
        for (int kb = tile.begin; kb < tile.end; ++kb) {
            if (cta == 0 && kb == max(tile.begin, tile.end - 8)) task = claim(p, die, queue);
            mbar_wait(&s.empty[stage], phase ^ 1);
            if (cta == 0) mbar_arrive_expect_tx(&s.full[stage], 2 * (TM + 1) * OperandBytes);
#pragma unroll
            for (int t = 0; t < TM; ++t)
                tma_load_2d_cg2_hint(s.a[stage][t], &p.a, &s.full[stage], 0, kb * BK,
                                     tile.row + t * BM + cta * 128, p.policy_a);
            tma_load_2d_cg2_hint(s.b[stage], &p.b, &s.full[stage], 0, kb * BK, tile.col + cta * 128,
                                 p.policy_b);
            if (++stage == s.Stages) {
                stage = 0;
                phase ^= 1;
            }
        }
    }
}

template <int TM> __device__ inline void compute(const Params &p, Shared<TM> &s) {
    constexpr uint32_t descriptor =
        (1u << 4) | (1u << 7) | (1u << 10) | ((BN >> 3) << 17) | ((BM >> 4) << 24);
    int stage = 0, phase = 0;
    for (int i = 0;; ++i) {
        int task = s.read(i);
        if (task < 0) break;
        const Tile tile = p.tiles[task];
        int buf = i % s.Accumulators;
        int parity = ((i / s.Accumulators) & 1) ^ 1;
        mbar_wait(&s.free[buf], parity);
        tc_fence_after();

        auto mma = [&](int st, int t, int kb) {
            uint32_t a = smem_u32(s.a[st][t]), b = smem_u32(s.b[st]);
#pragma unroll
            for (int k = 0; k < BK; k += 16)
                mma_bf16_ss_cg2(s.tmem + (buf + t) * BN, smem_desc(a + 2 * k), smem_desc(b + 2 * k),
                                descriptor, kb != tile.begin || k != 0);
        };

        // The second 256-row accumulator may still be draining while the first starts.
        bool second_ready = false;
        int pending = 0;
        auto flush = [&](int next) {
            for (; pending; --pending) {
                int st = (stage + s.Stages - pending) % s.Stages;
                mma(st, 1, next - pending);
                mma_commit_cg2(&s.empty[st], 3);
            }
        };
        for (int kb = tile.begin; kb < tile.end; ++kb) {
            mbar_wait(&s.full[stage], phase);
            tc_fence_after();
            mma(stage, 0, kb);
            if constexpr (TM == 2) {
                if (!second_ready) {
                    if (pending == s.Stages - 1 || kb + 1 == tile.end) {
                        mbar_wait(&s.free[1], parity);
                        second_ready = true;
                    } else {
                        second_ready = mbar_test(&s.free[1], parity);
                    }
                    if (second_ready) {
                        tc_fence_after();
                        flush(kb);
                    }
                }
                if (second_ready)
                    mma(stage, 1, kb);
                else
                    ++pending;
            }
            if (TM == 1 || second_ready) mma_commit_cg2(&s.empty[stage], 3);
            if (++stage == s.Stages) {
                stage = 0;
                phase ^= 1;
            }
        }
        mma_commit_cg2(&s.ready[buf], 3);
    }
}

template <int TM>
__device__ inline void reduce_partial(const Params &p, Tile tile, int chunk, float (&v)[64]) {
    const int slot = tile.split * (tile.parts - 1);
    auto partial = [&](int part, int i) {
        return p.partials + (slot + part) * TM * BM * BN + chunk * 32 * 64 + (i * 32 + lane_id()) * 4;
    };
    if (tile.contributor()) {
#pragma unroll
        for (int i = 0; i < 16; ++i)
            *reinterpret_cast<float4 *>(partial(tile.part, i)) =
                make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
    } else {
        for (int part = 0; part < tile.parts - 1; ++part) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float4 x = *reinterpret_cast<const float4 *>(partial(part, i));
                v[4 * i] += x.x;
                v[4 * i + 1] += x.y;
                v[4 * i + 2] += x.z;
                v[4 * i + 3] += x.w;
            }
        }
    }
}

template <Op op, int TM> __device__ inline void epilogue(const Params &p, Shared<TM> &s, int cta) {
    const int warp = warp_id() - 4, lane = lane_id();
    unsigned arrived = 0;
    for (int i = 0;; ++i) {
        int task = s.read(i);
        if (task < 0) break;
        const Tile tile = p.tiles[task];
        const int buf = i % s.Accumulators;
        mbar_wait(&s.ready[buf], (i / s.Accumulators) & 1);
        tc_fence_after();
        int64_t start = clock64();
        int gap = 0;
        if constexpr (TM == 1) {
            if (p.spread && s.read(i + 1) >= 0) gap = (tile.end - tile.begin) * 512 * p.spread / 400;
        }
        const bool owner = tile.parts > 1 && !tile.contributor();
        if (owner) {
            while (ld_acquire_gpu(p.split_ready + tile.split) < 8 * (tile.parts - 1))
                __nanosleep(128);
        }

        // Drain a full half-tile before storing it when both TMEM buffers are occupied.
        constexpr int Batch = TM == 2 ? 4 : 1;
#pragma unroll 1
        for (int first = 0; first < TM * 4; first += Batch) {
            const int t = first / 4;
            const int row = tile.row + t * BM + cta * 128 + warp * 32;
            const uint32_t base = s.tmem + (buf + t) * BN + (uint32_t(warp * 32) << 16);
            if (gap && first) {
                while (int64_t(clock64()) < start + first * gap)
                    __nanosleep(64);
            }
            uint32_t packed[Batch][32];
#pragma unroll
            for (int j = 0; j < Batch; ++j) {
                const int col = (first + j) % 4;
                float v[64];
                tmem_load32(base + col * 64, v);
                tmem_load32(base + col * 64 + 32, v + 32);
                tmem_ld_wait();
                if (col == 3) {
                    tc_fence_before();
                    __syncwarp();
                    if (lane == 0) mbar_arrive_peer(&s.free[buf + t], 0);
                }
                if (tile.parts > 1) reduce_partial<TM>(p, tile, ((t * 2 + cta) * 4 + warp) * 4 + col, v);
#pragma unroll
                for (int c = 0; c < 32; ++c)
                    packed[j][c] = pack_bf16x2(v[2 * c], v[2 * c + 1]);
            }
            if (tile.contributor()) continue;
#pragma unroll
            for (int j = 0; j < Batch; ++j) {
                auto *dst = s.store[warp][(first + j) & 1];
                if (lane == 0) tma_store_wait_read<1>();
                __syncwarp();
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int offset = lane * 128 + ((c ^ (lane & 7)) << 4);
                    auto *v = &packed[j][4 * c];
                    *reinterpret_cast<uint4 *>(dst + offset) = make_uint4(v[0], v[1], v[2], v[3]);
                }
                fence_proxy_async_smem();
                __syncwarp();
                if (lane == 0) {
                    const int col = tile.col + (first + j) % 4 * 64;
                    if constexpr (op == Op::ReduceScatter) {
                        scatter(p.peers, p.out, dst, row, col, arrived);
                    } else {
                        tma_store_2d_hint(&p.out[0], dst, col, row, p.policy_a);
                    }
                    tma_store_commit();
                }
            }
        }
        if (tile.parts > 1) {
            __syncwarp();
            if (lane == 0) {
                int *flag = p.split_ready + tile.split;
                if (tile.contributor())
                    red_add_release_gpu(flag, 1);
                else if (atomicAdd(flag, 1) == 8 * tile.parts - 1)
                    *flag = 0;
            }
        }
    }
    if (lane == 0) {
        tma_store_wait_all<0>();
        if constexpr (op == Op::ReduceScatter) fence_proxy_async_global();
    }
}

template <Op op, int TM>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1) gemm(const __grid_constant__ Params p) {
    extern __shared__ __align__(1024) uint8_t storage[];
    if constexpr (op == Op::Multicast) {
        if (blockIdx.x < p.comm_sms) {
            multicast(p.peers, storage, p.comm_sms, p.policy_a);
            return;
        }
    }

    auto &s = *reinterpret_cast<Shared<TM> *>(storage);
    const int warp = warp_id(), cta = cluster_ctarank();
    if (threadIdx.x == 0) {
        s.init();
        tma_prefetch_desc(&p.a);
        tma_prefetch_desc(&p.b);
        if constexpr (op != Op::ReduceScatter) tma_prefetch_desc(&p.out[0]);
    }
    if (warp == 2) tmem_alloc_cg2<512>(&s.tmem);
    tc_fence_before();
    __syncthreads();
    cluster_sync();
    tc_fence_after();

    if (warp == 0) {
        if (elect_one()) produce<op>(p, s, cta);
    } else if (warp == 1) {
        if (cta == 0 && elect_one()) compute(p, s);
    } else if (warp == 3) {
        if constexpr (op == Op::ReduceScatter) {
            if (blockIdx.x == 0 && lane_id() == 0) p.peers.arrive();
        }
    } else if (warp >= 4) {
        epilogue<op>(p, s, cta);
    }

    tc_fence_before();
    __syncthreads();
    cluster_sync();
    if (warp == 2) {
        tc_fence_after();
        tmem_dealloc_cg2<512>(s.tmem);
    }
    if (threadIdx.x == 0) {
        unsigned done;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(done)
                     : "l"(&p.counters->done)
                     : "memory");
        if (done + 1 == gridDim.x - p.comm_sms) {
            *p.counters = {};
            if constexpr (op == Op::ReduceScatter) finish_scatter(p.peers);
        }
    }
}

} // namespace pg
