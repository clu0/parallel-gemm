#pragma once

#include "ptx.cuh"

#include <algorithm>
#include <array>
#include <map>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>

namespace pg {

constexpr int LINES = 64;
constexpr int STRIDE = 4096 + 128;

__device__ __forceinline__ uint64_t ld_cg(const uint64_t *p) {
    uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__global__ void flush_kernel(int4 *buf, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        buf[i] = make_int4(i, 0, 0, 0);
}

__global__ void probe_kernel(const uint8_t *lines, int target, int64_t *out) {
    extern __shared__ uint8_t pad[];
    if (threadIdx.x != 0 || static_cast<int>(smid()) != target) return;
    uint64_t v = 0;
    for (int i = 0; i < LINES; ++i) {
        const int64_t t0 = clock64();
        v += ld_cg(reinterpret_cast<const uint64_t *>(lines + i * STRIDE + v));
        const int64_t t1 = clock64() + static_cast<int64_t>(v);
        if (out) out[i] = t1 - t0;
    }
    pad[0] = static_cast<uint8_t>(v);
}

std::array<uint64_t, 3> detect_dies() {
    const int nsm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    TORCH_CHECK(nsm <= 192);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto opts = at::TensorOptions().device(at::kCUDA, at::cuda::current_device());
    auto lines = at::zeros({LINES * STRIDE + 4096}, opts.dtype(at::kByte));
    const size_t flush_n = (256ull << 20) / sizeof(int4);
    auto fbuf = at::empty({static_cast<int64_t>(flush_n * 4)}, opts.dtype(at::kInt));
    auto out = at::zeros({nsm, LINES}, opts.dtype(at::kLong));
    const int smem = 150 * 1024;
    C10_CUDA_CHECK(cudaFuncSetAttribute(probe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    // Lines warmed by SM 0 take longer to read on the other die.
    for (int s = 0; s < nsm; ++s) {
        flush_kernel<<<nsm * 4, 512, 0, stream>>>(reinterpret_cast<int4 *>(fbuf.data_ptr<int>()), flush_n);
        probe_kernel<<<nsm, 32, smem, stream>>>(lines.data_ptr<uint8_t>(), 0, nullptr);
        probe_kernel<<<nsm, 32, smem, stream>>>(lines.data_ptr<uint8_t>(), s,
                                                out.data_ptr<int64_t>() + s * LINES);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto h = out.cpu();
    const int64_t *lat = h.data_ptr<int64_t>();
    std::vector<int64_t> ref(lat, lat + LINES);
    std::nth_element(ref.begin(), ref.begin() + LINES / 2, ref.end());
    const double thr = 1.5 * static_cast<double>(ref[LINES / 2]);
    std::array<uint64_t, 3> mask{};
    for (int s = 0; s < nsm; ++s) {
        int far = 0;
        for (int i = 0; i < LINES; ++i)
            far += lat[s * LINES + i] > thr;
        if (far > LINES / 4) mask[s / 64] |= 1ull << (s % 64);
    }
    return mask;
}

const std::array<uint64_t, 3> &die_mask(int device) {
    static thread_local std::map<int, std::array<uint64_t, 3>> masks;
    auto it = masks.find(device);
    if (it != masks.end()) return it->second;
    return masks.emplace(device, detect_dies()).first->second;
}

} // namespace pg
