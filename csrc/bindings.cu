#include <torch/csrc/utils/pybind.h>

#include "die_map.cuh"
#include "gemm.cuh"

namespace pg {

using Addresses = std::vector<uintptr_t>;
using Chunk = std::array<int, 3>;

void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char *message = nullptr;
        cuGetErrorString(status, &message);
        TORCH_CHECK(false, "CUDA driver error: ", message ? message : "unknown");
    }
}

CUtensorMap tensor_map(void *ptr, int rows, int cols, int box_rows) {
    CUtensorMap map;
    cuuint64_t dims[] = {unsigned(cols), unsigned(rows)};
    cuuint64_t strides[] = {2ull * cols};
    cuuint32_t box[] = {64, unsigned(box_rows)};
    cuuint32_t steps[] = {1, 1};
    check(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, steps,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return map;
}

void pull(uintptr_t stream_ptr, int rank, uint32_t epoch, int k, const Addresses &flags,
          const Addresses &inputs, const std::vector<Chunk> &chunks) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int size = flags.size();
    CUstreamBatchMemOpParams ops[2 * MaxRanks]{};
    int n = 0;
    for (int peer = 0; peer < size; ++peer) {
        if (peer == rank) continue;
        auto &w = ops[n++].writeValue;
        w.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        w.address = flags[peer] + rank * sizeof(int);
        w.value = epoch;
    }
    for (int peer = 0; peer < size; ++peer) {
        if (peer == rank) continue;
        auto &w = ops[n++].waitValue;
        w.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        w.address = flags[rank] + peer * sizeof(int);
        w.value = epoch;
        w.flags = CU_STREAM_WAIT_VALUE_GEQ;
    }
    check(cuStreamBatchMemOp(stream, n, ops, 0));
    int flag = size;
    for (auto [peer, row, rows] : chunks) {
        size_t stride = 2ull * k;
        auto dst = reinterpret_cast<void *>(inputs[rank] + row * stride);
        auto src = reinterpret_cast<void *>(inputs[peer] + row * stride);
        C10_CUDA_CHECK(cudaMemcpyAsync(dst, src, rows * stride, cudaMemcpyDeviceToDevice, stream));
        check(cuStreamWriteValue32(stream, flags[rank] + flag++ * sizeof(int), epoch,
                                   CU_STREAM_WRITE_VALUE_DEFAULT));
    }
}

template <Op op, int TM> void launch(const Params &p) {
    auto kernel = gemm<op, TM>;
    auto stream = at::cuda::getCurrentCUDAStream();
    int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    constexpr int bytes = sizeof(Shared<TM>);
    static_assert(bytes >= Workers * Buffers * (BoxBytes + sizeof(uint64_t)));
    static thread_local int device = -1;
    if (device != stream.device_index()) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {2, 1, 1};
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(2);
        config.blockDim = dim3(256);
        config.dynamicSmemBytes = bytes;
        config.attrs = &attr;
        config.numAttrs = 1;
        int clusters;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&clusters, kernel, &config));
        TORCH_CHECK(sms % 2 == 0 && sms <= 2 * clusters && sms > p.comm_sms,
                    "All two-SM clusters must fit on the GPU");
        device = stream.device_index();
    }
    kernel<<<sms, 256, bytes, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <Op op>
void run(int rank, const Addresses &flags, uintptr_t multicast_flags, const at::Tensor &tiles,
         const std::array<int, 4> &offsets, const at::Tensor &counters, const at::Tensor &partials, int tm,
         int comm_sms, int spread, uint32_t epoch, const at::Tensor &x, const at::Tensor &w,
         const Addresses &outputs, uintptr_t multicast_input) {
    const int m = x.size(0), n = w.size(0), k = x.size(1), size = flags.size();
    Params p{};
    std::copy_n(die_mask(x.get_device()).begin(), 3, p.die_mask);
    p.tiles = reinterpret_cast<const Tile *>(tiles.data_ptr<int>());
    std::copy_n(offsets.begin(), 4, p.offsets);
    p.counters = reinterpret_cast<Counters *>(counters.data_ptr<int>());
    p.split_ready = counters.data_ptr<int>() + 4;
    p.partials = partials.data_ptr<float>();
    p.comm_sms = comm_sms;
    p.spread = spread;
    p.peers = {rank, size, m / size, k, epoch};
    for (int q = 0; q < size; ++q)
        p.peers.flags[q] = reinterpret_cast<int *>(flags[q]);
    p.peers.input = static_cast<uint8_t *>(x.data_ptr());
    p.peers.multicast_input = reinterpret_cast<uint8_t *>(multicast_input);
    p.peers.multicast_flags = reinterpret_cast<int *>(multicast_flags);
    p.a = tensor_map(x.data_ptr(), m, k, 128);
    p.b = tensor_map(w.data_ptr(), n, k, 128);
    bool cache_weights = op != Op::ReduceScatter && (n <= 4096 || x.nbytes() >= (256ull << 20));
    p.policy_a = cache_weights ? L2_EVICT_FIRST : L2_EVICT_NORMAL;
    p.policy_b = cache_weights ? L2_EVICT_LAST : L2_EVICT_NORMAL;
    const int owners = op == Op::ReduceScatter ? size : 1;
    for (int q = 0; q < owners; ++q)
        p.out[q] = tensor_map(reinterpret_cast<void *>(outputs[q]), m / owners, n, 32);
    if (tm == 2)
        launch<op, 2>(p);
    else
        launch<op, 1>(p);
}

} // namespace pg

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm_rs", &pg::run<pg::Op::ReduceScatter>);
    m.def("multicast", &pg::run<pg::Op::Multicast>);
    m.def("copy_engine", &pg::run<pg::Op::CopyEngine>);
    m.def("pull", &pg::pull);
}
