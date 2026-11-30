// SPDX-License-Identifier: Apache-2.0
// Four ranks, two BF16 butterfly hops. IPC carries payloads. Only naturally aligned scalar
// load/store signals in registered, shared host memory are polled concurrently by GPUs.
namespace {
struct alignas(128) ButterflySignal {
    Flag phase;
    Flag call;
};

__device__ __forceinline__ uint4 bfly_encode(uint4 v) {
    return make_uint4(bfly::encode(v.x), bfly::encode(v.y), bfly::encode(v.z), bfly::encode(v.w));
}

__device__ __forceinline__ uint4 bfly_decode(uint4 w) {
    return make_uint4(bfly::decode(w.x), bfly::decode(w.y), bfly::decode(w.z), bfly::decode(w.w));
}

// lo + hi per BF16 lane: exact widening, one FP32 addition, one round-to-nearest-even. A NaN sum
// is written as 0x7FFF, so the bits never depend on which NaN payload the hardware propagates.
// `lo` is the operand of the lower-ranked side; both partners of a hop evaluate the same
// expression, and FP32 addition is commutative for every non-NaN pair anyway.
__device__ __forceinline__ uint32_t bfly_add2(uint32_t lo, uint32_t hi) {
    const float x = __fadd_rn(__uint_as_float(lo << 16), __uint_as_float(hi << 16));
    const float y = __fadd_rn(__uint_as_float(lo & 0xFFFF0000u), __uint_as_float(hi & 0xFFFF0000u));
    const __nv_bfloat162 rounded = __floats2bfloat162_rn(x, y);
    uint32_t bits;
    memcpy(&bits, &rounded, sizeof(bits));
    if (isnan(x)) bits = (bits & 0xFFFF0000u) | 0x00007FFFu;
    if (isnan(y)) bits = (bits & 0x0000FFFFu) | 0x7FFF0000u;
    return bits;
}

// mine + peer with the lower-ranked side's operand first; `high` means this rank is the upper
// side of the hop, (rank & hop_bit) != 0. Selecting operands first keeps one add in the code.
__device__ __forceinline__ uint4 bfly_add_in_rank_order(uint4 mine, uint4 peer, bool high) {
    const uint4 lo = high ? peer : mine;
    const uint4 hi = high ? mine : peer;
    return make_uint4(bfly_add2(lo.x, hi.x), bfly_add2(lo.y, hi.y),
                      bfly_add2(lo.z, hi.z), bfly_add2(lo.w, hi.w));
}

// Ordinary stream dependencies join *all* CTAs of one stage before the next kernel.
// Only one CTA per GPU waits. No block waits for another block of the same grid.
__global__ void bfly_enter(Workspace* self, ButterflySignal* signals, int rank, Gen call_id) {
    if (atomicCAS_system(&self->bfly_active, 0u, 1u) != 0) asm volatile("trap;");
    __threadfence_system();
    if (self->bfly_epoch >= ~Gen(0) - 1) asm volatile("trap;");
    self->bfly_epoch += 2;  // two monotonically increasing phase tickets per execution
    publish(&signals[rank].call, call_id);
}

__global__ void bfly_depart(Workspace* self) {
    __threadfence_system();
    atomicExch_system(&self->bfly_active, 0u);
}

__global__ void bfly_rendezvous(Workspace* self, ButterflySignal* signals, int rank,
                                bool first, Gen call_id) {
    const Gen phase = self->bfly_epoch - first;
    if (threadIdx.x == 0) publish(&signals[rank].phase, phase);
    __syncthreads();
    const int peer = threadIdx.x;
    await(&signals[peer].phase, phase);
    if (first) {
        // Captures A and B can be replayed in different orders on different ranks.
        // All tag reads precede the second rendezvous, hence also the next tag write.
        Gen tag;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(tag) : "l"(&signals[peer].call.value) : "memory");
        if (tag != call_id) asm volatile("trap;");
    }
}

template<int STAGE, int THREADS>
__global__ void __launch_bounds__(THREADS)
bfly_packets(Workspace* self, Workspace* peer, int rank, int vecs,
             const uint4* input, uint4* output) {
    const unsigned bank = (self->bfly_epoch >> 1) & 1;
    for (int i = blockIdx.x * THREADS + threadIdx.x; i < vecs; i += bfly::grid_threads) {
        if constexpr (STAGE == 0) {
            __stcg(&peer->bfly_slot[0][bank][i], bfly_encode(input[i]));
        } else {
            // Every sender finished and fenced its stores before the preceding rendezvous.
            const uint4 wire = __ldcg(&self->bfly_slot[STAGE - 1][bank][i]);
            if (!bfly::full(wire.x, wire.y, wire.z, wire.w)) asm volatile("trap;");
            const uint4 mine = STAGE == 1 ? bfly_decode(bfly_encode(input[i])) : output[i];
            const uint4 sum = bfly_add_in_rank_order(mine, bfly_decode(wire), rank & STAGE);
            output[i] = sum;
            if constexpr (STAGE == 1) __stcg(&peer->bfly_slot[1][bank][i], bfly_encode(sum));
        }
    }
    if constexpr (STAGE != 2) __threadfence_system();
}

template<int THREADS>
cudaError_t bfly_launch(Workspace* self, Workspace* peer1, Workspace* peer2, int rank, int vecs,
                        const uint4* input, uint4* output, cudaStream_t stream,
                        ButterflySignal* signals, Gen call_id) {
    constexpr int blocks = bfly::grid_threads / THREADS;
    static_assert(blocks <= 108 && blocks * THREADS == 1024);
    bfly_enter<<<1, 1, 0, stream>>>(self, signals, rank, call_id);
    CHECK(cudaGetLastError());
    bfly_packets<0, THREADS><<<blocks, THREADS, 0, stream>>>(self, peer1, rank, vecs, input, output);
    CHECK(cudaGetLastError());
    bfly_rendezvous<<<1, ranks, 0, stream>>>(self, signals, rank, true, call_id);
    CHECK(cudaGetLastError());
    bfly_packets<1, THREADS><<<blocks, THREADS, 0, stream>>>(self, peer2, rank, vecs, input, output);
    CHECK(cudaGetLastError());
    bfly_rendezvous<<<1, ranks, 0, stream>>>(self, signals, rank, false, call_id);
    CHECK(cudaGetLastError());
    bfly_packets<2, THREADS><<<blocks, THREADS, 0, stream>>>(self, nullptr, rank, vecs, input, output);
    CHECK(cudaGetLastError());
    bfly_depart<<<1, 1, 0, stream>>>(self);
    return cudaGetLastError();
}

template<int THREADS>
cudaError_t bfly_describe(int* info) {
    int device;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaDeviceGetAttribute(&info[2], cudaDevAttrMultiProcessorCount, device));
    info[0] = bfly::grid_threads / THREADS;
    info[1] = INT_MAX;
    info[3] = info[4] = 0;
    for (auto kernel : {bfly_packets<0, THREADS>, bfly_packets<1, THREADS>, bfly_packets<2, THREADS>}) {
        cudaFuncAttributes attr{};
        int per_sm;
        CHECK(cudaFuncGetAttributes(&attr, kernel));
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, THREADS, 0));
        info[1] = std::min(info[1], per_sm);
        info[3] = std::max(info[3], static_cast<int>(attr.localSizeBytes));
        info[4] = std::max(info[4], attr.numRegs);
    }
    cudaFuncAttributes attr{};
    CHECK(cudaFuncGetAttributes(&attr, bfly_enter));
    CHECK(cudaFuncGetAttributes(&attr, bfly_rendezvous));
    return cudaFuncGetAttributes(&attr, bfly_depart);
}

struct ButterflyBinding {
    void* host = nullptr;
    ButterflySignal* signals = nullptr;
    cudaEvent_t eager_done = nullptr;
    int threads = 0;
    Gen issued = 0;
    bool eager_recorded = false;
    bool poisoned = false;
    std::unordered_map<Gen, Gen> capture_stream;
};

std::mutex bfly_mutex;
std::unordered_map<void*, ButterflyBinding> bfly_bindings;
}  // namespace

extern "C" int pcie_ar_butterfly_prepare(int threads, int* info, int count) {
    if (!info || count < 5) return cudaErrorInvalidValue;
    switch (threads) {
        case 64: return bfly_describe<64>(info);
        case 128: return bfly_describe<128>(info);
        case 256: return bfly_describe<256>(info);
        default: return cudaErrorInvalidValue;
    }
}

// The four processes map the same fresh, zeroed tmpfs page. Keep it mapped through pcie_free.
extern "C" int pcie_ar_butterfly_bind(void* self, int threads, void* page, size_t bytes) {
    if (!self || !page || bytes < ranks * sizeof(ButterflySignal) ||
        reinterpret_cast<uintptr_t>(page) % alignof(ButterflySignal)) return cudaErrorInvalidValue;
    int info[5];
    CHECK(static_cast<cudaError_t>(pcie_ar_butterfly_prepare(threads, info, 5)));
    if (info[1] < 1 || info[0] > info[2] || info[3]) return cudaErrorNotSupported;
    std::lock_guard<std::mutex> lock(bfly_mutex);
    if (bfly_bindings.count(self)) return cudaErrorInvalidValue;
    ButterflyBinding b;
    b.host = page;
    b.threads = threads;
    CHECK(cudaHostRegister(page, bytes, cudaHostRegisterMapped));
    auto status = cudaHostGetDevicePointer(&b.signals, page, 0);
    if (status == cudaSuccess) status = cudaEventCreateWithFlags(&b.eager_done, cudaEventDisableTiming);
    if (status != cudaSuccess) {
        cudaHostUnregister(page);
        return status;
    }
    bfly_bindings.emplace(self, std::move(b));
    return cudaSuccess;
}

static cudaError_t bfly_host_state_erase(void* ptr) {
    {
        std::lock_guard<std::mutex> lock(bfly_mutex);
        auto it = bfly_bindings.find(ptr);
        if (it == bfly_bindings.end()) return cudaSuccess;
        it->second.poisoned = true;
    }
    // Other workspaces may need to submit work while this device finishes its replays.
    CHECK(cudaDeviceSynchronize());
    std::lock_guard<std::mutex> lock(bfly_mutex);
    auto it = bfly_bindings.find(ptr);
    if (it == bfly_bindings.end()) return cudaSuccess;
    auto event_status = cudaEventDestroy(it->second.eager_done);
    auto map_status = cudaHostUnregister(it->second.host);
    bfly_bindings.erase(it);
    return map_status == cudaSuccess ? event_status : map_status;
}

extern "C" int pcie_ar_butterfly(void* const* pointers, int rank, int rows, const void* input,
                                 void* output, int threads, cudaStream_t stream) {
    if (pointers == nullptr || rank < 0 || rank >= ranks || rows < 1 || rows > bfly::max_rows ||
        input == nullptr || output == nullptr || (threads != 64 && threads != 128 && threads != 256) ||
        (reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) % 16)
        return cudaErrorInvalidValue;
    for (int p = 0; p < ranks; ++p)
        if (pointers[p] == nullptr) return cudaErrorInvalidValue;
    // Each thread reads its input packets before it writes the same output packets, so exact
    // aliasing is safe; a partial overlap would let one thread overwrite another's input.
    const uintptr_t bytes = static_cast<uintptr_t>(rows) * hidden * sizeof(BF);
    const uintptr_t in = reinterpret_cast<uintptr_t>(input);
    const uintptr_t out = reinterpret_cast<uintptr_t>(output);
    if (in != out && in < out + bytes && out < in + bytes) return cudaErrorInvalidValue;

    auto* self = static_cast<Workspace*>(pointers[rank]);
    auto* peer1 = static_cast<Workspace*>(pointers[rank ^ 1]);  // hop-1 partner
    auto* peer2 = static_cast<Workspace*>(pointers[rank ^ 2]);  // hop-2 partner

    std::lock_guard<std::mutex> lock(bfly_mutex);
    auto it = bfly_bindings.find(self);
    if (it == bfly_bindings.end()) return cudaErrorNotReady;
    auto& b = it->second;
    if (threads != b.threads || b.poisoned || b.issued >= (~Gen(0) >> 3)) return cudaErrorInvalidValue;
    cudaStreamCaptureStatus capture;
    Gen capture_id = 0;
    CHECK(cudaStreamGetCaptureInfo(stream, &capture, &capture_id));
    if (capture == cudaStreamCaptureStatusActive) {
        Gen stream_id;
        CHECK(cudaStreamGetId(stream, &stream_id));
        auto binding = b.capture_stream.emplace(capture_id, stream_id);
        if (binding.first->second != stream_id) return cudaErrorInvalidValue;
    } else if (capture == cudaStreamCaptureStatusNone) {
        if (b.eager_recorded) CHECK(cudaStreamWaitEvent(stream, b.eager_done));
    } else {
        return cudaErrorStreamCaptureInvalidated;
    }

    const Gen call_id = (++b.issued << 3) | (rows - 1);
    const int vecs = rows * bfly::row_vecs;
    const auto* source = static_cast<const uint4*>(input);
    auto* target = static_cast<uint4*>(output);
    auto launch = threads == 64 ? bfly_launch<64> : threads == 128 ? bfly_launch<128> : bfly_launch<256>;
    auto status = launch(self, peer1, peer2, rank, vecs, source, target, stream, b.signals, call_id);
    if (status == cudaSuccess && capture == cudaStreamCaptureStatusNone) {
        status = cudaEventRecord(b.eager_done, stream);
        b.eager_recorded = status == cudaSuccess;
    }
    b.poisoned = status != cudaSuccess;
    return status;
}

// Host-only layout facts (no CUDA call): {max rows, max CTAs, threads per launch, byte offset of
// bfly_slot, bytes of bfly_slot, byte offset of bfly_epoch, sizeof(Workspace)}.
extern "C" int pcie_ar_butterfly_layout(long long* out, int count) {
    if (out == nullptr || count < 7) return cudaErrorInvalidValue;
    out[0] = bfly::max_rows;
    out[1] = bfly::max_ctas;
    out[2] = bfly::grid_threads;
    out[3] = static_cast<long long>(offsetof(Workspace, bfly_slot));
    out[4] = static_cast<long long>(sizeof(Workspace::bfly_slot));
    out[5] = static_cast<long long>(offsetof(Workspace, bfly_epoch));
    out[6] = static_cast<long long>(sizeof(Workspace));
    return cudaSuccess;
}

// Capture state of `stream`: *status = cudaStreamCaptureStatus (0 none, 1 active, 2 invalidated)
// and *id = the capture sequence id (0 when not capturing). Retained for ABI compatibility.
extern "C" int pcie_stream_capture_id(cudaStream_t stream, int* status, unsigned long long* id) {
    if (status == nullptr || id == nullptr) return cudaErrorInvalidValue;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    unsigned long long sequence = 0;
    CHECK(cudaStreamGetCaptureInfo(stream, &capture, &sequence));
    *status = static_cast<int>(capture);
    *id = capture == cudaStreamCaptureStatusNone ? 0 : sequence;
    return cudaSuccess;
}
