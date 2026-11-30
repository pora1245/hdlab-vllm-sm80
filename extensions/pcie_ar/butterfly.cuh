// SPDX-License-Identifier: Apache-2.0
// 2-hop sentinel butterfly AllReduce: BF16 [M, 5120], TP4, 1 <= M <= bfly::max_rows.
//
// Hop 1 exchanges the whole tensor with rank ^ 1, hop 2 exchanges the pair sum with rank ^ 2.
// Every rank writes to exactly one peer per hop (concurrent SM stores to several peers collapse
// PCIe P2P throughput), sends 2N bytes in total and pays two link latencies instead of the six of
// a ring. Packets carry their own arrival marker (bfly_codec.h), so the data path has no fence
// and no flag store.
//
// Result, bit-identical on all four ranks (x_r is rank r's input, R as in bfly_codec.h):
//     out = RN(P01 + P23),   P01 = RN(R(x0) + R(x1)),   P23 = RN(R(x2) + R(x3))
// with FP32 additions, RN = round-to-nearest-even to BF16, and any NaN sum stored as 0x7FFF.
//
// Contract. pcie_ar.py enforces 1-3; nothing outside this file touches the region in 4.
//   1. Every rank issues the same sequence of butterfly calls on its workspace.
//   2. On each rank the calls on one workspace are separate kernels in stream order: one stream,
//      or a recorded event that the next stream waits on.
//   3. All calls on a workspace use one CTA geometry (16x64, 8x128 or 4x256: 1024 threads).
//   4. Only these kernels access Workspace::bfly_slot and Workspace::bfly_arrivals.

namespace {

constexpr unsigned long long bfly_timeout_ns = 5000000000ULL;  // the watchdog of await()

__device__ __forceinline__ unsigned long long bfly_clock() {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

// Every access to a slot is a 4 x 32-bit strong system-scope operation, so the remote stores, the
// polls and the clears are morally strong and uniform in size (no mixed-size races).
__device__ __forceinline__ uint4 bfly_load(const uint4* address) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ void bfly_store(uint4* address, uint4 v) {
    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};"
                 :: "l"(address), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ unsigned bfly_load_counter(const unsigned* address) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ uint4 bfly_encode(uint4 v) {
    return make_uint4(bfly::encode(v.x), bfly::encode(v.y), bfly::encode(v.z), bfly::encode(v.w));
}

__device__ __forceinline__ uint4 bfly_decode(uint4 w) {
    return make_uint4(bfly::decode(w.x), bfly::decode(w.y), bfly::decode(w.z), bfly::decode(w.w));
}

// Spin until no lane of the packet reads 0x0000, then return it (still in wire form).
__device__ __forceinline__ uint4 bfly_poll(const uint4* address) {
    uint4 v = bfly_load(address);
    if (bfly::full(v.x, v.y, v.z, v.w)) return v;
    const unsigned long long started = bfly_clock();
    for (;;) {
        v = bfly_load(address);
        if (bfly::full(v.x, v.y, v.z, v.w)) return v;
        if (bfly_clock() - started > bfly_timeout_ns) asm volatile("trap;");
    }
}

// lo + hi per BF16 lane: exact widening, one FP32 addition, one round-to-nearest-even. A NaN sum
// is written as 0x7FFF, so the bits never depend on which NaN payload the hardware propagates.
// `lo` is the operand of the lower-ranked side; both partners of a hop evaluate the same
// expression, and FP32 addition is commutative for every non-NaN pair anyway.
__device__ __forceinline__ uint32_t bfly_add2(uint32_t lo, uint32_t hi) {
    const float x = __fadd_rn(__uint_as_float(lo << 16), __uint_as_float(hi << 16));
    const float y = __fadd_rn(__uint_as_float(lo & 0xFFFF0000u), __uint_as_float(hi & 0xFFFF0000u));
    const __nv_bfloat162 rounded = __floats2bfloat162_rn(x, y);
    uint32_t bits = *reinterpret_cast<const uint32_t*>(&rounded);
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

// Phase separation: no CTA of this rank starts hop 2 before every CTA has received all of hop 1,
// so this rank's hop-1 stores have drained before its hop-2 stores begin. Timing only -- each
// packet stays with one thread through both hops, so no data crosses CTAs here.
// The counter is monotonic: the call of generation g completes it at g * gridDim.x (mod 2^32).
__device__ __forceinline__ void bfly_grid_barrier(unsigned* arrivals, unsigned target) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned now = atomicAdd(arrivals, 1u) + 1u;
        if (static_cast<int>(now - target) < 0) {
            const unsigned long long started = bfly_clock();
            while (static_cast<int>(bfly_load_counter(arrivals) - target) < 0) {
                if (bfly_clock() - started > bfly_timeout_ns) asm volatile("trap;");
            }
        }
    }
    __syncthreads();
}

// Slot S[h][b] of rank q is written only by rank q ^ (h + 1) and cleared only by q, in calls of
// parity b. Reuse is safe without any fence: q clears S[h][b] during call g; call g + 1 of q then
// sends hop h + 1 to that same partner, and the partner cannot finish call g + 1 -- let alone
// start call g + 2, the next writer of S[h][b] -- before receiving it. Kernel boundaries on both
// ranks order the clear, the send, the receipt and the next write.
template <int THREADS>
__global__ void __launch_bounds__(THREADS)
bfly_all_reduce_kernel(Workspace* self, Workspace* peer1, Workspace* peer2, int rank, int vecs,
                       const uint4* input, uint4* output) {
    constexpr unsigned ctas = bfly::grid_threads / THREADS;
    constexpr int per_thread = bfly::vecs_per_thread;
    if (gridDim.x != ctas) asm volatile("trap;");  // the host launches exactly `ctas` CTAs
    const int tid = blockIdx.x * THREADS + threadIdx.x;

    // Generation of this call. Before this CTA arrives, the counter holds (g - 1) * ctas plus at
    // most ctas - 1 arrivals of this call, so every thread computes the same g. 2^32 / ctas is
    // even, so the parity keeps alternating when the counter wraps.
    const unsigned generation = bfly_load_counter(&self->bfly_arrivals) / ctas + 1u;
    const int parity = static_cast<int>(generation & 1u);
    uint4* const send1 = peer1->bfly_slot[0][parity];
    uint4* const recv1 = self->bfly_slot[0][parity];
    uint4* const send2 = peer2->bfly_slot[1][parity];
    uint4* const recv2 = self->bfly_slot[1][parity];
    const uint4 empty = make_uint4(0u, 0u, 0u, 0u);

    uint4 acc[per_thread];
    #pragma unroll
    for (int k = 0; k < per_thread; ++k) {
        const int i = tid + k * bfly::grid_threads;
        if (i < vecs) acc[k] = input[i];
    }
    // Hop 1 send. Keep R(x), the value the partner decodes, so both sides add identical bits.
    #pragma unroll
    for (int k = 0; k < per_thread; ++k) {
        const int i = tid + k * bfly::grid_threads;
        if (i < vecs) {
            const uint4 wire = bfly_encode(acc[k]);
            bfly_store(send1 + i, wire);
            acc[k] = bfly_decode(wire);
        }
    }
    // Hop 1 receive: consume, clear for the next call of this parity, add in rank order.
    const bool high1 = (rank & 1) != 0;
    #pragma unroll
    for (int k = 0; k < per_thread; ++k) {
        const int i = tid + k * bfly::grid_threads;
        if (i < vecs) {
            const uint4 peer = bfly_decode(bfly_poll(recv1 + i));
            bfly_store(recv1 + i, empty);
            acc[k] = bfly_add_in_rank_order(acc[k], peer, high1);
        }
    }

    bfly_grid_barrier(&self->bfly_arrivals, generation * ctas);

    // Hop 2 send: the pair sum, again keeping exactly what the partner will decode.
    #pragma unroll
    for (int k = 0; k < per_thread; ++k) {
        const int i = tid + k * bfly::grid_threads;
        if (i < vecs) {
            const uint4 wire = bfly_encode(acc[k]);
            bfly_store(send2 + i, wire);
            acc[k] = bfly_decode(wire);
        }
    }
    const bool high2 = (rank & 2) != 0;
    #pragma unroll
    for (int k = 0; k < per_thread; ++k) {
        const int i = tid + k * bfly::grid_threads;
        if (i < vecs) {
            const uint4 peer = bfly_decode(bfly_poll(recv2 + i));
            bfly_store(recv2 + i, empty);
            output[i] = bfly_add_in_rank_order(acc[k], peer, high2);
        }
    }
}

template <int THREADS>
cudaError_t bfly_launch(Workspace* self, Workspace* peer1, Workspace* peer2, int rank, int vecs,
                        const uint4* input, uint4* output, cudaStream_t stream) {
    bfly_all_reduce_kernel<THREADS><<<bfly::grid_threads / THREADS, THREADS, 0, stream>>>(
        self, peer1, peer2, rank, vecs, input, output);
    return cudaGetLastError();
}

template <int THREADS>
cudaError_t bfly_describe(int* info) {
    cudaFuncAttributes attributes{};
    CHECK(cudaFuncGetAttributes(&attributes, bfly_all_reduce_kernel<THREADS>));
    int per_sm = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, bfly_all_reduce_kernel<THREADS>,
                                                        THREADS, 0));
    int device = 0;
    int sms = 0;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    info[0] = bfly::grid_threads / THREADS;  // CTAs per launch
    info[1] = per_sm;                        // co-resident CTAs per SM
    info[2] = sms;
    info[3] = static_cast<int>(attributes.localSizeBytes);
    info[4] = attributes.numRegs;
    return cudaSuccess;
}

bool bfly_valid_threads(int threads) { return threads == 64 || threads == 128 || threads == 256; }

std::mutex& bfly_host_mutex() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<Workspace*, int>& bfly_host_geometry() {
    static std::unordered_map<Workspace*, int> geometry;
    return geometry;
}

// Contract 3: the generation is counted in units of the grid size, so a workspace keeps the
// geometry of its first call for its whole life.
bool bfly_bind_geometry(Workspace* self, int threads) {
    std::lock_guard<std::mutex> lock(bfly_host_mutex());
    const auto entry = bfly_host_geometry().emplace(self, threads);
    return entry.second || entry.first->second == threads;
}

}  // namespace

static void bfly_host_state_erase(void* ptr) {
    if (ptr == nullptr) return;
    std::lock_guard<std::mutex> lock(bfly_host_mutex());
    bfly_host_geometry().erase(static_cast<Workspace*>(ptr));
}

// Out-of-place or exactly in-place AllReduce of `rows` x 5120 BF16 (16 B aligned, contiguous).
// `threads` selects the geometry: 64 (16 CTAs), 128 (8 CTAs) or 256 (4 CTAs).
extern "C" int pcie_ar_butterfly(void* const* pointers, int rank, int rows, const void* input,
                                 void* output, int threads, cudaStream_t stream) {
    if (pointers == nullptr || rank < 0 || rank >= ranks || rows < 1 || rows > bfly::max_rows ||
        input == nullptr || output == nullptr || !bfly_valid_threads(threads) ||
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
    if (!bfly_bind_geometry(self, threads)) return cudaErrorInvalidValue;
    const int vecs = rows * bfly::row_vecs;
    const auto* source = static_cast<const uint4*>(input);
    auto* target = static_cast<uint4*>(output);
    switch (threads) {
        case 64: return bfly_launch<64>(self, peer1, peer2, rank, vecs, source, target, stream);
        case 128: return bfly_launch<128>(self, peer1, peer2, rank, vecs, source, target, stream);
        default: return bfly_launch<256>(self, peer1, peer2, rank, vecs, source, target, stream);
    }
}

// Residency facts for one geometry on the current device; also loads the kernel, so call it
// before any graph capture. info[5] = {CTAs per launch, co-resident CTAs per SM, SMs,
// local-memory bytes per thread, registers per thread}. Every CTA of a launch is co-resident on
// an otherwise idle device iff info[1] * info[2] >= info[0].
extern "C" int pcie_ar_butterfly_prepare(int threads, int* info, int count) {
    if (info == nullptr || count < 5 || !bfly_valid_threads(threads)) return cudaErrorInvalidValue;
    switch (threads) {
        case 64: return bfly_describe<64>(info);
        case 128: return bfly_describe<128>(info);
        default: return bfly_describe<256>(info);
    }
}

// Host-only layout facts (no CUDA call): {max rows, max CTAs, threads per launch, byte offset of
// bfly_slot, bytes of bfly_slot, byte offset of bfly_arrivals, sizeof(Workspace)}.
extern "C" int pcie_ar_butterfly_layout(long long* out, int count) {
    if (out == nullptr || count < 7) return cudaErrorInvalidValue;
    out[0] = bfly::max_rows;
    out[1] = bfly::max_ctas;
    out[2] = bfly::grid_threads;
    out[3] = static_cast<long long>(offsetof(Workspace, bfly_slot));
    out[4] = static_cast<long long>(sizeof(Workspace::bfly_slot));
    out[5] = static_cast<long long>(offsetof(Workspace, bfly_arrivals));
    out[6] = static_cast<long long>(sizeof(Workspace));
    return cudaSuccess;
}

// Capture state of `stream`: *status = cudaStreamCaptureStatus (0 none, 1 active, 2 invalidated)
// and *id = the capture sequence id (0 when not capturing). Lets the wrapper order calls that
// change streams inside one capture without touching events of another capture.
extern "C" int pcie_stream_capture_id(cudaStream_t stream, int* status, unsigned long long* id) {
    if (status == nullptr || id == nullptr) return cudaErrorInvalidValue;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    unsigned long long sequence = 0;
    CHECK(cudaStreamGetCaptureInfo(stream, &capture, &sequence));
    *status = static_cast<int>(capture);
    *id = capture == cudaStreamCaptureStatusNone ? 0 : sequence;
    return cudaSuccess;
}
