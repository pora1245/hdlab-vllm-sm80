// SPDX-License-Identifier: Apache-2.0
// One workspace per rank. A final peer barrier protects every reused buffer,
// so the first scatter does not depend on a separate generation kernel.
enum GapMode { gap_serial, gap_streams, gap_pull, gap_graph, gap_batch };
enum GapPhase { scatter_ready, gather_ready, collective_done };

template<GapPhase phase>
__global__ void gap_exchange(Peers peers, int rank) {
    const int peer = threadIdx.x;
    auto* self = peers.ptr[rank];
    const Gen epoch = self->v2_generation + 1;
    Flag* remote = phase == scatter_ready ? peers.ptr[peer]->v2_scattered
                 : phase == gather_ready ? peers.ptr[peer]->v2_gathered
                 : peers.ptr[peer]->v2_done;
    Flag* local = phase == scatter_ready ? self->v2_scattered
                : phase == gather_ready ? self->v2_gathered : self->v2_done;
    if (peer != rank) {
        publish(&remote[rank], epoch);
        await(&local[peer], epoch);
    }
    if constexpr (phase == collective_done) {
        __syncthreads();
        if (peer == rank) self->v2_generation = epoch;
    }
}

__global__ void gap_pull_shard(Peers peers, BF* out, int first, int vectors) {
    const int vector = blockIdx.x * blockDim.x + threadIdx.x;
    if (vector >= vectors) return;
    const int i = first + vector * 8;
    uint4 inputs[ranks];
    #pragma unroll
    for (int peer = 0; peer < ranks; ++peer)
        inputs[peer] = __ldcg(reinterpret_cast<const uint4*>(peers.ptr[peer]->input + i));
    uint4 packed;
    auto* result = reinterpret_cast<BF*>(&packed);
    #pragma unroll
    for (int lane = 0; lane < 8; ++lane) {
        const float a = __bfloat162float(reinterpret_cast<const BF*>(&inputs[0])[lane]);
        const float b = __bfloat162float(reinterpret_cast<const BF*>(&inputs[1])[lane]);
        const float c = __bfloat162float(reinterpret_cast<const BF*>(&inputs[2])[lane]);
        const float d = __bfloat162float(reinterpret_cast<const BF*>(&inputs[3])[lane]);
        result[lane] = __float2bfloat16_rn((a + b) + (c + d));
    }
    reinterpret_cast<uint4*>(out)[i / 8] = packed;
}

__global__ void gap_pull_output(Peers peers, BF* out, int piece) {
    const int peer = blockIdx.y;
    const int vector = blockIdx.x * blockDim.x + threadIdx.x;
    if (vector >= piece / 8) return;
    const int index = peer * (piece / 8) + vector;
    reinterpret_cast<uint4*>(out)[index] =
        __ldcg(reinterpret_cast<const uint4*>(peers.ptr[peer]->result) + index);
}

static cudaError_t gap_copy_group(void* const* dst, const void* const* src, size_t bytes,
                                  GapMode mode, cudaStream_t root, cudaStream_t* streams,
                                  cudaEvent_t* events) {
    constexpr int copies = ranks - 1;
    if (mode == gap_batch) {
        size_t sizes[copies] = {bytes, bytes, bytes};
        cudaMemcpyAttributes attributes{};
        attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        size_t first = 0;
        return cudaMemcpyBatchAsync(dst, src, sizes, copies, &attributes, &first, 1, root);
    }
    if (mode == gap_graph) {
        cudaStreamCaptureStatus capture_status;
        cudaGraph_t graph;
        const cudaGraphNode_t* deps;
        const cudaGraphEdgeData* edges;
        size_t num_deps;
        CHECK(cudaStreamGetCaptureInfo(root, &capture_status, nullptr, &graph, &deps, &edges, &num_deps));
        if (capture_status == cudaStreamCaptureStatusActive) {
            // Each node shares the same predecessor set. The next root node
            // depends on all three copies, without capturing event nodes.
            for (size_t i = 0; i < num_deps; ++i)
                if (edges && edges[i].type != cudaGraphDependencyTypeDefault)
                    return cudaErrorNotSupported;
            std::vector<cudaGraphNode_t> predecessors;
            if (num_deps) predecessors.assign(deps, deps + num_deps);
            cudaGraphNode_t frontier[copies];
            for (int i = 0; i < copies; ++i)
                CHECK(cudaGraphAddMemcpyNode1D(&frontier[i], graph, predecessors.data(),
                                               num_deps, dst[i], src[i], bytes,
                                               cudaMemcpyDeviceToDevice));
            return cudaStreamUpdateCaptureDependencies(root, frontier, nullptr, copies,
                                                       cudaStreamSetCaptureDependencies);
        }
    }
    if (mode == gap_streams) {
        CHECK(cudaEventRecord(events[0], root));
        for (int i = 0; i < copies; ++i) {
            CHECK(cudaStreamWaitEvent(streams[i], events[0], 0));
            CHECK(cudaMemcpyAsync(dst[i], src[i], bytes, cudaMemcpyDeviceToDevice, streams[i]));
            CHECK(cudaEventRecord(events[i + 1], streams[i]));
            CHECK(cudaStreamWaitEvent(root, events[i + 1], 0));
        }
        return cudaSuccess;
    }
    for (int i = 0; i < copies; ++i)
        CHECK(cudaMemcpyAsync(dst[i], src[i], bytes, cudaMemcpyDeviceToDevice, root));
    return cudaSuccess;
}

extern "C" int pcie_gap_reduce(void* const* pointers, int rank, int mode_value, int count,
                               const BF* input, BF* output, cudaStream_t root,
                               cudaStream_t* streams, cudaEvent_t* events) {
    if (rank < 0 || rank >= ranks || mode_value < gap_serial || mode_value > gap_batch ||
        count <= 0 || count > max_elements || count % hidden || !pointers || !input || !output ||
        (reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) % 16 ||
        (mode_value == gap_streams && (!streams || !events)))
        return cudaErrorInvalidValue;
    const auto mode = static_cast<GapMode>(mode_value);
    Peers peers{};
    for (int p = 0; p < ranks; ++p) peers.ptr[p] = static_cast<Workspace*>(pointers[p]);
    Workspace* self = peers.ptr[rank];
    const int piece = count / ranks;
    const int first = rank * piece;
    const size_t bytes = piece * sizeof(BF);
    void* dst[ranks - 1];
    const void* src[ranks - 1];
    if (mode == gap_pull) {
        CHECK(vector_copy(input, self->input, count * sizeof(BF), root, false, false));
    } else {
        for (int i = 0; i < ranks - 1; ++i) {
            const int peer = (rank + i + 1) % ranks;
            src[i] = input + peer * piece;
            dst[i] = peers.ptr[peer]->received[rank] + peer * piece;
        }
        CHECK(gap_copy_group(dst, src, bytes, mode, root, streams, events));
    }

    gap_exchange<scatter_ready><<<1, ranks, 0, root>>>(peers, rank);
    if (mode == gap_pull) {
        gap_pull_shard<<<(piece / 8 + 127) / 128, 128, 0, root>>>(peers, self->result, first, piece / 8);
    } else {
        reduce_shard<<<(piece + 255) / 256, 256, 0, root>>>(self, input, rank, first, first + piece);
        CHECK(cudaGetLastError());
        for (int i = 0; i < ranks - 1; ++i) {
            const int peer = (rank + i + 1) % ranks;
            src[i] = self->result + first;
            dst[i] = peers.ptr[peer]->result + first;
        }
        CHECK(gap_copy_group(dst, src, bytes, mode, root, streams, events));
    }

    gap_exchange<gather_ready><<<1, ranks, 0, root>>>(peers, rank);
    if (mode == gap_pull) {
        const dim3 grid((piece / 8 + 127) / 128, ranks);
        gap_pull_output<<<grid, 128, 0, root>>>(peers, output, piece);
    } else {
        CHECK(cudaMemcpyAsync(output, self->result, count * sizeof(BF),
                              cudaMemcpyDeviceToDevice, root));
    }
    gap_exchange<collective_done><<<1, ranks, 0, root>>>(peers, rank);
    return cudaGetLastError();
}
