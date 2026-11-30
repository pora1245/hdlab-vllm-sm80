// SPDX-License-Identifier: Apache-2.0
// Wire format of the 2-hop sentinel butterfly AllReduce (`pcie_ar_butterfly`, butterfly.cuh).
//
// Each 16 B packet carries eight BF16 lanes. For any lane v, wire(v) = ~R(v), where
// R(0xFFFF) = 0x7FFF (both NaN) and R(v) = v otherwise. The wire lane is always nonzero,
// and decoding preserves all other patterns, including signed zero and subnormals.
//
// A zero lane detects a malformed packet. Freshness comes from the all-rank phase ticket
// in butterfly.cuh: all stores complete before any receiver reads, even for identical inputs.
// The protocol does not require a 16 B PCIe store to arrive atomically.
//
// The header is plain C++ as well, so the CPU-only exhaustive check
// (tests/pcie_butterfly_codec_test.cpp) runs these exact functions on the host.
#pragma once

#include <cstdint>

#include "layout.h"

#if defined(__CUDACC__)
#define PCIE_BFLY_HD __host__ __device__ __forceinline__
#else
#define PCIE_BFLY_HD inline
#endif

namespace pcie {
namespace bfly {

constexpr int max_rows = 8;                    // compiled capacity; the runtime gate is <= this
constexpr int row_vecs = hidden / 8;           // 640 16-byte packets per 5120-wide BF16 row
constexpr int max_vecs = max_rows * row_vecs;  // 5,120 packets per slot
constexpr int grid_threads = 1024;             // CTAs x threads of every admitted geometry
constexpr int max_ctas = grid_threads / 64;    // 16 CTAs for the 16x64 geometry
constexpr int vecs_per_thread = (max_vecs + grid_threads - 1) / grid_threads;  // 5
constexpr uint32_t lane_msb = 0x80008000u;
static_assert(hidden % 8 == 0, "rows must be whole 16-byte packets");

// Bit 15 of each 16-bit lane of the result is set iff that lane of `w` is non-zero.
// The lanes cannot interact: (w & 0x7FFF) + 0x7FFF <= 0xFFFE never carries out of a lane.
PCIE_BFLY_HD uint32_t nonzero_lanes(uint32_t w) {
    return (((w & 0x7FFF7FFFu) + 0x7FFF7FFFu) | w) & lane_msb;
}

// Two lanes onto the wire: ~v per lane, except that ~0xFFFF = 0x0000 becomes 0x8000 = ~0x7FFF.
PCIE_BFLY_HD uint32_t encode(uint32_t v) {
    const uint32_t n = ~v;
    return n | (~nonzero_lanes(n) & lane_msb);
}

// Wire word back to the two lanes R(v).
PCIE_BFLY_HD uint32_t decode(uint32_t w) { return ~w; }

// Both lanes written.
PCIE_BFLY_HD bool full(uint32_t w) { return nonzero_lanes(w) == lane_msb; }

// All eight lanes of a packet written.
PCIE_BFLY_HD bool full(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return (nonzero_lanes(a) & nonzero_lanes(b) & nonzero_lanes(c) & nonzero_lanes(d)) == lane_msb;
}

}  // namespace bfly
}  // namespace pcie
