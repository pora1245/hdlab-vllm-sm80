// SPDX-License-Identifier: Apache-2.0
// Wire format of the 2-hop sentinel butterfly AllReduce (`pcie_ar_butterfly`, butterfly.cuh).
//
// A 16 B packet carries eight BF16 lanes and nothing else: no flag word, no fence. A lane that
// reads 0x0000 has not been written in the current generation, because
//   * the workspace region is zeroed at allocation and written by nothing but this protocol,
//   * the receiver stores 0x0000 back into a slot right after consuming it, and
//   * a sender never puts 0x0000 on the wire:
//
//       wire(v) = ~R(v)        R(0xFFFF) = 0x7FFF,  R(v) = v otherwise
//
// `~` is a bijection on 16-bit patterns and R never yields 0xFFFF, so wire(v) != 0x0000 for all
// 65,536 inputs. decode(w) = ~w returns R(v): every pattern crosses bit-exactly -- +0, -0,
// subnormals, +-Inf, finite values and every NaN except one -- and the single NaN pattern 0xFFFF
// arrives as the NaN 0x7FFF. Unlike a "+0 -> -0" substitution, the sign of zero survives.
//
// Readiness is decided per 16-bit lane, so it does not depend on the 16 B store becoming visible
// at once: a lane is either still 0x0000 or already holds its final value.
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
