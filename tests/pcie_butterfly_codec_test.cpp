// SPDX-License-Identifier: Apache-2.0
// CPU-only exhaustive check of the 2-hop butterfly wire format and arithmetic contract.
// It runs the same header the CUDA kernel uses (extensions/pcie_ar/bfly_codec.h) on the host:
//
//   g++ -O2 -std=c++17 -pthread -I extensions/pcie_ar tests/pcie_butterfly_codec_test.cpp
//       -o /tmp/pcie_butterfly_codec_test && /tmp/pcie_butterfly_codec_test
//
// Checked exhaustively:
//   1. every 32-bit word w (2^32): both wire lanes are non-zero, full() accepts the wire word,
//      decode(encode(w)) == R(w) lane by lane, and full(x) == "both lanes of x non-zero";
//   2. every BF16 pattern (2^16): R(v) == v except R(0xFFFF) == 0x7FFF (both NaN);
//   3. every ordered BF16 pair (2^32): the kernel's lane sum is commutative bit for bit, which
//      needs the NaN canonicalization (x86 propagates the first NaN operand's payload);
//   4. every call of every geometry until past the 2^32 counter wrap: all threads of a call
//      derive the same generation, parity alternates call to call, and the barrier releases
//      exactly when the last CTA of the call arrives;
// plus the packet-level "partially arrived" property and the full four-rank dataflow on random
// and special inputs against the closed form RN(RN(x0 + x1) + RN(x2 + x3)).
//
// Negative controls (each must FAIL, proving the corresponding check has power):
//   -DBFLY_NEGATIVE_CONTROL=1  wire = ~v without the 0xFFFF fix-up (a written lane can read 0x0000)
//   -DBFLY_NEGATIVE_CONTROL=2  no NaN canonicalization in the lane sum (payload order leaks)
//   -DBFLY_NEGATIVE_CONTROL=3  a 12-CTA grid (2^32 / 12 is not an integer: parity breaks at wrap)
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <thread>
#include <vector>

#include "bfly_codec.h"

namespace {

#ifndef BFLY_NEGATIVE_CONTROL
#define BFLY_NEGATIVE_CONTROL 0
#endif

using pcie::bfly::decode;
using pcie::bfly::full;

uint32_t encode(uint32_t v) {
#if BFLY_NEGATIVE_CONTROL == 1
    return ~v;
#else
    return pcie::bfly::encode(v);
#endif
}

std::atomic<long long> g_failures{0};

void fail(const char* what, unsigned long long a, unsigned long long b = 0) {
    if (g_failures.fetch_add(1) < 20) std::fprintf(stderr, "FAIL %s: 0x%llx 0x%llx\n", what, a, b);
}

// Run body(lo, hi) over [0, 2^32) split across hardware threads.
void parallel_u32(const std::function<void(uint64_t, uint64_t)>& body) {
    const unsigned workers = std::max(1u, std::thread::hardware_concurrency());
    const uint64_t total = 1ull << 32;
    const uint64_t chunk = (total + workers - 1) / workers;
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < workers; ++t) {
        const uint64_t lo = t * chunk;
        const uint64_t hi = std::min(total, lo + chunk);
        if (lo < hi) pool.emplace_back(body, lo, hi);
    }
    for (auto& thread : pool) thread.join();
}

uint16_t lane_r(uint16_t v) { return v == 0xFFFFu ? 0x7FFFu : v; }

float bf16_to_float(uint16_t v) {
    const uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Round-to-nearest-even FP32 -> BF16 for a non-NaN value (what cvt.rn.bf16x2.f32 does).
uint16_t rn_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Host replica of bfly_add2 for one lane: FP32 sum, one RNE rounding, NaN sums -> 0x7FFF.
uint16_t lane_add(uint16_t lo, uint16_t hi) {
    // volatile: keep the host compiler from treating the two operand orders as one expression,
    // so the host FPU's own NaN-payload rule is what the commutativity check sees.
    volatile float a = bf16_to_float(lo);
    volatile float b = bf16_to_float(hi);
    const float sum = a + b;
#if BFLY_NEGATIVE_CONTROL == 2
    if (std::isnan(sum)) {
        uint32_t bits;
        std::memcpy(&bits, &sum, sizeof(bits));
        return static_cast<uint16_t>(bits >> 16);  // whatever payload the host FPU propagated
    }
#endif
    return std::isnan(sum) ? 0x7FFFu : rn_bf16(sum);
}

uint32_t word_add(uint32_t lo, uint32_t hi) {
    return lane_add(lo & 0xFFFFu, hi & 0xFFFFu) |
           (static_cast<uint32_t>(lane_add(lo >> 16, hi >> 16)) << 16);
}

// Host replica of bfly_add_in_rank_order.
uint32_t add_in_rank_order(uint32_t mine, uint32_t peer, bool high) {
    return high ? word_add(peer, mine) : word_add(mine, peer);
}

void check_words() {
    parallel_u32([](uint64_t lo, uint64_t hi) {
        for (uint64_t x = lo; x < hi; ++x) {
            const uint32_t w = static_cast<uint32_t>(x);
            const uint32_t wire = encode(w);
            if ((wire & 0xFFFFu) == 0 || (wire >> 16) == 0) fail("wire lane is 0x0000", w, wire);
            if (!full(wire)) fail("full() rejects a written word", w, wire);
            const uint32_t expect = lane_r(w & 0xFFFFu) | (static_cast<uint32_t>(lane_r(w >> 16)) << 16);
            if (decode(wire) != expect) fail("decode(encode(w)) != R(w)", w, decode(wire));
            const bool both = (w & 0xFFFFu) != 0 && (w >> 16) != 0;
            if (full(w) != both) fail("full(x) disagrees with per-lane zero test", w);
        }
    });
}

void check_lanes() {
    for (uint32_t v = 0; v < 0x10000u; ++v) {
        const uint16_t r = lane_r(static_cast<uint16_t>(v));
        const float a = bf16_to_float(static_cast<uint16_t>(v));
        const float b = bf16_to_float(r);
        if (v != 0xFFFFu && r != v) fail("R changed a pattern other than 0xFFFF", v, r);
        if (std::isnan(a) != std::isnan(b)) fail("R changed NaN-ness", v, r);
        if (!std::isnan(a) && std::memcmp(&a, &b, sizeof(a)) != 0) fail("R changed a value", v, r);
    }
}

void check_commutative_sum() {
    parallel_u32([](uint64_t lo, uint64_t hi) {
        for (uint64_t x = lo; x < hi; ++x) {
            const uint16_t a = static_cast<uint16_t>(x);
            const uint16_t b = static_cast<uint16_t>(x >> 16);
            if (lane_add(a, b) != lane_add(b, a)) fail("lane sum not commutative", a, b);
        }
    });
}

template <unsigned CTAS>
void check_generation() {
    // Replays the real counter: call n starts at c_n = n * CTAS (mod 2^32) and adds CTAS
    // arrivals. Every thread computes gen = counter / CTAS + 1 at entry, after 0..CTAS-1 other
    // CTAs of the same call may already have arrived, and the barrier completes when
    // (int)(arrivals - gen * CTAS) >= 0. Runs past the 2^32 wrap.
    const uint64_t calls = (1ull << 32) / CTAS + 3;
    const unsigned workers = std::max(1u, std::thread::hardware_concurrency());
    const uint64_t chunk = (calls + workers - 1) / workers;
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < workers; ++t) {
        const uint64_t lo = t * chunk;
        const uint64_t hi = std::min(calls, lo + chunk);
        if (lo >= hi) continue;
        pool.emplace_back([lo, hi]() {
            for (uint64_t n = lo; n < hi; ++n) {
                const uint32_t start = static_cast<uint32_t>(n * CTAS);
                const uint32_t gen = start / CTAS + 1u;
                for (uint32_t k = 1; k < CTAS; ++k)
                    if ((start + k) / CTAS + 1u != gen) fail("threads of one call disagree on gen", n, k);
                const uint32_t next = static_cast<uint32_t>((n + 1) * CTAS) / CTAS + 1u;
                if (((gen ^ next) & 1u) == 0) fail("parity does not alternate", n, CTAS);
                const uint32_t target = gen * CTAS;
                for (uint32_t arrived = 1; arrived <= CTAS; ++arrived) {
                    const bool waits = static_cast<int>(start + arrived - target) < 0;
                    if (waits != (arrived < CTAS)) fail("barrier release point", n, arrived);
                }
            }
        });
    }
    for (auto& thread : pool) thread.join();
}

void check_packets() {
    std::mt19937_64 rng(1234);
    const uint16_t specials[] = {0x0000, 0x8000, 0xFFFF, 0x7FFF, 0x7F80, 0xFF80, 0x0001, 0x8001,
                                 0x7F7F, 0xFF7F, 0x3F80, 0xBF80, 0x7FC0, 0xFFC0, 0x0080, 0x007F};
    for (int trial = 0; trial < 200000; ++trial) {
        uint16_t lane[8];
        for (auto& v : lane) {
            v = (rng() & 1) ? specials[rng() % 16] : static_cast<uint16_t>(rng());
        }
        uint32_t wire[4];
        for (int j = 0; j < 4; ++j) wire[j] = encode(lane[2 * j] | (static_cast<uint32_t>(lane[2 * j + 1]) << 16));
        // Any lane still 0x0000 (not yet arrived) keeps the packet "not full"; all arrived is full.
        for (unsigned mask = 0; mask < 256; ++mask) {
            uint32_t seen[4];
            for (int j = 0; j < 4; ++j) {
                const uint32_t keep_lo = (mask >> (2 * j)) & 1u ? 0x0000FFFFu : 0u;
                const uint32_t keep_hi = (mask >> (2 * j + 1)) & 1u ? 0xFFFF0000u : 0u;
                seen[j] = wire[j] & (keep_lo | keep_hi);
            }
            if (full(seen[0], seen[1], seen[2], seen[3]) != (mask == 255u)) fail("packet readiness", trial, mask);
        }
    }
}

void check_dataflow() {
    // Four ranks, one lane word each, exactly the kernel's sequence of encode/decode/adds.
    std::mt19937_64 rng(99);
    const uint16_t specials[] = {0x0000, 0x8000, 0xFFFF, 0x7FFF, 0x7F80, 0xFF80, 0x0001, 0x8001,
                                 0x7F7F, 0xFF7F, 0x3F80, 0xBF80, 0x7FC0, 0xFFC0};
    for (int trial = 0; trial < 2000000; ++trial) {
        uint32_t x[4];
        for (auto& v : x) {
            const uint16_t a = (rng() % 3 == 0) ? specials[rng() % 14] : static_cast<uint16_t>(rng());
            const uint16_t b = (rng() % 3 == 0) ? specials[rng() % 14] : static_cast<uint16_t>(rng());
            v = a | (static_cast<uint32_t>(b) << 16);
        }
        uint32_t out[4];
        uint32_t pair[4];
        for (int r = 0; r < 4; ++r) {  // hop 1
            const uint32_t mine = decode(encode(x[r]));
            const uint32_t peer = decode(encode(x[r ^ 1]));
            pair[r] = add_in_rank_order(mine, peer, (r & 1) != 0);
        }
        for (int r = 0; r < 4; ++r) {  // hop 2
            const uint32_t mine = decode(encode(pair[r]));
            const uint32_t peer = decode(encode(pair[r ^ 2]));
            out[r] = add_in_rank_order(mine, peer, (r & 2) != 0);
        }
        auto canonical = [](uint32_t v) {
            return lane_r(v & 0xFFFFu) | (static_cast<uint32_t>(lane_r(v >> 16)) << 16);
        };
        const uint32_t p01 = word_add(canonical(x[0]), canonical(x[1]));
        const uint32_t p23 = word_add(canonical(x[2]), canonical(x[3]));
        const uint32_t closed = word_add(canonical(p01), canonical(p23));
        for (int r = 0; r < 4; ++r) {
            if (out[r] != out[0]) fail("ranks disagree", trial, r);
            if (out[r] != closed) fail("result differs from the closed form", out[r], closed);
        }
    }
    // Thread mapping: packet i is handled by thread i % 1024 in iteration i / 1024 < 5.
    for (int vecs = pcie::bfly::row_vecs; vecs <= pcie::bfly::max_vecs; vecs += pcie::bfly::row_vecs) {
        std::vector<int> hits(vecs, 0);
        for (int tid = 0; tid < pcie::bfly::grid_threads; ++tid)
            for (int k = 0; k < pcie::bfly::vecs_per_thread; ++k) {
                const int i = tid + k * pcie::bfly::grid_threads;
                if (i < vecs) ++hits[i];
            }
        for (int i = 0; i < vecs; ++i)
            if (hits[i] != 1) fail("packet coverage", vecs, i);
    }
}

}  // namespace

int main() {
    struct Step { const char* name; void (*run)(); };
    const Step steps[] = {
        {"2^32 words: wire lanes non-zero, full(), decode(encode) = R, full(x) per lane", check_words},
        {"2^16 lanes: R only remaps the NaN 0xFFFF", check_lanes},
        {"2^32 lane pairs: sum is bit-commutative", check_commutative_sum},
        {"all calls through the wrap, 16 CTAs: generation, parity, barrier", check_generation<16>},
        {"all calls through the wrap, 8 CTAs: generation, parity, barrier", check_generation<8>},
        {"all calls through the wrap, 4 CTAs: generation, parity, barrier", check_generation<4>},
#if BFLY_NEGATIVE_CONTROL == 3
        {"all calls through the wrap, 12 CTAs (negative control)", check_generation<12>},
#endif
        {"200k packets x 256 arrival masks", check_packets},
        {"2M four-rank dataflows vs closed form, packet coverage", check_dataflow},
    };
    for (const auto& step : steps) {
        const long long before = g_failures.load();
        step.run();
        std::printf("%-80s %s\n", step.name, g_failures.load() == before ? "PASS" : "FAIL");
    }
    std::printf("TOTAL FAILURES %lld\n", g_failures.load());
    return g_failures.load() == 0 ? 0 : 1;
}
