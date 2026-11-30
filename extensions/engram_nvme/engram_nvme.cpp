// SPDX-License-Identifier: Apache-2.0
// engram_nvme.cpp — DeepSeek-V4.1 Engram O_DIRECT + io_uring NVMe streaming engine
// with CUDA Graph Host Node (cuLaunchHostFunc), per-head bucket ranges (supports both
// contiguous and TP-interleaved head sharding), optional in-RAM scale slices (halves
// NVMe IOPS for ~0.72 GiB/rank), and an optional exact-capacity hot-row cache.
//
// Concurrency model (one Reader per table):
//   * Callers plan a read outside Reader::mu (range checks, sort, span grouping) and
//     hold mu only for RowCache lookups and queue pushes.
//   * One worker thread owns the io_uring. It always drains demand_queue before
//     prefetch_queue, serves queued spans from the RowCache or from a read of the
//     same span that is already in flight, and submits the rest.
//   * Every failure is recorded: a failed span fails its ticket with a negative
//     errno, the first failure stays readable through es_last_rc_v2(), and a worker
//     that cannot continue fails every waiter instead of leaving it asleep.
//
// Kernel fast paths, set up once in es_open_v3 and each one optional:
//   * The slab is registered with the ring (IORING_REGISTER_BUFFERS) and reads
//     go out as IORING_OP_READ_FIXED, so the kernel pins the pages once instead
//     of on every read. HDLAB_ENGRAM_FIXED_BUF=0 turns it off.
//   * The data file and the eventfd are registered (IORING_REGISTER_FILES) and
//     SQEs carry IOSQE_FIXED_FILE. HDLAB_ENGRAM_FIXED_FILE=0 turns it off.
//   * While demand is queued behind a full set of slots the worker sleeps for
//     a batch of completions instead of one. HDLAB_ENGRAM_CQ_BATCH=<n> sets
//     the batch (1 = wake per completion).
//   A registration that fails (RLIMIT_MEMLOCK, seccomp, an old kernel) or that
//   does not pass the open-time self-test is not used: the reader then runs on
//   plain IORING_OP_READ with normal fds, exactly as without these paths.
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t VALUE_BYTES = 256;
constexpr uint32_t SCALE_BYTES = 8;
constexpr uint32_t RECORD_BYTES = 264;
constexpr uint64_t WAKE_TAG = ~0ull;
constexpr uint64_t NO_ROW = ~0ull;
constexpr size_t DONE_RING = 1u << 14;
// A read that comes back -EAGAIN/-EINTR is resubmitted this many times before
// it is reported as a failure.
constexpr uint32_t MAX_READ_RETRIES = 3;
// Upper bound on queued advisory prefetch spans (one batch replaces the last).
constexpr size_t PREFETCH_QUEUE_MAX = 1u << 16;
// Queued spans the worker may settle without I/O in one hold of Reader::mu.
constexpr uint32_t RESOLVE_BUDGET = 256;
// RowCache probes a prefetch planner performs in one hold of Reader::mu.
constexpr size_t PREFETCH_PROBE_CHUNK = 1024;
// How long es_close_v2 waits for scheduled host callbacks and running calls.
constexpr int CLOSE_DRAIN_TIMEOUT_MS = 10000;
// Completions the worker sleeps for while demand is backlogged (the default is
// qd / 8, capped here), and the longest such a sleep lasts: a completed read is
// never held back longer than this, however slow the device is.
constexpr uint32_t CQ_BATCH_MAX = 32;
constexpr uint32_t CQ_BATCH_WAIT_US = 250;
// io_uring limits for IORING_REGISTER_BUFFERS: one buffer spans at most 1 GiB,
// and kernels before 5.13 take at most 1024 (UIO_MAXIOV) of them.
#ifndef ENGRAM_REG_BUF_MAX_BYTES
#define ENGRAM_REG_BUF_MAX_BYTES (1ull << 30)
#endif
constexpr uint64_t REG_BUF_MAX_COUNT = 1024;

// IORING_ENTER_EXT_ARG (Linux 5.11) bounds a completion wait with a timeout.
// The argument layout is ABI; it is spelled out here so the file also builds
// against kernel headers that predate it.
#ifndef IORING_ENTER_EXT_ARG
#define IORING_ENTER_EXT_ARG (1U << 3)
#endif
#ifndef IORING_FEAT_EXT_ARG
#define IORING_FEAT_EXT_ARG (1U << 8)
#endif
struct EnterTimespec {
    int64_t tv_sec;
    int64_t tv_nsec;
};
struct EnterExtArg {
    uint64_t sigmask;
    uint32_t sigmask_sz;
    uint32_t pad;
    uint64_t ts;  // user pointer to an EnterTimespec
};

inline double now_us() {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

int sys_setup(unsigned entries, io_uring_params* p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}
int sys_enter(int fd, unsigned submit, unsigned min_complete, unsigned flags,
              const void* arg, size_t arg_sz) {
    return (int)syscall(__NR_io_uring_enter, fd, submit, min_complete, flags,
                        arg, arg_sz);
}
int sys_register(int fd, unsigned opcode, const void* arg, unsigned nr_args) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

// An A/B switch that is on unless the variable is exactly "0".
bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

// True the first time it is called for `flag`: open-time fall-backs are
// reported once per process, not once per reader.
bool first_time(std::atomic<bool>& flag) {
    return !flag.exchange(true, std::memory_order_relaxed);
}

struct Uring {
    int fd = -1;
    unsigned sq_entries = 0;
    void* sq_ptr = nullptr;
    size_t sq_sz = 0;
    void* cq_ptr = nullptr;
    size_t cq_sz = 0;
    io_uring_sqe* sqes = nullptr;
    size_t sqes_sz = 0;
    unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr,
             *sq_array = nullptr;
    unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_cqe* cqes = nullptr;
    unsigned local_tail = 0, to_submit = 0;
    bool ext_arg = false;   // the kernel takes a timeout on a completion wait
    uint64_t syscalls = 0;  // io_uring_enter calls made, for es_io_info_v2

    bool init(unsigned entries, std::string& err) {
        io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        p.flags = IORING_SETUP_CQSIZE;
        p.cq_entries = entries * 2;
        fd = sys_setup(entries, &p);
        if (fd < 0) {
            err = std::string("io_uring_setup: ") + std::strerror(errno);
            return false;
        }
        sq_entries = p.sq_entries;
        ext_arg = (p.features & IORING_FEAT_EXT_ARG) != 0;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        const bool single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single) sq_sz = cq_sz = std::max(sq_sz, cq_sz);
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            err = "mmap sq";
            return false;
        }
        cq_ptr = single
                     ? sq_ptr
                     : mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) {
            err = "mmap cq";
            return false;
        }
        sqes_sz = p.sq_entries * sizeof(io_uring_sqe);
        sqes = (io_uring_sqe*)mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                                   MAP_SHARED | MAP_POPULATE, fd,
                                   IORING_OFF_SQES);
        if (sqes == MAP_FAILED) {
            err = "mmap sqes";
            return false;
        }
        char* sq = (char*)sq_ptr;
        char* cq = (char*)cq_ptr;
        sq_head = (unsigned*)(sq + p.sq_off.head);
        sq_tail = (unsigned*)(sq + p.sq_off.tail);
        sq_mask = (unsigned*)(sq + p.sq_off.ring_mask);
        sq_array = (unsigned*)(sq + p.sq_off.array);
        cq_head = (unsigned*)(cq + p.cq_off.head);
        cq_tail = (unsigned*)(cq + p.cq_off.tail);
        cq_mask = (unsigned*)(cq + p.cq_off.ring_mask);
        cqes = (io_uring_cqe*)(cq + p.cq_off.cqes);
        local_tail = *sq_tail;
        return true;
    }

    void destroy() {
        if (sqes && sqes != MAP_FAILED) munmap(sqes, sqes_sz);
        if (cq_ptr && cq_ptr != MAP_FAILED && cq_ptr != sq_ptr)
            munmap(cq_ptr, cq_sz);
        if (sq_ptr && sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
        if (fd >= 0) ::close(fd);
        fd = -1;
        sqes = nullptr;
        sq_ptr = cq_ptr = nullptr;
    }

    unsigned sq_space() const {
        return sq_entries -
               (local_tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE));
    }

    io_uring_sqe* get_sqe() {
        if (!sq_space()) return nullptr;
        const unsigned idx = local_tail & *sq_mask;
        io_uring_sqe* e = &sqes[idx];
        std::memset(e, 0, sizeof(*e));
        sq_array[idx] = idx;
        ++local_tail;
        ++to_submit;
        return e;
    }

    // Submits every pending SQE in one call and, with `min_complete` > 0,
    // blocks until that many completions are ready. `timeout_us` > 0 bounds
    // the block where the kernel supports it; an expired wait is not an error.
    // Returns the number of SQEs the kernel consumed, or -errno.
    int enter(unsigned min_complete, uint32_t timeout_us = 0) {
        __atomic_store_n(sq_tail, local_tail, __ATOMIC_RELEASE);
        if (min_complete == 0 && to_submit == 0) return 0;
        unsigned flags = min_complete != 0 ? IORING_ENTER_GETEVENTS : 0;
        EnterTimespec ts{0, 0};
        EnterExtArg ext{0, 0, 0, 0};
        const void* arg = nullptr;
        size_t arg_sz = 0;
        if (min_complete != 0 && timeout_us != 0 && ext_arg) {
            ts.tv_sec = (int64_t)(timeout_us / 1000000u);
            ts.tv_nsec = (int64_t)(timeout_us % 1000000u) * 1000;
            ext.ts = (uint64_t)(uintptr_t)&ts;
            flags |= IORING_ENTER_EXT_ARG;
            arg = &ext;
            arg_sz = sizeof(ext);
        }
        int r;
        do {
            ++syscalls;
            r = sys_enter(fd, to_submit, min_complete, flags, arg, arg_sz);
        } while (r < 0 && errno == EINTR);
        if (r < 0) {
            // The kernel reports the timeout only when it consumed no SQE.
            if (errno == ETIME && arg != nullptr) return 0;
            return -errno;
        }
        to_submit -= std::min<unsigned>(to_submit, (unsigned)r);
        return r;
    }

    // Takes back the SQEs the kernel has not consumed. Only the kernel reads
    // the SQ, and only inside io_uring_enter, so the tail may move back.
    void cancel_unsubmitted() {
        local_tail -= to_submit;
        to_submit = 0;
        __atomic_store_n(sq_tail, local_tail, __ATOMIC_RELEASE);
    }
};

// Hot-row cache: a power-of-2 open-addressing index of uint32_t references
// into a densely packed slot pool whose capacity comes straight from the byte
// budget, with CLOCK (second-chance) eviction.
//
// Only the small index is a power of two, so cache_mb is used in full: 1024 MB
// gives ~3.94 M rows (~992 MB of rows + 32 MB of index) instead of a slot
// count rounded down to a power of two. The index stays at load <= 1/2, so a
// linear probe is short and always ends at an empty bucket.
//
// Index entry: 0 = empty, otherwise (fingerprint << slot_bits) | (slot + 1).
// The fingerprint in the spare high bits rejects nearly every non-matching
// probe without touching the pool. Unlinking uses backward shift (no
// tombstones), so probe chains do not degrade as rows are evicted.
//
// Not thread-safe: every call is made under Reader::mu.
struct RowCache {
    struct Entry {
        uint64_t tag;  // global_row + 1 (0 = slot never used)
        uint8_t val[VALUE_BYTES];
    };
    static constexpr uint32_t NONE = ~0u;
    static constexpr uint64_t MIN_ROWS = 1024;
    static constexpr uint64_t MAX_ROWS = 1ull << 30;  // keeps the index <= 2^31

    Entry* pool = nullptr;
    uint32_t* index = nullptr;
    uint64_t* ref = nullptr;  // CLOCK reference bit per pool slot
    size_t pool_bytes = 0;
    size_t index_bytes = 0;
    size_t ref_bytes = 0;
    uint32_t capacity = 0;    // pool slots
    uint32_t used = 0;        // slots [0, used) hold rows
    uint32_t hand = 0;        // CLOCK hand, in [0, capacity)
    uint32_t index_mask = 0;  // index buckets - 1
    uint32_t slot_mask = 0;   // low slot_bits of an index entry
    uint32_t fp_mask = 0;     // fingerprint width, before shifting
    unsigned index_shift = 0;  // 64 - log2(index buckets)
    unsigned slot_bits = 0;

    RowCache() = default;
    ~RowCache() { release(); }
    RowCache(const RowCache&) = delete;
    RowCache& operator=(const RowCache&) = delete;

    static void* map_zeroed(size_t bytes) {
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        return p == MAP_FAILED ? nullptr : p;
    }

    void release() {
        if (pool) munmap(pool, pool_bytes);
        if (index) munmap(index, index_bytes);
        if (ref) munmap(ref, ref_bytes);
        pool = nullptr;
        index = nullptr;
        ref = nullptr;
        capacity = used = hand = 0;
    }

    void init_mb(size_t mb) {
        release();
        if (mb == 0) return;
        const uint64_t budget = (uint64_t)mb << 20;
        // Smallest power-of-2 index that holds, at load <= 1/2, the rows that
        // fit in the rest of the budget.
        uint64_t buckets = 2 * MIN_ROWS;
        uint64_t rows = 0;
        for (;; buckets <<= 1) {
            const uint64_t idx_bytes = buckets * sizeof(uint32_t);
            if (idx_bytes >= budget) return;
            // A row costs its Entry plus one reference bit.
            rows = std::min<uint64_t>(
                (budget - idx_bytes) * 8 / (sizeof(Entry) * 8 + 1), MAX_ROWS);
            if (rows * 2 <= buckets) break;
        }
        const auto total = [&](uint64_t r) {
            return r * sizeof(Entry) + buckets * sizeof(uint32_t) +
                   ((r + 63) / 64) * sizeof(uint64_t);
        };
        while (rows > 0 && total(rows) > budget) --rows;
        if (rows < MIN_ROWS) return;

        unsigned bucket_bits = 0;
        while ((1ull << bucket_bits) < buckets) ++bucket_bits;
        unsigned sbits = 1;
        while ((1ull << sbits) <= rows) ++sbits;  // slot + 1 in [1, rows] fits

        pool_bytes = (size_t)(rows * sizeof(Entry));
        index_bytes = (size_t)(buckets * sizeof(uint32_t));
        ref_bytes = (size_t)(((rows + 63) / 64) * sizeof(uint64_t));
        pool = static_cast<Entry*>(map_zeroed(pool_bytes));
        index = static_cast<uint32_t*>(map_zeroed(index_bytes));
        ref = static_cast<uint64_t*>(map_zeroed(ref_bytes));
        if (!pool || !index || !ref) {
            release();
            return;
        }
        capacity = (uint32_t)rows;
        used = 0;
        hand = 0;
        index_mask = (uint32_t)(buckets - 1);
        index_shift = 64 - bucket_bits;  // bucket_bits in [11, 31]
        slot_bits = sbits;               // in [11, 31]
        slot_mask = (uint32_t)((1ull << sbits) - 1);
        fp_mask = (uint32_t)(0xffffffffull >> sbits);
    }

    inline bool enabled() const { return pool != nullptr; }
    inline size_t reserved_bytes() const {
        return enabled() ? pool_bytes + index_bytes + ref_bytes : 0;
    }

    static inline uint64_t mix(uint64_t row) {
        uint64_t h = row + 0x9e3779b97f4a7c15ULL;
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        return h ^ (h >> 31);
    }
    // Home bucket from the top hash bits, fingerprint from the low ones.
    inline uint32_t home(uint64_t h) const {
        return (uint32_t)(h >> index_shift);
    }
    inline uint32_t fp_of(uint64_t h) const {
        return ((uint32_t)h & fp_mask) << slot_bits;
    }

    // Pool slot holding `row`, or NONE.
    inline uint32_t find(uint64_t row, uint64_t h) const {
        const uint32_t want = fp_of(h);
        for (uint32_t i = home(h);; i = (i + 1) & index_mask) {
            const uint32_t e = index[i];
            if (e == 0) return NONE;
            if ((e & ~slot_mask) == want) {
                const uint32_t s = (e & slot_mask) - 1;
                if (pool[s].tag == row + 1) return s;
            }
        }
    }

    inline void mark(uint32_t s) { ref[s >> 6] |= 1ull << (s & 63); }

    // Copies a resident row to `dst_val` and marks it recently used.
    inline bool lookup(uint64_t row, uint8_t* dst_val) {
        if (!enabled()) return false;
        const uint32_t s = find(row, mix(row));
        if (s == NONE) return false;
        std::memcpy(dst_val, pool[s].val, VALUE_BYTES);
        mark(s);
        return true;
    }

    // True if `row` is resident; marks it recently used.
    inline bool touch(uint64_t row) {
        if (!enabled()) return false;
        const uint32_t s = find(row, mix(row));
        if (s == NONE) return false;
        mark(s);
        return true;
    }

    // CLOCK: the first slot at or after the hand whose reference bit is clear;
    // bits passed on the way are cleared (their second chance is spent).
    inline uint32_t pick_victim() {
        for (;;) {
            if ((hand & 63) == 0 && capacity - hand >= 64 &&
                ref[hand >> 6] == ~0ull) {
                ref[hand >> 6] = 0;  // a whole word of referenced slots
                hand = (capacity - hand == 64) ? 0 : hand + 64;
                continue;
            }
            const uint32_t s = hand;
            hand = (hand + 1 == capacity) ? 0 : hand + 1;
            uint64_t& w = ref[s >> 6];
            const uint64_t bit = 1ull << (s & 63);
            if ((w & bit) == 0) return s;
            w &= ~bit;
        }
    }

    // Removes the index entry that references pool slot `s` and closes the gap
    // by backward shift, so every remaining entry stays reachable from its
    // home bucket without crossing an empty one.
    void unlink(uint32_t s) {
        uint32_t hole = home(mix(pool[s].tag - 1));
        for (;; hole = (hole + 1) & index_mask) {
            const uint32_t e = index[hole];
            if (e == 0) return;  // not linked
            if ((e & slot_mask) == s + 1) break;
        }
        for (uint32_t j = (hole + 1) & index_mask;; j = (j + 1) & index_mask) {
            const uint32_t e = index[j];
            if (e == 0) break;
            const uint32_t k = home(mix(pool[(e & slot_mask) - 1].tag - 1));
            // `e` may move back into the hole unless its home bucket lies in
            // (hole, j]: compare cyclic distances to j.
            if (((j - k) & index_mask) >= ((j - hole) & index_mask)) {
                index[hole] = e;
                hole = j;
            }
        }
        index[hole] = 0;
    }

    void insert(uint64_t row, const uint8_t* src_val) {
        if (!enabled()) return;
        const uint64_t h = mix(row);
        uint32_t s = find(row, h);
        if (s != NONE) {  // already resident: refresh in place
            std::memcpy(pool[s].val, src_val, VALUE_BYTES);
            return;
        }
        if (used < capacity) {
            s = used++;
        } else {
            s = pick_victim();
            unlink(s);  // needs the victim's old tag: before it is overwritten
        }
        pool[s].tag = row + 1;
        std::memcpy(pool[s].val, src_val, VALUE_BYTES);
        ref[s >> 6] &= ~(1ull << (s & 63));
        // Probe after the unlink: the shift may have opened an earlier bucket.
        uint32_t i = home(h);
        while (index[i] != 0) i = (i + 1) & index_mask;
        index[i] = fp_of(h) | (s + 1);
    }
};

struct HeadRange {
    uint64_t start = 0;
    uint64_t end = 0;
    uint64_t local_scale_off = 0;
};

struct Piece {
    uint32_t in_span;    // byte offset inside the job's span buffer
    uint32_t len;        // VALUE_BYTES or SCALE_BYTES
    uint8_t* dst;        // nullptr = cache-only (advisory prefetch)
    uint64_t cache_row;  // global row of a cacheable value piece, else NO_ROW
    uint64_t ticket;     // demand ticket this piece is delivered to (0 = none)
};

struct Job {
    int table = 0;
    uint32_t len = 0;   // block-aligned read length, <= span_max
    uint32_t need = 0;  // bytes the pieces use; reading fewer is a short read
    uint32_t retries = 0;
    bool counted_pf = false;  // submitted against the prefetch in-flight share
    uint64_t off = 0;         // block-aligned file offset
    uint64_t ticket = 0;      // owning demand ticket (0 = advisory prefetch)
    double t_submit = 0;
    std::vector<Piece> pieces;
    std::vector<uint64_t> riders;  // other tickets coalesced onto this span

    bool has_waiters() const { return ticket != 0 || !riders.empty(); }
};

struct TicketState {
    uint32_t remaining = 0;  // spans this ticket still waits for
    bool error = false;
    int rc = 0;  // first failure, negative errno
};

struct Table {
    int fd = -1;
    uint64_t weight_off = 0;
    uint64_t scale_off = 0;
    uint64_t total_rows = 0;
    std::vector<HeadRange> ranges;
    std::vector<uint8_t> scale_ram;
    RowCache cache;
};

struct Stats {
    uint64_t tickets = 0;
    uint64_t rows = 0;
    uint64_t zero_rows = 0;
    uint64_t cache_hits = 0;
    uint64_t reads = 0;
    uint64_t bytes = 0;
    double read_us_sum = 0;
    double read_us_max = 0;
};

void* alloc_aligned(size_t bytes) {
    void* p = nullptr;
    if (posix_memalign(&p, 4096, bytes)) return nullptr;
    std::memset(p, 0, bytes);
    return p;
}

bool pread_all(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, p + done, nbytes - done, (off_t)(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

// Counts a call running inside a Reader so es_close_v2 can wait for it.
struct CallGuard {
    std::atomic<int>& n;
    explicit CallGuard(std::atomic<int>& c) : n(c) { n.fetch_add(1); }
    ~CallGuard() { n.fetch_sub(1); }
    CallGuard(const CallGuard&) = delete;
    CallGuard& operator=(const CallGuard&) = delete;
};

// Bound both the output byte count and every input row offset before
// retaining these buffers in a replayable CUDA callback.
bool valid_buffers(const int32_t* ids, size_t tokens, size_t heads,
                   size_t valid, const uint8_t* dst) {
    if (valid > heads) return false;
    if (tokens == 0 || heads == 0) return true;
    return dst && (ids || valid == 0) &&
           tokens <= PTRDIFF_MAX / RECORD_BYTES / heads;
}

struct Reader {
    std::vector<int> fds;
    std::deque<Table> tables;  // deque: a Table (RowCache) is never moved
    uint32_t align = 512;
    uint32_t span_max = 0;
    Uring ring;
    int efd = -1;
    int cpu = -1;
    uint8_t* slab = nullptr;
    // Decided in es_open_v3 before the worker starts, constant afterwards.
    bool fixed_bufs = false;   // slab registered: reads are IORING_OP_READ_FIXED
    bool fixed_files = false;  // fds registered: SQEs carry IOSQE_FIXED_FILE
    uint32_t buf_slots = 1;    // slots per registered buffer
    uint32_t wait_batch = 1;   // completions per backlogged wait (1 = no batch)
    // Worker counters for es_io_info_v2.
    std::atomic<uint64_t> io_enters{0};
    std::atomic<uint64_t> io_cqes{0};
    std::thread worker;

    // ---- everything below is guarded by mu unless it is atomic ----
    std::mutex mu;
    std::condition_variable cv_done;
    std::vector<Job> inflight;
    std::vector<uint32_t> free_slots;
    std::deque<Job> demand_queue;    // reads a caller is waiting for
    std::deque<Job> prefetch_queue;  // newest advisory next-chunk batch
    std::unordered_map<uint64_t, uint32_t> inflight_by_span;  // span -> slot
    uint32_t inflight_prefetch = 0;
    bool stop = false;
    // Set once when the worker cannot continue; every later read fails fast.
    bool fatal_io_error = false;
    int fatal_rc = 0;
    bool pf_error_logged = false;
    std::string error;                // text for last_rc
    std::atomic<int> last_rc{0};      // first failure since open / last clear
    std::unordered_map<uint64_t, TicketState> tickets;
    std::atomic<uint64_t> done_ring[DONE_RING];
    uint64_t next_ticket = 1;
    Stats st;

    // Demand callers and the worker announce themselves here while blocked on
    // mu; background prefetch bookkeeping polls it between its short holds so
    // it never re-takes the lock ahead of them.
    std::atomic<int> mu_waiters{0};
    // Host callbacks scheduled on a CUDA stream that have not finished, and
    // calls currently running inside this Reader. es_close_v2 drains both.
    std::atomic<int> active_callbacks{0};
    std::atomic<int> active_calls{0};
    std::atomic<bool> closing{false};

    struct UrgentLock {
        std::unique_lock<std::mutex> lk;
        explicit UrgentLock(Reader& r) : lk(r.mu, std::defer_lock) {
            r.mu_waiters.fetch_add(1, std::memory_order_acq_rel);
            lk.lock();
            r.mu_waiters.fetch_sub(1, std::memory_order_acq_rel);
        }
    };

    void yield_to_urgent() const {
        while (mu_waiters.load(std::memory_order_acquire) > 0)
            std::this_thread::yield();
    }

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t)s * span_max; }

    static uint64_t span_key(int table, uint64_t off) {
        return off ^ ((uint64_t)(uint32_t)table << 56);
    }

    void wake() {
        uint64_t one = 1;
        while (write(efd, &one, sizeof(one)) < 0 && errno == EINTR) {}
    }

    bool done(uint64_t t) const {
        return done_ring[t & (DONE_RING - 1)].load(std::memory_order_acquire) ==
               t;
    }

    void complete_locked(uint64_t id) {
        done_ring[id & (DONE_RING - 1)].store(id, std::memory_order_release);
    }

    // The first failure wins until es_clear_last_rc_v2 resets it. Never
    // throws: it runs inside catch handlers and on the CUDA callback thread,
    // where an escaping exception would terminate the process.
    void note_error_locked(int rc, const char* what) noexcept {
        if (last_rc.load(std::memory_order_relaxed) != 0) return;
        try {
            error = what != nullptr ? what : "";
        } catch (...) {
            // Out of memory: the rc is still recorded, without its text.
        }
        last_rc.store(rc, std::memory_order_release);
    }

    int reject(int rc, const char* what) noexcept {
        try {
            UrgentLock g(*this);
            note_error_locked(rc, what);
        } catch (...) {
            // Locking failed: still report the failure to the caller.
        }
        return rc;
    }

    // Copies the error text into buf (always terminated); returns the length
    // of the full message. Never throws.
    size_t error_text_into(char* buf, size_t buf_len) noexcept {
        try {
            std::lock_guard<std::mutex> lk(mu);
            if (buf != nullptr && buf_len > 0) {
                const size_t n = std::min(error.size(), buf_len - 1);
                std::memcpy(buf, error.data(), n);
                buf[n] = '\0';
            }
            return error.size();
        } catch (...) {
            if (buf != nullptr && buf_len > 0) buf[0] = '\0';
            return 0;
        }
    }

    bool ticket_live_locked(uint64_t id) const {
        auto it = tickets.find(id);
        return it != tickets.end() && it->second.remaining > 0;
    }

    // One span of ticket `id` finished with `rc` (0 = ok). A ticket that was
    // aborted, or whose caller already left, is ignored.
    void settle_locked(uint64_t id, int rc) {
        auto it = tickets.find(id);
        if (it == tickets.end() || it->second.remaining == 0) return;
        TicketState& ts = it->second;
        if (rc != 0) {
            ts.error = true;
            if (ts.rc == 0) ts.rc = rc;
        }
        if (--ts.remaining == 0) {
            complete_locked(id);
            cv_done.notify_all();
        }
    }

    void settle_job_locked(const Job& j, int rc) {
        if (j.ticket != 0) settle_locked(j.ticket, rc);
        for (uint64_t id : j.riders) settle_locked(id, rc);
    }

    // Fails every ticket that is still waiting and wakes its caller.
    void abort_all_locked(int rc) {
        for (auto& kv : tickets) {
            TicketState& ts = kv.second;
            if (ts.remaining == 0) continue;  // already complete and valid
            ts.error = true;
            if (ts.rc == 0) ts.rc = rc;
            ts.remaining = 0;
            complete_locked(kv.first);
        }
        cv_done.notify_all();
    }

    // The worker cannot continue: record why, fail every waiter, drop queues.
    void fatal_locked(int rc, const char* what) {
        if (rc == 0) rc = -EIO;
        fatal_io_error = true;
        fatal_rc = rc;
        int expected = 0;
        last_rc.compare_exchange_strong(expected, rc, std::memory_order_release);
        demand_queue.clear();
        prefetch_queue.clear();
        // Wake all waiters before any heap allocation so OOM cannot leave callers hung.
        abort_all_locked(rc);
        try {
            error = std::string(what) + ": " + std::strerror(-rc);
        } catch (...) {
        }
        std::fprintf(stderr, "[engram_nvme] FATAL: %s (rc=%d); reader disabled\n",
                     what ? what : "io_uring", rc);
    }

    // Copies a finished span to its waiters and into the RowCache. A piece
    // whose ticket is no longer waiting is not written: its caller has
    // returned and the destination may be gone.
    void deliver_locked(const Job& j, const uint8_t* buf, uint32_t valid_bytes) {
        RowCache& cache = tables[(size_t)j.table].cache;
        uint64_t cur = 0;
        bool live = false;
        for (const Piece& p : j.pieces) {
            if (p.in_span > valid_bytes || p.len > valid_bytes - p.in_span) continue;
            const uint8_t* src = buf + p.in_span;
            if (p.dst != nullptr) {
                if (p.ticket != cur) {
                    cur = p.ticket;
                    live = ticket_live_locked(cur);
                }
                if (live) std::memcpy(p.dst, src, p.len);
            }
            if (p.cache_row != NO_ROW && p.len == VALUE_BYTES)
                cache.insert(p.cache_row, src);
        }
    }

    void finish_locked(uint32_t slot, int res) {
        Job& j = inflight[slot];
        const double us = now_us() - j.t_submit;
        st.read_us_sum += us;
        st.read_us_max = std::max(st.read_us_max, us);

        auto f = inflight_by_span.find(span_key(j.table, j.off));
        if (f != inflight_by_span.end() && f->second == slot)
            inflight_by_span.erase(f);
        if (j.counted_pf) {
            j.counted_pf = false;
            if (inflight_prefetch > 0) --inflight_prefetch;
        }
        free_slots.push_back(slot);

        int rc = 0;
        uint32_t req_need = j.need;
        if (j.has_waiters()) {
            // Only bytes actually required by demand waiters can fail a coalesced job.
            req_need = 0;
            for (const Piece& p : j.pieces) {
                if (p.dst != nullptr) {
                    const uint32_t end = p.in_span + p.len;
                    if (end > req_need) req_need = end;
                }
            }
        }
        if (res < 0) {
            rc = res;
        } else {
            st.bytes += (uint64_t)res;
            // A read may end early at EOF and still cover every demand piece; it is
            // short only when bytes a required piece needs are missing.
            if ((uint32_t)res < req_need) rc = -EIO;
        }

        if (rc == 0) {
            deliver_locked(j, slot_buf(slot), (uint32_t)res);
        } else if ((res == -EAGAIN || res == -EINTR) && !stop &&
                   j.has_waiters() && j.retries < MAX_READ_RETRIES) {
            // Transient: resubmit ahead of everything else, waiters attached.
            ++j.retries;
            demand_queue.push_front(std::move(j));
            j = Job{};
            return;
        } else if (j.has_waiters()) {
            char msg[192];
            if (res < 0) {
                std::snprintf(msg, sizeof(msg), "read failed at offset %llu: %s",
                              (unsigned long long)j.off, std::strerror(-res));
            } else {
                std::snprintf(msg, sizeof(msg),
                              "short read at offset %llu: %d of %u bytes",
                              (unsigned long long)j.off, res, j.need);
            }
            note_error_locked(rc, msg);
        } else if (!pf_error_logged) {
            // Advisory prefetch: nothing was promised, the demand read retries.
            pf_error_logged = true;
            std::fprintf(stderr,
                         "[engram_nvme] WARN: prefetch read at offset %llu "
                         "failed (res=%d); rows stay uncached\n",
                         (unsigned long long)j.off, res);
        }
        settle_job_locked(j, rc);
        j.pieces.clear();
        j.riders.clear();
    }

    // `j` is at the head of a queue. Serves the pieces whose rows reached the
    // RowCache since planning, then tries to ride a read of the same span that
    // is already in flight. True when `j` needs no read of its own any more.
    bool try_resolve_locked(Job& j) {
        RowCache& cache = tables[(size_t)j.table].cache;
        size_t keep = 0;
        uint64_t cur = 0;
        bool live = false;
        for (size_t i = 0; i < j.pieces.size(); ++i) {
            const Piece p = j.pieces[i];
            bool served;
            if (p.dst == nullptr) {
                served = p.cache_row == NO_ROW || cache.touch(p.cache_row);
            } else {
                if (p.ticket != cur) {
                    cur = p.ticket;
                    live = ticket_live_locked(cur);
                }
                if (!live) {
                    served = true;  // the waiter is gone
                } else if (p.cache_row != NO_ROW &&
                           cache.lookup(p.cache_row, p.dst)) {
                    served = true;
                    ++st.cache_hits;
                } else {
                    served = false;
                }
            }
            if (!served) j.pieces[keep++] = p;
        }
        j.pieces.resize(keep);
        if (j.pieces.empty()) {
            settle_job_locked(j, 0);
            return true;
        }
        auto f = inflight_by_span.find(span_key(j.table, j.off));
        if (f != inflight_by_span.end()) {
            Job& k = inflight[f->second];
            // The read in flight must cover every byte `j` uses.
            if (k.table == j.table && k.off == j.off && k.len >= j.need) {
                k.pieces.insert(k.pieces.end(), j.pieces.begin(),
                                j.pieces.end());
                if (j.ticket != 0) k.riders.push_back(j.ticket);
                k.riders.insert(k.riders.end(), j.riders.begin(),
                                j.riders.end());
                k.need = std::max(k.need, j.need);
                return true;
            }
        }
        return false;
    }

    // Fills a read SQE: `len` bytes at `off` of table `table` into slot `s`.
    // With a registered slab the read is IORING_OP_READ_FIXED on the buffer
    // that holds the slot; with registered files `fd` is the table's index in
    // the ring's file table.
    void prep_read(io_uring_sqe* e, int table, uint32_t s, uint64_t off,
                   uint32_t len, bool fixed_buf, bool fixed_file) {
        if (fixed_buf) {
            e->opcode = IORING_OP_READ_FIXED;
            e->buf_index = (uint16_t)(s / buf_slots);
        } else {
            e->opcode = IORING_OP_READ;
        }
        if (fixed_file) {
            e->flags = IOSQE_FIXED_FILE;
            e->fd = table;
        } else {
            e->fd = tables[(size_t)table].fd;
        }
        e->off = off;
        e->addr = (uint64_t)(uintptr_t)slot_buf(s);
        e->len = len;
        e->user_data = s;
    }

    // Caller checked: a free slot exists and sq_space() > 1.
    void submit_locked(Job&& job, bool as_prefetch) {
        const uint32_t s = free_slots.back();
        free_slots.pop_back();
        inflight[s] = std::move(job);
        Job& j = inflight[s];
        j.counted_pf = as_prefetch;
        if (as_prefetch) ++inflight_prefetch;
        io_uring_sqe* e = ring.get_sqe();
        prep_read(e, j.table, s, j.off, j.len, fixed_bufs, fixed_files);
        j.t_submit = now_us();
        inflight_by_span[span_key(j.table, j.off)] = s;
        ++st.reads;
    }

    // Demand first, always; prefetch only fills what demand leaves idle, up
    // to `max_pf_inflight` slots. Returns true when it stopped on its work
    // budget with more to do, so the worker must not block in the kernel.
    bool pump_locked(uint32_t max_pf_inflight) {
        uint32_t budget = RESOLVE_BUDGET;
        while (!demand_queue.empty()) {
            Job& head = demand_queue.front();
            if (try_resolve_locked(head)) {
                demand_queue.pop_front();
                if (--budget == 0) return true;
                continue;
            }
            if (free_slots.empty() || ring.sq_space() <= 1) return false;
            submit_locked(std::move(head), false);
            demand_queue.pop_front();
        }
        while (!stop && !prefetch_queue.empty()) {
            Job& head = prefetch_queue.front();
            if (try_resolve_locked(head)) {
                prefetch_queue.pop_front();
                if (--budget == 0) return true;
                continue;
            }
            if (free_slots.empty() || ring.sq_space() <= 1 ||
                inflight_prefetch >= max_pf_inflight)
                return false;
            submit_locked(std::move(head), true);
            prefetch_queue.pop_front();
        }
        return false;
    }

    bool arm_wake() {
        io_uring_sqe* e = ring.get_sqe();
        if (e == nullptr) return false;
        e->opcode = IORING_OP_POLL_ADD;
        if (fixed_files) {
            e->flags = IOSQE_FIXED_FILE;
            e->fd = (int)tables.size();  // registered right after the tables
        } else {
            e->fd = efd;
        }
        e->poll_events = POLLIN;
        e->user_data = WAKE_TAG;
        return true;
    }

    // Completions the worker sleeps for once pump_locked has nothing left to
    // submit. A wake-up (new demand, a new prefetch batch, close) is a single
    // CQE, so a wait for more than one would sit on it until reads complete.
    // That is harmless only while the wake-up could not change what the worker
    // does next: demand is queued and every slot is in flight, so nothing can
    // be submitted before a read completes anyway. Then the worker takes
    // completions a batch at a time, and each batch frees the slots for one
    // submit call of the same size. In every other state it wakes per
    // completion, as a single decode read needs. The count never exceeds the
    // reads in flight, so the wait always ends.
    unsigned wait_target_locked() const {
        if (wait_batch <= 1 || stop || demand_queue.empty() ||
            !free_slots.empty())
            return 1;
        return (unsigned)std::min<size_t>(wait_batch, inflight.size());
    }

    // ---- open-time setup: runs in es_open_v3 before the worker exists ----

    // Registers the slab so reads can be IORING_OP_READ_FIXED. The slab is
    // cut on slot boundaries into buffers of at most 1 GiB, so a slot always
    // lies inside one buffer. The pages stay pinned and count against
    // RLIMIT_MEMLOCK; any failure leaves fixed_bufs off.
    void register_slab(unsigned qd) {
        static std::atomic<bool> warned{false};
        const uint64_t per_buf = std::max<uint64_t>(
            1, (uint64_t)ENGRAM_REG_BUF_MAX_BYTES / span_max);
        const uint64_t nbufs = ((uint64_t)qd + per_buf - 1) / per_buf;
        const uint64_t slab_kib = ((uint64_t)qd * span_max) >> 10;
        if (nbufs > REG_BUF_MAX_COUNT) {
            if (first_time(warned))
                std::fprintf(stderr,
                             "[engram_nvme] WARN: slab of %llu KiB needs %llu "
                             "registered buffers; using IORING_OP_READ\n",
                             (unsigned long long)slab_kib,
                             (unsigned long long)nbufs);
            return;
        }
        std::vector<iovec> iov((size_t)nbufs);
        for (uint64_t i = 0; i < nbufs; ++i) {
            const uint64_t first = i * per_buf;
            const uint64_t n = std::min<uint64_t>(per_buf, qd - first);
            iov[(size_t)i].iov_base = slab + (size_t)(first * span_max);
            iov[(size_t)i].iov_len = (size_t)(n * span_max);
        }
        if (sys_register(ring.fd, IORING_REGISTER_BUFFERS, iov.data(),
                         (unsigned)nbufs) == 0) {
            fixed_bufs = true;
            buf_slots = (uint32_t)std::min<uint64_t>(per_buf, qd);
            return;
        }
        const int e = errno;
        if (!first_time(warned)) return;
        char lim[48] = "unknown";
        rlimit rl;
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
            if (rl.rlim_cur == RLIM_INFINITY)
                std::snprintf(lim, sizeof(lim), "unlimited");
            else
                std::snprintf(lim, sizeof(lim), "%llu KiB",
                              (unsigned long long)rl.rlim_cur >> 10);
        }
        std::fprintf(stderr,
                     "[engram_nvme] WARN: IORING_REGISTER_BUFFERS failed: %s "
                     "(slab %llu KiB, RLIMIT_MEMLOCK %s); using "
                     "IORING_OP_READ%s\n",
                     std::strerror(e), (unsigned long long)slab_kib, lim,
                     e == ENOMEM ? " - raise the memlock limit (docker "
                                   "--ulimit memlock=-1:-1) for READ_FIXED"
                                 : "");
    }

    // Registers every table fd (index = table index) and then the eventfd, so
    // SQEs can carry IOSQE_FIXED_FILE. Any failure leaves fixed_files off.
    void register_fds() {
        static std::atomic<bool> warned{false};
        std::vector<int> reg;
        reg.reserve(tables.size() + 1);
        for (const Table& T : tables) reg.push_back(T.fd);
        reg.push_back(efd);
        if (sys_register(ring.fd, IORING_REGISTER_FILES, reg.data(),
                         (unsigned)reg.size()) == 0) {
            fixed_files = true;
            return;
        }
        const int e = errno;
        if (first_time(warned))
            std::fprintf(stderr,
                         "[engram_nvme] WARN: IORING_REGISTER_FILES failed: "
                         "%s; using normal fds\n",
                         std::strerror(e));
    }

    // Reads the first block of table 0 into slot `s` on the idle ring and
    // waits for it. Returns 0 with the read's result in *res, or the -errno
    // of an io_uring_enter that failed: the ring is then unusable.
    int probe_read(uint32_t s, bool fixed_buf, bool fixed_file, int* res) {
        io_uring_sqe* e = ring.get_sqe();
        if (e == nullptr) return -EBUSY;
        prep_read(e, 0, s, 0, align, fixed_buf, fixed_file);
        for (;;) {
            const int er = ring.enter(1);
            const unsigned head = *ring.cq_head;
            if (head != __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE)) {
                *res = ring.cqes[head & *ring.cq_mask].res;
                __atomic_store_n(ring.cq_head, head + 1, __ATOMIC_RELEASE);
                return 0;
            }
            if (er < 0) {
                if (ring.to_submit != 0) {
                    ring.cancel_unsubmitted();
                } else {
                    // The kernel still owns a read into the slab: leak it.
                    slab = nullptr;
                }
                return er;
            }
        }
    }

    // Self-test of whatever was registered. The first block of the file must
    // come back byte for byte the same through plain IORING_OP_READ, through
    // the registered file table, and through IORING_OP_READ_FIXED into the
    // last slot (the highest buffer index and address). A path that differs
    // is unregistered and not used. False only when the ring itself failed.
    bool verify_fixed_io(unsigned qd, std::string& err) {
        static std::atomic<bool> warned_base{false};
        static std::atomic<bool> warned_files{false};
        static std::atomic<bool> warned_bufs{false};
        if (!fixed_bufs && !fixed_files) return true;
        const auto drop_files = [&] {
            if (!fixed_files) return;
            fixed_files = false;
            (void)sys_register(ring.fd, IORING_UNREGISTER_FILES, nullptr, 0);
        };
        const auto drop_bufs = [&] {
            if (!fixed_bufs) return;
            fixed_bufs = false;
            (void)sys_register(ring.fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
        };
        const auto ring_failed = [&](int er) {
            err = std::string("io_uring_enter: ") + std::strerror(-er);
            return false;
        };

        int base = 0;
        int er = probe_read(0, false, false, &base);
        if (er < 0) return ring_failed(er);
        if (base < 0) {
            // Nothing to compare against; reads will report this themselves.
            drop_files();
            drop_bufs();
            if (first_time(warned_base))
                std::fprintf(stderr,
                             "[engram_nvme] WARN: self-test read failed: %s; "
                             "registered I/O left off\n",
                             std::strerror(-base));
            return true;
        }
        const std::vector<uint8_t> ref(slot_buf(0), slot_buf(0) + base);
        // 1 = the read into slot `s` returned the reference block, 0 = it did
        // not, < 0 = the ring failed. The slot is filled with the complement
        // first, so a read that skips a byte cannot pass.
        const auto same = [&](uint32_t s, bool fixed_buf, bool fixed_file) {
            uint8_t* b = slot_buf(s);
            for (int i = 0; i < base; ++i) b[i] = (uint8_t)~ref[(size_t)i];
            int got = 0;
            const int rc = probe_read(s, fixed_buf, fixed_file, &got);
            if (rc < 0) return rc;
            return (got == base &&
                    (ref.empty() ||
                     std::memcmp(b, ref.data(), ref.size()) == 0))
                       ? 1
                       : 0;
        };
        if (fixed_files) {
            er = same(0, false, true);
            if (er < 0) return ring_failed(er);
            if (er == 0) {
                drop_files();
                if (first_time(warned_files))
                    std::fprintf(stderr,
                                 "[engram_nvme] WARN: registered-file read "
                                 "failed its self-test; using normal fds\n");
            }
        }
        if (fixed_bufs) {
            er = same(qd - 1, true, fixed_files);
            if (er < 0) return ring_failed(er);
            if (er == 0) {
                drop_bufs();
                if (first_time(warned_bufs))
                    std::fprintf(stderr,
                                 "[engram_nvme] WARN: IORING_OP_READ_FIXED "
                                 "failed its self-test; using IORING_OP_READ\n");
            }
        }
        return true;
    }

    void loop() {
        if (cpu >= 0) {
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(cpu, &s);
            pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
        }
        const uint32_t max_pf_inflight =
            std::max<uint32_t>(1u, (uint32_t)(inflight.size() / 2));
        auto drain_end = std::chrono::steady_clock::time_point::max();
        bool wake_armed = false;
        bool busy = false;
        for (;;) {
            // More background work is queued: let a blocked caller in first.
            if (busy) yield_to_urgent();
            unsigned wait_n = 0;
            bool draining = false;
            {
                UrgentLock g(*this);
                draining = stop;
                if (draining) {
                    if (free_slots.size() == inflight.size()) break;
                    const auto now = std::chrono::steady_clock::now();
                    if (drain_end == std::chrono::steady_clock::time_point::max())
                        drain_end = now + std::chrono::milliseconds(CLOSE_DRAIN_TIMEOUT_MS);
                    if (now >= drain_end) {
                        fatal_locked(-ETIMEDOUT, "close waiting for outstanding reads");
                        return;
                    }
                }
                if (!wake_armed) wake_armed = arm_wake();
                busy = pump_locked(max_pf_inflight);
                // Without an armed wake-up nothing would end a blocking wait.
                if (!wake_armed) busy = true;
                if (!busy && !draining) wait_n = wait_target_locked();
            }
            // One call submits everything pump_locked queued and sleeps for
            // wait_n completions; every completion that is ready by then is
            // reaped below under one hold of mu.
            const int er =
                ring.enter(wait_n, wait_n > 1 ? CQ_BATCH_WAIT_US : 0);
            io_enters.store(ring.syscalls, std::memory_order_relaxed);
            if (er < 0 && er != -EBUSY && er != -EAGAIN) {
                UrgentLock g(*this);
                fatal_locked(er, "io_uring_enter");
                return;
            }
            unsigned head = *ring.cq_head;
            const unsigned tail =
                __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
            if (head == tail) {
                if (draining) usleep(200);
                continue;
            }
            io_cqes.fetch_add(tail - head, std::memory_order_relaxed);
            UrgentLock g(*this);
            for (; head != tail; ++head) {
                const io_uring_cqe& c = ring.cqes[head & *ring.cq_mask];
                if (c.user_data == WAKE_TAG) {
                    uint64_t v;
                    while (read(efd, &v, sizeof(v)) == (ssize_t)sizeof(v)) {
                    }
                    wake_armed = false;  // one-shot poll: re-armed next turn
                    continue;
                }
                if (c.user_data >= inflight.size()) {
                    fatal_locked(-EPROTO, "io_uring completion for unknown slot");
                    return;
                }
                finish_locked((uint32_t)c.user_data, c.res);
            }
            __atomic_store_n(ring.cq_head, head, __ATOMIC_RELEASE);
        }
    }

    // Reads num_tokens x part_heads packed 264-byte records into `dst`.
    // Returns 0, or a negative errno; a failure is also left in last_rc.
    int read_sync_i32(int t, const int32_t* ids_i32, size_t num_tokens,
                      size_t part_heads, size_t valid_heads, uint8_t* dst) {
        CallGuard guard(active_calls);
        if (t < 0 || (size_t)t >= tables.size())
            return reject(-EINVAL, "read: bad table index");
        if (!valid_buffers(ids_i32, num_tokens, part_heads, valid_heads, dst))
            return reject(-EINVAL, "read: invalid dimensions or buffers");
        const size_t total_out_rows = num_tokens * part_heads;
        if (total_out_rows == 0) return 0;
        Table& T = tables[(size_t)t];
        const uint64_t A = align;
        const bool has_scale_ram = !T.scale_ram.empty();
        const bool has_cache = T.cache.enabled();
        const bool per_head_ranges = (T.ranges.size() >= valid_heads);

        // 1. Plan, no lock: range checks, zero rows, in-RAM scales.
        struct Want {
            uint64_t at;
            uint8_t* dst;
            uint64_t row;  // NO_ROW = not cacheable
            uint32_t len;
        };
        std::vector<Want> wants;
        wants.reserve(num_tokens * std::min(part_heads, valid_heads) *
                      (has_scale_ram ? 1 : 2));
        uint64_t zero_rows = 0;
        for (size_t tok = 0; tok < num_tokens; ++tok) {
            const int32_t* tok_ids = valid_heads ? ids_i32 + tok * valid_heads : nullptr;
            for (size_t h = 0; h < part_heads; ++h) {
                uint8_t* d = dst + (tok * part_heads + h) * RECORD_BYTES;
                if (h >= valid_heads) {
                    std::memset(d, 0, RECORD_BYTES);
                    ++zero_rows;
                    continue;
                }
                const int64_t g = (int64_t)tok_ids[h];
                const HeadRange& R =
                    per_head_ranges ? T.ranges[h] : T.ranges[0];
                if (g < (int64_t)R.start || g >= (int64_t)R.end ||
                    (uint64_t)g >= T.total_rows) {
                    std::memset(d, 0, RECORD_BYTES);
                    ++zero_rows;
                    continue;
                }
                const uint64_t ug = (uint64_t)g;
                if (has_scale_ram) {
                    const uint64_t local = R.local_scale_off + (ug - R.start);
                    std::memcpy(d + VALUE_BYTES,
                                T.scale_ram.data() + local * SCALE_BYTES,
                                SCALE_BYTES);
                } else {
                    wants.push_back(Want{T.scale_off + ug * SCALE_BYTES,
                                         d + VALUE_BYTES, NO_ROW, SCALE_BYTES});
                }
                wants.push_back(Want{T.weight_off + ug * VALUE_BYTES, d,
                                     has_cache ? ug : NO_ROW, VALUE_BYTES});
            }
        }

        // 2. RowCache, under mu: serve resident rows, keep the misses.
        uint64_t id = 0;
        {
            UrgentLock g(*this);
            ++st.tickets;
            st.rows += total_out_rows;
            st.zero_rows += zero_rows;
            if (fatal_io_error) return fatal_rc;
            if (stop) return -ECANCELED;
            if (has_cache) {
                size_t keep = 0;
                for (size_t i = 0; i < wants.size(); ++i) {
                    const Want w = wants[i];
                    if (w.row != NO_ROW && T.cache.lookup(w.row, w.dst)) {
                        ++st.cache_hits;
                        continue;
                    }
                    wants[keep++] = w;
                }
                wants.resize(keep);
            }
            if (wants.empty()) return 0;
            id = next_ticket++;
        }

        // 3. Span grouping, no lock: sorted by file offset, the wants of one
        //    aligned span are adjacent and the jobs come out in offset order.
        std::sort(wants.begin(), wants.end(),
                  [](const Want& a, const Want& b) { return a.at < b.at; });
        std::vector<Job> jobs;
        for (const Want& w : wants) {
            const uint64_t first = (w.at / A) * A;
            const uint64_t end = w.at + w.len;
            const uint64_t span = ((end + A - 1) / A) * A - first;
            // A span larger than a slot buffer must never reach the kernel:
            // fail the whole read before anything is queued.
            if (span > span_max) return reject(-EOVERFLOW, "span too large");
            if (jobs.empty() || jobs.back().off != first) {
                jobs.emplace_back();
                Job& j = jobs.back();
                j.table = t;
                j.off = first;
                j.ticket = id;
            }
            Job& j = jobs.back();
            j.len = std::max(j.len, (uint32_t)span);
            j.need = std::max(j.need, (uint32_t)(end - first));
            j.pieces.push_back(
                Piece{(uint32_t)(w.at - first), w.len, w.dst, w.row, id});
        }

        // 4. Enqueue under mu, wake the worker.
        UrgentLock g(*this);
        std::unique_lock<std::mutex>& lk = g.lk;
        if (fatal_io_error) return fatal_rc;
        if (stop) return -ECANCELED;
        if (jobs.size() > UINT32_MAX) return -EOVERFLOW;
        TicketState& ts = tickets[id];
        ts.remaining = (uint32_t)jobs.size();
        try {
            demand_queue.insert(demand_queue.end(),
                                std::make_move_iterator(jobs.begin()),
                                std::make_move_iterator(jobs.end()));
        } catch (...) {
            tickets.erase(id);  // nothing was queued
            note_error_locked(-ENOMEM, "read: out of memory");
            return -ENOMEM;
        }
        lk.unlock();
        wake();

        // 5. Wait: a short spin on the lock-free ring, then sleep on the
        //    ticket itself. Completion, a worker failure and close all bring
        //    `remaining` to 0 and notify, so this wait always ends.
        const double t0 = now_us();
        while (!done(id) && (now_us() - t0) < 2000.0) cpu_relax();
        mu_waiters.fetch_add(1, std::memory_order_acq_rel);
        lk.lock();
        mu_waiters.fetch_sub(1, std::memory_order_acq_rel);
        cv_done.wait(lk, [&] { return ts.remaining == 0; });
        const int rc = ts.error ? (ts.rc != 0 ? ts.rc : -EIO) : 0;
        tickets.erase(id);
        return rc;
    }

    // Advisory: warms the RowCache for rows a later read will ask for. Never
    // blocks on I/O and never delays a demand read; the newest batch replaces
    // an older one that is still queued.
    int prefetch_i32(int t, const int32_t* ids_i32, size_t num_tokens,
                     size_t valid_heads) {
        CallGuard guard(active_calls);
        if (t < 0 || (size_t)t >= tables.size()) return -EINVAL;
        Table& T = tables[(size_t)t];
        if (!T.cache.enabled() || ids_i32 == nullptr || num_tokens == 0 ||
            valid_heads == 0)
            return 0;
        const uint64_t A = align;
        const bool per_head_ranges = (T.ranges.size() >= valid_heads);

        // 1. No lock: range checks, then sort + dedupe the rows.
        std::vector<uint64_t> rows;
        if (num_tokens > PTRDIFF_MAX / sizeof(int32_t) / valid_heads) return -EINVAL;
        rows.reserve(num_tokens * valid_heads);
        for (size_t tok = 0; tok < num_tokens; ++tok) {
            const int32_t* tok_ids = valid_heads ? ids_i32 + tok * valid_heads : nullptr;
            for (size_t h = 0; h < valid_heads; ++h) {
                const int64_t g = (int64_t)tok_ids[h];
                const HeadRange& R =
                    per_head_ranges ? T.ranges[h] : T.ranges[0];
                if (g < (int64_t)R.start || g >= (int64_t)R.end ||
                    (uint64_t)g >= T.total_rows) {
                    continue;
                }
                rows.push_back((uint64_t)g);
            }
        }
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());

        // 2. Under mu in short holds: drop rows that are already resident.
        size_t keep = 0;
        for (size_t i = 0; i < rows.size();) {
            yield_to_urgent();
            std::lock_guard<std::mutex> lk(mu);
            if (fatal_io_error) return fatal_rc;
            if (stop) return -ECANCELED;
            const size_t e = std::min(rows.size(), i + PREFETCH_PROBE_CHUNK);
            for (; i < e; ++i) {
                if (!T.cache.touch(rows[i])) rows[keep++] = rows[i];
            }
        }
        rows.resize(keep);
        if (rows.empty()) return 0;

        // 3. No lock: rows are sorted, so one pass groups them into spans.
        std::deque<Job> batch;
        for (uint64_t ug : rows) {
            const uint64_t at = T.weight_off + ug * VALUE_BYTES;
            const uint64_t first = (at / A) * A;
            const uint64_t end = at + VALUE_BYTES;
            const uint64_t span = ((end + A - 1) / A) * A - first;
            if (span > span_max) continue;
            if (batch.empty() || batch.back().off != first) {
                if (batch.size() >= PREFETCH_QUEUE_MAX) break;
                batch.emplace_back();
                Job& j = batch.back();
                j.table = t;
                j.off = first;
            }
            Job& j = batch.back();
            j.len = std::max(j.len, (uint32_t)span);
            j.need = std::max(j.need, (uint32_t)(end - first));
            j.pieces.push_back(
                Piece{(uint32_t)(at - first), VALUE_BYTES, nullptr, ug, 0});
        }
        if (batch.empty()) return 0;

        // 4. Under mu: swap the batch in. Demand jobs are not touched, and the
        //    superseded batch is destroyed after the lock is released.
        yield_to_urgent();
        {
            std::lock_guard<std::mutex> lk(mu);
            if (fatal_io_error) return fatal_rc;
            if (stop) return -ECANCELED;
            prefetch_queue.swap(batch);
        }
        wake();
        return 0;
    }
};

typedef void (*CUhostFn_t)(void* userData);
typedef int (*cuLaunchHostFunc_fn)(void* hStream, CUhostFn_t fn,
                                   void* userData);
// CUresult cuStreamIsCapturing(CUstream, CUstreamCaptureStatus*); status 0 is
// CU_STREAM_CAPTURE_STATUS_NONE.
typedef int (*cuStreamIsCapturing_fn)(void* hStream, int* captureStatus);

struct CudaApi {
    cuLaunchHostFunc_fn launch_host_func = nullptr;
    cuStreamIsCapturing_fn stream_is_capturing = nullptr;
};

const CudaApi& cuda_api() {
    static const CudaApi api = []() -> CudaApi {
        CudaApi a;
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return a;
        a.launch_host_func = (cuLaunchHostFunc_fn)dlsym(h, "cuLaunchHostFunc");
        a.stream_is_capturing =
            (cuStreamIsCapturing_fn)dlsym(h, "cuStreamIsCapturing");
        return a;
    }();
    return api;
}

struct HostCallCtx {
    Reader* reader;
    int table_idx;
    const int32_t* ids_i32;
    size_t num_tokens;
    size_t part_heads;
    size_t valid_heads;
    uint8_t* dst_packed;
    std::atomic<int> last_rc;
};

// Persistent host node: may be captured into a CUDA graph and replayed, so it
// owns nothing and frees nothing. On failure the rows are zeroed and the rc is
// left where the Python side looks before its next step (es_last_rc_v2).
void host_read_callback(void* user_data) {
    auto* ctx = static_cast<HostCallCtx*>(user_data);
    Reader* R = ctx->reader;
    CallGuard guard(R->active_calls);
    int rc;
    try {
        rc = R->read_sync_i32(ctx->table_idx, ctx->ids_i32, ctx->num_tokens,
                              ctx->part_heads, ctx->valid_heads,
                              ctx->dst_packed);
    } catch (...) {
        rc = R->reject(-ENOMEM, "read: out of memory");
    }
    if (rc != 0) {
        std::memset(ctx->dst_packed, 0,
                    ctx->num_tokens * ctx->part_heads * RECORD_BYTES);
        // Runs on the CUDA driver's callback thread: nothing here may throw.
        char msg[192];
        R->error_text_into(msg, sizeof(msg));
        std::fprintf(stderr,
                     "[engram_nvme] ERROR: host_read_callback failed rc=%d (%s)\n",
                     rc, msg);
    }
    ctx->last_rc.store(rc, std::memory_order_release);
}

struct RamCallCtx {
    const uint8_t* weight_ptr;
    int64_t weight_stride;
    const uint8_t* scale_ptr;
    int64_t scale_stride;
    int64_t vocab_start;
    int64_t vocab_end;
    const int32_t* ids_i32;
    size_t num_tokens;
    size_t part_heads;
    size_t valid_heads;
    uint8_t* dst_packed;
};

void ram_gather_callback(void* user_data) {
    auto* c = static_cast<RamCallCtx*>(user_data);
    const uint8_t* w_base = c->weight_ptr;
    const uint8_t* s_base = c->scale_ptr;
    const int64_t w_stride = c->weight_stride;
    const int64_t s_stride = c->scale_stride;
    const int64_t v_start = c->vocab_start;
    const int64_t v_end = c->vocab_end;
    const size_t n_tok = c->num_tokens;
    const size_t p_h = c->part_heads;
    const size_t v_h = c->valid_heads;
    const bool packed_264 =
        (w_stride == RECORD_BYTES && s_stride == RECORD_BYTES &&
         s_base == w_base + VALUE_BYTES);

    const size_t total_valid = n_tok * v_h;
    constexpr size_t PF = 8;

    if (p_h == v_h) {
        const int32_t* ids = c->ids_i32;
        uint8_t* dst = c->dst_packed;
        for (size_t i = 0; i < total_valid; ++i) {
            if (i + PF < total_valid) {
                const int64_t pg = (int64_t)ids[i + PF];
                if (pg >= v_start && pg < v_end) {
                    const int64_t pl = pg - v_start;
                    __builtin_prefetch(w_base + pl * w_stride, 0, 1);
                    __builtin_prefetch(w_base + pl * w_stride + 64, 0, 1);
                    __builtin_prefetch(w_base + pl * w_stride + 128, 0, 1);
                    __builtin_prefetch(w_base + pl * w_stride + 192, 0, 1);
                    if (!packed_264) {
                        __builtin_prefetch(s_base + pl * s_stride, 0, 1);
                    }
                }
            }
            uint8_t* d = dst + i * RECORD_BYTES;
            const int64_t g = (int64_t)ids[i];
            if (g < v_start || g >= v_end) {
                std::memset(d, 0, RECORD_BYTES);
            } else {
                const int64_t local = g - v_start;
                if (packed_264) {
                    std::memcpy(d, w_base + local * RECORD_BYTES, RECORD_BYTES);
                } else {
                    std::memcpy(d, w_base + local * w_stride, VALUE_BYTES);
                    std::memcpy(d + VALUE_BYTES, s_base + local * s_stride,
                                SCALE_BYTES);
                }
            }
        }
        return;
    }

    for (size_t tok = 0; tok < n_tok; ++tok) {
        const int32_t* tok_ids = v_h ? c->ids_i32 + tok * v_h : nullptr;
        for (size_t h = 0; h < p_h; ++h) {
            uint8_t* d = c->dst_packed + (tok * p_h + h) * RECORD_BYTES;
            if (h >= v_h) {
                std::memset(d, 0, RECORD_BYTES);
                continue;
            }
            const int64_t g = (int64_t)tok_ids[h];
            if (g < v_start || g >= v_end) {
                std::memset(d, 0, RECORD_BYTES);
            } else {
                const int64_t local = g - v_start;
                if (packed_264) {
                    std::memcpy(d, w_base + local * RECORD_BYTES, RECORD_BYTES);
                } else {
                    std::memcpy(d, w_base + local * w_stride, VALUE_BYTES);
                    std::memcpy(d + VALUE_BYTES, s_base + local * s_stride,
                                SCALE_BYTES);
                }
            }
        }
    }
}

// One-shot host function for es_launch_prefetch_cb: owns its ctx and frees it.
// It must never become a graph node (see es_launch_prefetch_cb).
struct PrefetchCallCtx {
    Reader* reader;
    int table_idx;
    size_t num_tokens;
    size_t valid_heads;
    std::vector<int32_t> ids;
};

void host_prefetch_callback(void* user_data) {
    auto* ctx = static_cast<PrefetchCallCtx*>(user_data);
    Reader* R = ctx->reader;
    try {
        R->prefetch_i32(ctx->table_idx, ctx->ids.data(), ctx->num_tokens,
                        ctx->valid_heads);
    } catch (...) {
        // advisory: an allocation failure only costs the warm-up
    }
    delete ctx;
    // Last access to the Reader: es_close_v2 may free it once this drops to 0.
    R->active_callbacks.fetch_sub(1);
}

}  // namespace

extern "C" {

void* es_open_v3(const char* path, unsigned long long weight_off,
                 unsigned long long scale_off, unsigned long long total_rows,
                 int n_ranges, const unsigned long long* range_starts,
                 const unsigned long long* range_ends, int scale_in_ram,
                 unsigned cache_mb, unsigned qd, unsigned align, int cpu) {
    if (!path || n_ranges <= 0 || !range_starts || !range_ends) return nullptr;
    // O_DIRECT needs a power-of-2 block size; io_uring caps a ring at 32768
    // entries and the ring is sized to qd + 8.
    if (qd == 0 || qd > 32760 || align == 0 || (align & (align - 1)) != 0 ||
        align > (1u << 20)) {
        std::fprintf(stderr, "es_open_v3: invalid qd=%u align=%u\n", qd, align);
        return nullptr;
    }
    if (weight_off > INT64_MAX || scale_off > INT64_MAX ||
        total_rows > (INT64_MAX - weight_off) / VALUE_BYTES ||
        total_rows > (INT64_MAX - scale_off) / SCALE_BYTES) return nullptr;
    Reader* r = nullptr;
    int bfd = -1;
    const auto fail = [&]() -> void* {
        if (bfd >= 0) ::close(bfd);
        if (r) {
            r->ring.destroy();
            if (r->efd >= 0) ::close(r->efd);
            free(r->slab);
            for (int f : r->fds) ::close(f);
            delete r;
        }
        return nullptr;
    };
    try {
        r = new Reader;
        for (auto& d : r->done_ring) d.store(0);
        // O_CLOEXEC: a worker keeps exec'ing helpers after model load (Triton
        // runs ptxas per new kernel); the shard fd must not leak into them.
        r->fds.reserve(1);
        int fd = ::open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            std::fprintf(stderr, "es_open_v3 %s: %s\n", path,
                         std::strerror(errno));
            return fail();
        }
        r->fds.push_back(fd);

        r->tables.emplace_back();
        Table& T = r->tables.back();
        T.fd = fd;
        T.weight_off = weight_off;
        T.scale_off = scale_off;
        T.total_rows = total_rows;
        uint64_t total_owned = 0;
        T.ranges.reserve((size_t)n_ranges);
        for (int i = 0; i < n_ranges; ++i) {
            HeadRange hr;
            hr.start = range_starts[i];
            hr.end = range_ends[i];
            hr.local_scale_off = total_owned;
            if (hr.start > hr.end || hr.end > total_rows ||
                hr.end - hr.start > SIZE_MAX / SCALE_BYTES - total_owned)
                return fail();
            total_owned += hr.end - hr.start;
            T.ranges.push_back(hr);
        }
        if (scale_in_ram && total_owned > 0) {
            bfd = ::open(path, O_RDONLY | O_CLOEXEC);
            if (bfd < 0) {
                std::fprintf(stderr, "es_open_v3 scale open %s: %s\n", path,
                             std::strerror(errno));
                return fail();
            }
            T.scale_ram.resize((size_t)total_owned * SCALE_BYTES);
            for (const HeadRange& hr : T.ranges) {
                if (hr.end <= hr.start) continue;
                const size_t nbytes = (size_t)(hr.end - hr.start) * SCALE_BYTES;
                const uint64_t foff = T.scale_off + hr.start * SCALE_BYTES;
                bool ok = pread_all(
                    bfd, T.scale_ram.data() + hr.local_scale_off * SCALE_BYTES,
                    nbytes, foff);
                posix_fadvise(bfd, (off_t)foff, (off_t)nbytes,
                              POSIX_FADV_DONTNEED);
                if (!ok) {
                    std::fprintf(stderr, "es_open_v3 scale pread failed %s\n",
                                 path);
                    return fail();
                }
            }
            ::close(bfd);
            bfd = -1;
        }
        if (cache_mb > 0) {
            T.cache.init_mb(cache_mb);
        }

        r->align = align;
        r->cpu = cpu;
        r->span_max = 2 * align + ((VALUE_BYTES + align - 1) / align) * align;
        unsigned entries = 64;
        while (entries < qd + 8) entries <<= 1;
        std::string err;
        if (!r->ring.init(entries, err)) {
            std::fprintf(stderr, "es_open_v3: %s\n", err.c_str());
            return fail();
        }
        r->efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (r->efd < 0) {
            std::fprintf(stderr, "es_open_v3 eventfd: %s\n",
                         std::strerror(errno));
            return fail();
        }
        r->slab = (uint8_t*)alloc_aligned((size_t)qd * r->span_max);
        if (!r->slab) {
            std::fprintf(stderr, "es_open_v3: slab allocation failed\n");
            return fail();
        }
        r->inflight.assign(qd, Job{});
        r->free_slots.reserve(qd);
        for (uint32_t s = qd; s-- > 0;) r->free_slots.push_back(s);
        // Kernel fast paths. Each is optional: whatever fails to register or
        // to pass the self-test stays off and the plain path is used.
        if (env_on("HDLAB_ENGRAM_FIXED_FILE")) r->register_fds();
        if (env_on("HDLAB_ENGRAM_FIXED_BUF")) r->register_slab(qd);
        if (!r->verify_fixed_io(qd, err)) {
            std::fprintf(stderr, "es_open_v3: %s\n", err.c_str());
            return fail();
        }
        // A batched wait has to be bounded in time, which needs EXT_ARG.
        uint32_t batch = std::min<uint32_t>(CQ_BATCH_MAX, qd / 8);
        if (const char* v = std::getenv("HDLAB_ENGRAM_CQ_BATCH"))
            batch = (uint32_t)std::min<unsigned long>(
                std::strtoul(v, nullptr, 10), qd);
        r->wait_batch = r->ring.ext_arg ? std::max<uint32_t>(1, batch) : 1;
        std::fprintf(stderr,
                     "[engram_nvme] io_uring: read_fixed=%s fixed_file=%s "
                     "cq_batch=%u (qd=%u align=%u)\n",
                     r->fixed_bufs ? "on" : "off",
                     r->fixed_files ? "on" : "off", r->wait_batch, qd, align);
        r->worker = std::thread([r] {
            try {
                r->loop();
            } catch (...) {
                std::lock_guard<std::mutex> lk(r->mu);
                r->fatal_locked(-ENOMEM, "worker exception");
            }
        });
        return r;
    } catch (...) {
        std::fprintf(stderr, "es_open_v3: out of memory or thread start failed\n");
        return fail();
    }
}

void* es_open_v2(int n_tables, const char** paths,
                 const unsigned long long* weight_off,
                 const unsigned long long* scale_off,
                 const unsigned long long* total_rows,
                 const unsigned long long* vocab_start,
                 const unsigned long long* vocab_end,
                 int scale_in_ram, unsigned cache_mb_per_table,
                 unsigned qd, unsigned align, int cpu) {
    if (n_tables != 1 || !paths || !weight_off || !scale_off || !total_rows ||
        !vocab_start || !vocab_end)
        return nullptr;
    return es_open_v3(paths[0], weight_off[0], scale_off[0], total_rows[0], 1,
                      &vocab_start[0], &vocab_end[0], scale_in_ram,
                      cache_mb_per_table, qd, align, cpu);
}

void* es_make_ctx(void* reader, int table_idx, const int32_t* ids_i32,
                  size_t num_tokens, size_t part_heads, size_t valid_heads,
                  uint8_t* dst_packed) {
    // nothrow: a C++ exception must not cross the C ABI into ctypes. A null
    // ctx is rejected by es_launch_host_cb, so the caller sees the failure.
    if (!reader || !valid_buffers(ids_i32, num_tokens, part_heads, valid_heads, dst_packed))
        return nullptr;
    auto* c = new (std::nothrow) HostCallCtx;
    if (!c) return nullptr;
    c->reader = static_cast<Reader*>(reader);
    c->table_idx = table_idx;
    c->ids_i32 = ids_i32;
    c->num_tokens = num_tokens;
    c->part_heads = part_heads;
    c->valid_heads = valid_heads;
    c->dst_packed = dst_packed;
    c->last_rc.store(0, std::memory_order_relaxed);
    return c;
}

void es_free_ctx(void* ctx) { delete static_cast<HostCallCtx*>(ctx); }

void* es_make_ram_ctx(const void* weight_ptr, long long weight_stride,
                      const void* scale_ptr, long long scale_stride,
                      long long vocab_start, long long vocab_end,
                      const int32_t* ids_i32, size_t num_tokens,
                      size_t part_heads, size_t valid_heads,
                      uint8_t* dst_packed) {
    if (!valid_buffers(ids_i32, num_tokens, part_heads, valid_heads, dst_packed) ||
        !weight_ptr || !scale_ptr || weight_stride < VALUE_BYTES ||
        scale_stride < SCALE_BYTES || vocab_start < 0 || vocab_end < vocab_start ||
        vocab_end - vocab_start > INT64_MAX / std::max(weight_stride, scale_stride))
        return nullptr;
    auto* c = new (std::nothrow) RamCallCtx;
    if (!c) return nullptr;
    c->weight_ptr = static_cast<const uint8_t*>(weight_ptr);
    c->weight_stride = (int64_t)weight_stride;
    c->scale_ptr = static_cast<const uint8_t*>(scale_ptr);
    c->scale_stride = (int64_t)scale_stride;
    c->vocab_start = (int64_t)vocab_start;
    c->vocab_end = (int64_t)vocab_end;
    c->ids_i32 = ids_i32;
    c->num_tokens = num_tokens;
    c->part_heads = part_heads;
    c->valid_heads = valid_heads;
    c->dst_packed = dst_packed;
    return c;
}

void es_free_ram_ctx(void* ctx) { delete static_cast<RamCallCtx*>(ctx); }

int es_launch_ram_cb(void* cu_stream, void* ctx) {
    auto fn = cuda_api().launch_host_func;
    if (!fn) return -999;
    if (!ctx) return -EINVAL;  // the callback would dereference it
    return fn(cu_stream, ram_gather_callback, ctx);
}

int es_launch_host_cb(void* cu_stream, void* ctx) {
    auto fn = cuda_api().launch_host_func;
    if (!fn) return -999;
    if (!ctx) return -EINVAL;  // the callback would dereference it
    return fn(cu_stream, host_read_callback, ctx);
}

int es_host_ctx_last_rc(void* ctx) {
    if (!ctx) return 0;
    return static_cast<HostCallCtx*>(ctx)->last_rc.load(std::memory_order_acquire);
}

// First read failure on this reader since it was opened (or last cleared), as
// a negative errno; 0 when every read so far succeeded. Lock-free, so it is
// cheap enough to poll before every step. A host-node read fails after the
// call that launched it has returned, which makes this the only place such a
// failure can be seen.
int es_last_rc_v2(void* reader) {
    if (!reader) return 0;
    return static_cast<Reader*>(reader)->last_rc.load(
        std::memory_order_acquire);
}

// Returns the recorded failure and resets it. A fatal worker failure is
// permanent: it is returned but never cleared.
int es_clear_last_rc_v2(void* reader) {
    if (!reader) return 0;
    auto* R = static_cast<Reader*>(reader);
    std::lock_guard<std::mutex> lk(R->mu);
    if (R->fatal_io_error) return R->fatal_rc;
    R->error.clear();
    return R->last_rc.exchange(0, std::memory_order_acq_rel);
}

// Copies the text that goes with es_last_rc_v2 into buf (always terminated);
// returns the length of the full message.
int es_last_error_v2(void* reader, char* buf, size_t buf_len) {
    if (!reader) {
        if (buf && buf_len > 0) buf[0] = '\0';
        return 0;
    }
    return (int)static_cast<Reader*>(reader)->error_text_into(buf, buf_len);
}

// out[0] = row capacity, out[1] = rows resident, out[2] = bytes reserved.
void es_cache_info_v2(void* reader, unsigned long long* out) {
    if (!out) return;
    out[0] = out[1] = out[2] = 0;
    if (!reader) return;
    auto* R = static_cast<Reader*>(reader);
    std::lock_guard<std::mutex> lk(R->mu);
    for (const Table& T : R->tables) {
        out[0] += T.cache.capacity;
        out[1] += T.cache.used;
        out[2] += T.cache.reserved_bytes();
    }
}

int es_prefetch_i32(void* reader, int table_idx, const int32_t* ids_i32,
                    size_t num_tokens, size_t valid_heads) {
    if (!reader) return -EINVAL;
    try {
        return static_cast<Reader*>(reader)->prefetch_i32(
            table_idx, ids_i32, num_tokens, valid_heads);
    } catch (...) {
        return -ENOMEM;
    }
}

// Schedules a one-shot prefetch on `cu_stream`. Returns 0 when scheduled or
// when there was nothing safe to schedule, else the CUDA error.
int es_launch_prefetch_cb(void* cu_stream, void* reader, int table_idx,
                          const int32_t* ids_i32, size_t num_tokens,
                          size_t valid_heads) {
    const CudaApi& cu = cuda_api();
    if (!cu.launch_host_func) return -999;
    if (!reader || !ids_i32 || num_tokens == 0 || valid_heads == 0) return 0;
    if (num_tokens > PTRDIFF_MAX / sizeof(int32_t) / valid_heads) return -EINVAL;
    // A host function launched on a capturing stream becomes a graph node and
    // runs again on every replay; this one frees its ctx the first time. So it
    // goes only onto a stream that is known not to be capturing.
    if (!cu.stream_is_capturing) return 0;
    int capture_status = 0;
    const int crc = cu.stream_is_capturing(cu_stream, &capture_status);
    if (crc != 0) return crc;
    if (capture_status != 0) return 0;

    auto* R = static_cast<Reader*>(reader);
    // Count first, then look at `closing` (es_close_v2 sets `closing`, then
    // reads the count): one of the two always sees the other.
    R->active_callbacks.fetch_add(1);
    if (R->closing.load()) {
        R->active_callbacks.fetch_sub(1);
        return 0;
    }
    PrefetchCallCtx* ctx = nullptr;
    try {
        ctx = new PrefetchCallCtx;
        ctx->reader = R;
        ctx->table_idx = table_idx;
        ctx->num_tokens = num_tokens;
        ctx->valid_heads = valid_heads;
        ctx->ids.assign(ids_i32, ids_i32 + num_tokens * valid_heads);
    } catch (...) {
        delete ctx;
        R->active_callbacks.fetch_sub(1);
        return 0;
    }
    // Re-check capture status immediately before launch to close the copy window.
    if (cu.stream_is_capturing(cu_stream, &capture_status) != 0 || capture_status != 0) {
        delete ctx;
        R->active_callbacks.fetch_sub(1);
        return 0;
    }
    const int rc = cu.launch_host_func(cu_stream, host_prefetch_callback, ctx);
    if (rc != 0) {
        delete ctx;
        R->active_callbacks.fetch_sub(1);
    }
    return rc;
}

int es_read_sync_i32(void* reader, int table_idx, const int32_t* ids_i32,
                     size_t num_tokens, size_t part_heads, size_t valid_heads,
                     uint8_t* dst_packed) {
    if (!reader) return -EINVAL;
    auto* R = static_cast<Reader*>(reader);
    CallGuard guard(R->active_calls);
    try {
        return R->read_sync_i32(table_idx, ids_i32, num_tokens, part_heads,
                                valid_heads, dst_packed);
    } catch (...) {
        return R->reject(-ENOMEM, "read: out of memory");
    }
}

void es_stats_v2(void* reader, double* out, int reset) {
    if (!out) return;
    if (!reader) {
        for (int i = 0; i < 8; ++i) out[i] = 0;
        return;
    }
    auto* R = static_cast<Reader*>(reader);
    std::lock_guard<std::mutex> lk(R->mu);
    const Stats& s = R->st;
    out[0] = (double)s.tickets;
    out[1] = (double)s.rows;
    out[2] = (double)s.zero_rows;
    out[3] = (double)s.cache_hits;
    out[4] = (double)s.reads;
    out[5] = (double)s.bytes;
    out[6] = s.read_us_sum;
    out[7] = s.read_us_max;
    if (reset) R->st = Stats{};
}

// The I/O path this reader runs on, for logs and A/B runs.
// out[0] = bit 0: reads are IORING_OP_READ_FIXED on the registered slab,
//          bit 1: SQEs use the registered file table;
// out[1] = completions per backlogged wait (1 = wake per completion);
// out[2] = io_uring_enter calls so far; out[3] = completions reaped so far.
void es_io_info_v2(void* reader, unsigned long long* out) {
    if (!out) return;
    out[0] = out[1] = out[2] = out[3] = 0;
    if (!reader) return;
    auto* R = static_cast<Reader*>(reader);
    out[0] = (R->fixed_bufs ? 1u : 0u) | (R->fixed_files ? 2u : 0u);
    out[1] = R->wait_batch;
    out[2] = R->io_enters.load(std::memory_order_relaxed);
    out[3] = R->io_cqes.load(std::memory_order_relaxed);
}

// Caller contract: no new call may enter the reader once this starts, and no
// persistent host node (an es_make_ctx ctx launched with es_launch_host_cb,
// possibly captured in a CUDA graph) may run again: such a node is counted
// only while it runs, so a replay after close would use a freed Reader.
// Destroy the graphs and synchronize their streams before closing. The vLLM
// patch therefore keeps readers for the whole process lifetime and lets exit
// reclaim the ring, fds, slab and worker thread.
void es_close_v2(void* reader) {
    if (!reader) return;
    auto* R = static_cast<Reader*>(reader);
    R->closing.store(true);
    {
        std::lock_guard<std::mutex> lk(R->mu);
        R->stop = true;
        R->demand_queue.clear();
        R->prefetch_queue.clear();
        // Nobody may stay asleep on a handle that is going away.
        R->abort_all_locked(-ECANCELED);
    }
    if (R->worker.joinable()) {
        R->wake();
        // Returns once every submitted read has completed, or at once if the
        // worker already left on a fatal error.
        R->worker.join();
    }
    // Scheduled prefetch callbacks and calls still inside the Reader hold a
    // pointer to it. Wait for them; if a stream never runs its callback, keep
    // the Reader alive instead of freeing it under that callback.
    bool drained = false;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(CLOSE_DRAIN_TIMEOUT_MS);
    for (;;) {
        if (R->active_callbacks.load() == 0 && R->active_calls.load() == 0) {
            drained = true;
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) break;
        usleep(200);
    }
    bool io_quiesced;
    {
        std::lock_guard<std::mutex> lk(R->mu);
        io_quiesced = (R->free_slots.size() == R->inflight.size());
    }
    R->ring.destroy();
    for (int fd : R->fds) ::close(fd);
    R->fds.clear();
    // After a fatal worker exit the kernel may still own reads into the slab.
    if (io_quiesced) free(R->slab);
    R->slab = nullptr;
    if (!drained) {
        std::fprintf(stderr,
                     "[engram_nvme] WARN: es_close_v2: %d host callback(s) / "
                     "%d call(s) still outstanding; keeping the reader alive\n",
                     R->active_callbacks.load(), R->active_calls.load());
        return;  // the Reader and its eventfd stay valid for the stragglers
    }
    if (R->efd >= 0) ::close(R->efd);
    delete R;
}

}  // extern "C"
