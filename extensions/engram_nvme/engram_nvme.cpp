// SPDX-License-Identifier: Apache-2.0
// engram_nvme.cpp — DeepSeek-V4.1 Engram O_DIRECT + io_uring NVMe streaming engine
// with CUDA Graph Host Node (cuLaunchHostFunc), per-head bucket ranges (supports both
// contiguous and TP-interleaved head sharding), optional in-RAM scale slices (halves
// NVMe IOPS for ~0.72 GiB/rank), and optional direct-mapped hot-row cache.
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t VALUE_BYTES = 256;
constexpr uint32_t SCALE_BYTES = 8;
constexpr uint32_t RECORD_BYTES = 264;
constexpr uint64_t WAKE_TAG = ~0ull;
constexpr size_t DONE_RING = 1u << 14;

inline double now_us() {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int sys_setup(unsigned entries, io_uring_params* p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}
int sys_enter(int fd, unsigned submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, submit, min_complete, flags,
                        nullptr, 0);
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

    int enter(bool wait) {
        __atomic_store_n(sq_tail, local_tail, __ATOMIC_RELEASE);
        int r;
        do {
            r = sys_enter(fd, to_submit, wait ? 1 : 0,
                          wait ? IORING_ENTER_GETEVENTS : 0);
        } while (r < 0 && errno == EINTR);
        if (r >= 0) to_submit -= std::min<unsigned>(to_submit, (unsigned)r);
        return r;
    }
};

struct RowCache {
    struct Entry {
        uint64_t tag;  // (global_row + 1), 0 = empty
        uint8_t val[VALUE_BYTES];
    };
    Entry* slots = nullptr;
    size_t n_slots = 0;
    uint64_t mask = 0;

    ~RowCache() {
        if (slots && slots != MAP_FAILED) {
            munmap(slots, n_slots * sizeof(Entry));
        }
    }
    RowCache() = default;
    RowCache(const RowCache&) = delete;
    RowCache& operator=(const RowCache&) = delete;
    RowCache(RowCache&& o) noexcept
        : slots(o.slots), n_slots(o.n_slots), mask(o.mask) {
        o.slots = nullptr;
        o.n_slots = 0;
        o.mask = 0;
    }

    void init_mb(size_t mb) {
        if (mb == 0) return;
        size_t want = (mb * 1024ull * 1024ull) / sizeof(Entry);
        size_t n = 1;
        while ((n << 1) <= want) n <<= 1;
        if (n < 1024) return;
        void* p = mmap(nullptr, n * sizeof(Entry), PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return;
        slots = static_cast<Entry*>(p);
        n_slots = n;
        mask = n - 1;
    }

    inline bool enabled() const { return slots != nullptr; }

    inline size_t idx(uint64_t row) const {
        uint64_t h = row * 0x9e3779b97f4a7c15ULL;
        h ^= h >> 30;
        return (size_t)(h & mask);
    }

    inline bool lookup(uint64_t row, uint8_t* dst_val) const {
        if (!enabled()) return false;
        const Entry& e = slots[idx(row)];
        if (e.tag == row + 1) {
            std::memcpy(dst_val, e.val, VALUE_BYTES);
            return true;
        }
        return false;
    }

    inline void insert(uint64_t row, const uint8_t* src_val) {
        if (!enabled()) return;
        Entry& e = slots[idx(row)];
        e.tag = row + 1;
        std::memcpy(e.val, src_val, VALUE_BYTES);
    }
};

struct HeadRange {
    uint64_t start = 0;
    uint64_t end = 0;
    uint64_t local_scale_off = 0;
};

struct Piece {
    uint32_t in_span;
    uint32_t len;
    uint8_t* dst;
    uint64_t cache_row;
    int table_idx;
};

struct Job {
    int fd = -1;
    uint64_t off = 0;
    uint32_t len = 0;
    uint64_t ticket = 0;
    double t_submit = 0;
    std::vector<Piece> pieces;
};

struct TicketState {
    uint32_t pending = 0;
    bool error = false;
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

struct Reader {
    std::vector<int> fds;
    std::vector<Table> tables;
    uint32_t align = 512;
    uint32_t span_max = 0;
    Uring ring;
    int efd = -1;
    int cpu = -1;
    uint8_t* slab = nullptr;
    std::vector<Job> inflight;
    std::vector<uint32_t> free_slots;
    std::deque<Job> queue;
    std::thread worker;
    bool stop = false;
    std::string error;
    std::mutex mu;
    std::condition_variable cv_done;
    std::unordered_map<uint64_t, TicketState> tickets;
    std::atomic<uint64_t> done_ring[DONE_RING];
    uint64_t next_ticket = 1;
    Stats st;

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t)s * span_max; }

    void complete_locked(uint64_t id) {
        done_ring[id & (DONE_RING - 1)].store(id, std::memory_order_release);
    }

    void arm_wake() {
        io_uring_sqe* e = ring.get_sqe();
        e->opcode = IORING_OP_POLL_ADD;
        e->fd = efd;
        e->poll_events = POLLIN;
        e->user_data = WAKE_TAG;
    }

    void finish_locked(uint32_t slot, int res) {
        Job& j = inflight[slot];
        const double us = now_us() - j.t_submit;
        st.read_us_sum += us;
        st.read_us_max = std::max(st.read_us_max, us);
        auto it = tickets.find(j.ticket);
        bool bad = res < 0;
        if (!bad) {
            st.bytes += (uint64_t)res;
            for (const Piece& p : j.pieces) {
                if (p.in_span + p.len > (uint32_t)res) bad = true;
            }
        }
        if (bad) {
            error = res < 0
                        ? std::string("read failed: ") + std::strerror(-res)
                        : "short read";
            if (it != tickets.end()) it->second.error = true;
        } else {
            const uint8_t* buf = slot_buf(slot);
            for (const Piece& p : j.pieces) {
                std::memcpy(p.dst, buf + p.in_span, p.len);
                if (p.cache_row != ~0ull && p.len == VALUE_BYTES) {
                    tables[(size_t)p.table_idx].cache.insert(p.cache_row,
                                                             buf + p.in_span);
                }
            }
        }
        j.pieces.clear();
        free_slots.push_back(slot);
        if (it != tickets.end() && it->second.pending > 0 &&
            --it->second.pending == 0) {
            complete_locked(j.ticket);
            cv_done.notify_all();
        }
    }

    void loop() {
        if (cpu >= 0) {
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(cpu, &s);
            pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
        }
        arm_wake();
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (stop && free_slots.size() == inflight.size()) break;
                while (!queue.empty() && !free_slots.empty() &&
                       ring.sq_space() > 1) {
                    const uint32_t s = free_slots.back();
                    free_slots.pop_back();
                    inflight[s] = std::move(queue.front());
                    queue.pop_front();
                    Job& j = inflight[s];
                    io_uring_sqe* e = ring.get_sqe();
                    e->opcode = IORING_OP_READ;
                    e->fd = j.fd;
                    e->off = j.off;
                    e->addr = (uint64_t)(uintptr_t)slot_buf(s);
                    e->len = j.len;
                    e->user_data = s;
                    j.t_submit = now_us();
                    ++st.reads;
                }
            }
            if (ring.enter(true) < 0 && errno != EBUSY && errno != EAGAIN) {
                std::lock_guard<std::mutex> lk(mu);
                error = std::string("io_uring_enter: ") + std::strerror(errno);
                for (auto& kv : tickets) {
                    kv.second.error = true;
                    if (kv.second.pending) {
                        kv.second.pending = 0;
                        complete_locked(kv.first);
                    }
                }
                cv_done.notify_all();
                return;
            }
            unsigned head = *ring.cq_head;
            const unsigned tail =
                __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
            if (head == tail) continue;
            std::lock_guard<std::mutex> lk(mu);
            for (; head != tail; ++head) {
                const io_uring_cqe& c = ring.cqes[head & *ring.cq_mask];
                if (c.user_data == WAKE_TAG) {
                    uint64_t v;
                    while (read(efd, &v, sizeof(v)) == (ssize_t)sizeof(v)) {
                    }
                    arm_wake();
                    continue;
                }
                finish_locked((uint32_t)c.user_data, c.res);
            }
            __atomic_store_n(ring.cq_head, head, __ATOMIC_RELEASE);
        }
    }

    int read_sync_i32(int t, const int32_t* ids_i32, size_t num_tokens,
                      size_t part_heads, size_t valid_heads, uint8_t* dst) {
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t id = next_ticket++;
        TicketState& ts = tickets[id];
        const size_t total_out_rows = num_tokens * part_heads;
        ++st.tickets;
        st.rows += total_out_rows;
        Table& T = tables[(size_t)t];
        const uint64_t A = align;
        const bool has_scale_ram = !T.scale_ram.empty();
        const bool has_cache = T.cache.enabled();
        const bool per_head_ranges = (T.ranges.size() >= valid_heads);

        std::unordered_map<uint64_t, size_t> by_span;
        by_span.reserve(num_tokens * valid_heads * (has_scale_ram ? 2 : 4));
        std::vector<Job> jobs;
        jobs.reserve(num_tokens * valid_heads * (has_scale_ram ? 1 : 2));

        auto add = [&](uint64_t at, uint32_t len, uint8_t* d,
                       uint64_t cache_row) {
            const uint64_t first = (at / A) * A;
            const uint32_t span =
                (uint32_t)(((at + len + A - 1) / A) * A - first);
            auto f = by_span.find(first);
            if (f != by_span.end()) {
                Job& j = jobs[f->second];
                j.len = std::max(j.len, span);
                j.pieces.push_back(Piece{(uint32_t)(at - first), len, d,
                                         cache_row, t});
                return;
            }
            by_span.emplace(first, jobs.size());
            Job j;
            j.fd = T.fd;
            j.off = first;
            j.len = span;
            j.ticket = id;
            j.pieces.push_back(
                Piece{(uint32_t)(at - first), len, d, cache_row, t});
            jobs.push_back(std::move(j));
        };

        for (size_t tok = 0; tok < num_tokens; ++tok) {
            const int32_t* tok_ids = ids_i32 + tok * valid_heads;
            for (size_t h = 0; h < part_heads; ++h) {
                uint8_t* d = dst + (tok * part_heads + h) * RECORD_BYTES;
                if (h >= valid_heads) {
                    std::memset(d, 0, RECORD_BYTES);
                    ++st.zero_rows;
                    continue;
                }
                const int64_t g = (int64_t)tok_ids[h];
                const HeadRange& R =
                    per_head_ranges ? T.ranges[h] : T.ranges[0];
                if (g < (int64_t)R.start || g >= (int64_t)R.end ||
                    (uint64_t)g >= T.total_rows) {
                    std::memset(d, 0, RECORD_BYTES);
                    ++st.zero_rows;
                    continue;
                }
                const uint64_t ug = (uint64_t)g;
                if (has_scale_ram) {
                    const uint64_t local = R.local_scale_off + (ug - R.start);
                    std::memcpy(d + VALUE_BYTES,
                                T.scale_ram.data() + local * SCALE_BYTES,
                                SCALE_BYTES);
                } else {
                    add(T.scale_off + ug * SCALE_BYTES, SCALE_BYTES,
                        d + VALUE_BYTES, ~0ull);
                }
                if (has_cache && T.cache.lookup(ug, d)) {
                    ++st.cache_hits;
                } else {
                    add(T.weight_off + ug * VALUE_BYTES, VALUE_BYTES, d,
                        has_cache ? ug : ~0ull);
                }
            }
        }

        if (jobs.empty()) {
            tickets.erase(id);
            return 0;
        }
        std::sort(jobs.begin(), jobs.end(),
                  [](const Job& a, const Job& b) { return a.off < b.off; });
        ts.pending = (uint32_t)jobs.size();
        for (Job& j : jobs) {
            if (j.len > span_max) {
                error = "span too large";
                ts.error = true;
            }
            queue.push_back(std::move(j));
        }
        lk.unlock();

        uint64_t one = 1;
        (void)!write(efd, &one, sizeof(one));

        const double t0 = now_us();
        while (!done(id) && (now_us() - t0) < 2000.0) {
            __builtin_ia32_pause();
        }
        lk.lock();
        cv_done.wait(lk, [&] { return done(id); });
        auto it = tickets.find(id);
        const bool bad = (it != tickets.end() && it->second.error);
        if (it != tickets.end()) tickets.erase(it);
        return bad ? -1 : 0;
    }

    bool done(uint64_t t) const {
        return done_ring[t & (DONE_RING - 1)].load(std::memory_order_acquire) ==
               t;
    }
};

typedef void (*CUhostFn_t)(void* userData);
typedef int (*cuLaunchHostFunc_fn)(void* hStream, CUhostFn_t fn,
                                   void* userData);

cuLaunchHostFunc_fn get_cu_launch_host_func() {
    static cuLaunchHostFunc_fn fn = []() -> cuLaunchHostFunc_fn {
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return nullptr;
        return (cuLaunchHostFunc_fn)dlsym(h, "cuLaunchHostFunc");
    }();
    return fn;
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

void host_read_callback(void* user_data) {
    auto* ctx = static_cast<HostCallCtx*>(user_data);
    int rc = ctx->reader->read_sync_i32(ctx->table_idx, ctx->ids_i32,
                                        ctx->num_tokens, ctx->part_heads,
                                        ctx->valid_heads, ctx->dst_packed);
    ctx->last_rc.store(rc, std::memory_order_relaxed);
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
        const int32_t* tok_ids = c->ids_i32 + tok * v_h;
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

}  // namespace

extern "C" {

void* es_open_v3(const char* path, unsigned long long weight_off,
                 unsigned long long scale_off, unsigned long long total_rows,
                 int n_ranges, const unsigned long long* range_starts,
                 const unsigned long long* range_ends, int scale_in_ram,
                 unsigned cache_mb, unsigned qd, unsigned align, int cpu) {
    if (n_ranges <= 0) return nullptr;
    auto* r = new Reader;
    for (auto& d : r->done_ring) d.store(0);
    int fd = ::open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) {
        std::fprintf(stderr, "es_open_v3 %s: %s\n", path, std::strerror(errno));
        delete r;
        return nullptr;
    }
    r->fds.push_back(fd);

    Table T;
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
        if (hr.end > hr.start) total_owned += (hr.end - hr.start);
        T.ranges.push_back(hr);
    }
    if (scale_in_ram && total_owned > 0) {
        int bfd = ::open(path, O_RDONLY);
        if (bfd < 0) {
            std::fprintf(stderr, "es_open_v3 scale open %s: %s\n", path,
                         std::strerror(errno));
            ::close(fd);
            delete r;
            return nullptr;
        }
        T.scale_ram.resize((size_t)total_owned * SCALE_BYTES);
        for (const HeadRange& hr : T.ranges) {
            if (hr.end <= hr.start) continue;
            const size_t nbytes = (size_t)(hr.end - hr.start) * SCALE_BYTES;
            const uint64_t foff = T.scale_off + hr.start * SCALE_BYTES;
            bool ok = pread_all(
                bfd, T.scale_ram.data() + hr.local_scale_off * SCALE_BYTES,
                nbytes, foff);
            posix_fadvise(bfd, (off_t)foff, (off_t)nbytes, POSIX_FADV_DONTNEED);
            if (!ok) {
                std::fprintf(stderr, "es_open_v3 scale pread failed %s\n", path);
                ::close(bfd);
                ::close(fd);
                delete r;
                return nullptr;
            }
        }
        ::close(bfd);
    }
    if (cache_mb > 0) {
        T.cache.init_mb(cache_mb);
    }
    r->tables.push_back(std::move(T));

    r->align = align;
    r->cpu = cpu;
    r->span_max = 2 * align + ((VALUE_BYTES + align - 1) / align) * align;
    unsigned entries = 64;
    while (entries < qd + 8) entries <<= 1;
    std::string err;
    if (!r->ring.init(entries, err)) {
        std::fprintf(stderr, "es_open_v3: %s\n", err.c_str());
        ::close(fd);
        delete r;
        return nullptr;
    }
    r->efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    r->slab = (uint8_t*)alloc_aligned((size_t)qd * r->span_max);
    r->inflight.assign(qd, Job{});
    for (uint32_t s = qd; s-- > 0;) r->free_slots.push_back(s);
    r->worker = std::thread([r] { r->loop(); });
    return r;
}

void* es_open_v2(int n_tables, const char** paths,
                 const unsigned long long* weight_off,
                 const unsigned long long* scale_off,
                 const unsigned long long* total_rows,
                 const unsigned long long* vocab_start,
                 const unsigned long long* vocab_end,
                 int scale_in_ram, unsigned cache_mb_per_table,
                 unsigned qd, unsigned align, int cpu) {
    if (n_tables != 1) return nullptr;
    return es_open_v3(paths[0], weight_off[0], scale_off[0], total_rows[0], 1,
                      &vocab_start[0], &vocab_end[0], scale_in_ram,
                      cache_mb_per_table, qd, align, cpu);
}

void* es_make_ctx(void* reader, int table_idx, const int32_t* ids_i32,
                  size_t num_tokens, size_t part_heads, size_t valid_heads,
                  uint8_t* dst_packed) {
    auto* c = new HostCallCtx;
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
    auto* c = new RamCallCtx;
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
    auto fn = get_cu_launch_host_func();
    if (!fn) return -999;
    return fn(cu_stream, ram_gather_callback, ctx);
}

int es_launch_host_cb(void* cu_stream, void* ctx) {
    auto fn = get_cu_launch_host_func();
    if (!fn) return -999;
    return fn(cu_stream, host_read_callback, ctx);
}

int es_read_sync_i32(void* reader, int table_idx, const int32_t* ids_i32,
                     size_t num_tokens, size_t part_heads, size_t valid_heads,
                     uint8_t* dst_packed) {
    return static_cast<Reader*>(reader)->read_sync_i32(
        table_idx, ids_i32, num_tokens, part_heads, valid_heads, dst_packed);
}

void es_stats_v2(void* reader, double* out, int reset) {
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

void es_close_v2(void* reader) {
    auto* R = static_cast<Reader*>(reader);
    if (R->worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(R->mu);
            R->stop = true;
            R->queue.clear();
        }
        uint64_t one = 1;
        (void)!write(R->efd, &one, sizeof(one));
        R->worker.join();
    }
    R->ring.destroy();
    if (R->efd >= 0) ::close(R->efd);
    free(R->slab);
    for (int fd : R->fds) ::close(fd);
    delete R;
}

}  // extern "C"
