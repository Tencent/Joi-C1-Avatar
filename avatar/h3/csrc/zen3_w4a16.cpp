// AMD Zen 3 (AVX2 + FMA + F16C) NUMA-sharded W4A16 & fused transformer ops for Qwen3-VL CPU decoding.
// Pure C++17 + POSIX/Linux syscalls (zero PyTorch header or libnuma-dev dependencies).
#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_MF_MOVE
#define MPOL_MF_MOVE (1 << 1)
#endif

static constexpr int MAX_SHARDS = 16;

static inline void futex_wait(std::atomic<uint32_t>* addr, uint32_t expected) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
}

static inline void futex_wake_all(std::atomic<uint32_t>* addr) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

static void* alloc_numa_hp(size_t bytes, int numa_node, int* mbind_failed = nullptr) {
    if (bytes == 0) return nullptr;
    const size_t align = 2 * 1024 * 1024;
    const size_t sz = (bytes + align - 1) & ~(align - 1);
    void* ptr = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) return nullptr;
    madvise(ptr, sz, MADV_HUGEPAGE);
    if (numa_node >= 0 && numa_node < 64) {
        unsigned long nodemask = 1UL << numa_node;
        if (syscall(SYS_mbind, ptr, sz, MPOL_BIND, &nodemask, sizeof(nodemask) * 8, MPOL_MF_MOVE) != 0) {
            if (mbind_failed) *mbind_failed = 1;
        }
    }
    return ptr;
}

static void free_numa_hp(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    const size_t align = 2 * 1024 * 1024;
    const size_t sz = (bytes + align - 1) & ~(align - 1);
    munmap(ptr, sz);
}

// =========================================================================
// Persistent NUMA-pinned thread pool (short spin between layers + futex sleep when idle)
// =========================================================================
struct NumaPool {
    int n_shards = 0;
    int t_per_shard = 0;
    int total_threads = 0;
    std::vector<pthread_t> threads;
    std::vector<int> cpu_ids;
    std::vector<int> shard_ids;
    std::vector<int> local_tids;

    alignas(64) std::atomic<uint32_t> gen{0};
    alignas(64) std::atomic<uint32_t> done_count{0};
    alignas(64) std::atomic<int> sleeping{0};
    alignas(64) std::atomic<bool> stop{false};
    void (*task_fn)(int tid, int shard_idx, int local_tid, int local_n, void* ctx) = nullptr;
    void* task_ctx = nullptr;

    struct WorkerArg {
        NumaPool* pool;
        int tid;
    };
    std::vector<WorkerArg> args;

    static void* worker_main(void* p) {
        auto* wa = static_cast<WorkerArg*>(p);
        NumaPool* pool = wa->pool;
        const int tid = wa->tid;
        const int cpu = pool->cpu_ids[tid];
        if (cpu >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }

        uint32_t my_gen = 0;
        while (true) {
            uint32_t g = pool->gen.load(std::memory_order_acquire);
            if (g == my_gen) {
                int spins = 0;
                while (g == my_gen && spins < 2000) {
                    if (pool->stop.load(std::memory_order_relaxed)) return nullptr;
                    _mm_pause();
                    ++spins;
                    g = pool->gen.load(std::memory_order_acquire);
                }
                while (g == my_gen) {
                    if (pool->stop.load(std::memory_order_relaxed)) return nullptr;
                    pool->sleeping.fetch_add(1, std::memory_order_acq_rel);
                    g = pool->gen.load(std::memory_order_acquire);
                    if (g == my_gen && !pool->stop.load(std::memory_order_relaxed)) {
                        futex_wait(&pool->gen, my_gen);
                    }
                    pool->sleeping.fetch_sub(1, std::memory_order_acq_rel);
                    g = pool->gen.load(std::memory_order_acquire);
                }
            }
            my_gen = g;
            if (pool->stop.load(std::memory_order_relaxed)) return nullptr;
            pool->task_fn(tid, pool->shard_ids[tid], pool->local_tids[tid], pool->t_per_shard, pool->task_ctx);
            uint32_t prev = pool->done_count.fetch_add(1, std::memory_order_release);
            if (prev + 1 == static_cast<uint32_t>(pool->total_threads)) {
                futex_wake_all(&pool->done_count);
            }
        }
        return nullptr;
    }

    bool init(int num_shards, const int* cpus_flat, int threads_per_shard) {
        n_shards = num_shards;
        t_per_shard = threads_per_shard;
        total_threads = num_shards * threads_per_shard;
        cpu_ids.resize(total_threads);
        shard_ids.resize(total_threads);
        local_tids.resize(total_threads);
        threads.clear();
        threads.reserve(total_threads);
        args.resize(total_threads);
        for (int s = 0; s < num_shards; ++s) {
            for (int lt = 0; lt < threads_per_shard; ++lt) {
                int tid = s * threads_per_shard + lt;
                cpu_ids[tid] = cpus_flat[tid];
                shard_ids[tid] = s;
                local_tids[tid] = lt;
                args[tid] = {this, tid};
                pthread_t handle{};
                if (pthread_create(&handle, nullptr, worker_main, &args[tid]) != 0) {
                    stop.store(true, std::memory_order_release);
                    gen.fetch_add(1, std::memory_order_release);
                    futex_wake_all(&gen);
                    for (auto& t : threads) pthread_join(t, nullptr);
                    threads.clear();
                    total_threads = 0;
                    return false;
                }
                threads.push_back(handle);
            }
        }
        return true;
    }

    void run(void (*fn)(int, int, int, int, void*), void* ctx) {
        task_fn = fn;
        task_ctx = ctx;
        done_count.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        if (sleeping.load(std::memory_order_acquire) > 0) {
            futex_wake_all(&gen);
        }
        int spins = 0;
        uint32_t d = done_count.load(std::memory_order_acquire);
        while (d < static_cast<uint32_t>(total_threads)) {
            if (spins < 2000) {
                _mm_pause();
                ++spins;
            } else {
                futex_wait(&done_count, d);
            }
            d = done_count.load(std::memory_order_acquire);
        }
    }

    ~NumaPool() {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        futex_wake_all(&gen);
        for (auto& t : threads) {
            pthread_join(t, nullptr);
        }
    }
};

// =========================================================================
// AVX2 / FMA / F16C helpers
// =========================================================================
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline __m256 bf16x8_to_fp32x8(const uint16_t* ptr) {
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
}

static inline __m128i fp32x8_to_bf16x8(__m256 v) {
    __m256i vi = _mm256_castps_si256(v);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(vi, 16), _mm256_set1_epi32(1));
    __m256i rb = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(vi, rb), 16);
    __m128i lo = _mm256_castsi256_si128(rounded);
    __m128i hi = _mm256_extracti128_si256(rounded, 1);
    return _mm_packus_epi32(lo, hi);
}

static inline float bf16_to_f32_scalar(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_scalar(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static inline uint16_t f32_to_f16_scalar(float f) {
    __m128 v = _mm_set_ss(f);
    __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_extract_epi16(h, 0));
}

// =========================================================================
// Sharded W4A16 (NR = 8 layout)
//   q_packed: [N/8, n_groups, gs/2, 8] uint8
//   scales:   [N/8, n_groups, 8]       uint16 (FP16)
//   biases:   [N/8, n_groups, 8]       uint16 (FP16)
// =========================================================================
struct ShardedW4NR8 {
    int N, K, gs, n_groups, n_shards;
    int shard_n0[MAX_SHARDS];
    int shard_nr[MAX_SHARDS];
    void* slab_shards[MAX_SHARDS];
    size_t slab_bytes[MAX_SHARDS];
    uint8_t* q_shards[MAX_SHARDS];
    uint16_t* s_shards[MAX_SHARDS];
    uint16_t* b_shards[MAX_SHARDS];
};

template <int MR, bool ADD_RESIDUAL>
static inline void w4nr8_tile_kernel(
    const float* __restrict__ X,
    const float* __restrict__ Xsum,
    const uint8_t* __restrict__ Q,
    const uint16_t* __restrict__ S,
    const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y_bf16,
    int K, int N, int gs, int n_groups, int n_off
) {
    alignas(32) float acc_buf[MR][8];
    memset(acc_buf, 0, sizeof(acc_buf));

    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const uint8_t* qp = Q;
    for (int g = 0; g < n_groups; ++g) {
        __m256 ga[MR];
        #pragma GCC unroll 9
        for (int m = 0; m < MR; ++m) ga[m] = _mm256_setzero_ps();

        const float* xptr[MR];
        #pragma GCC unroll 9
        for (int m = 0; m < MR; ++m) xptr[m] = X + static_cast<size_t>(m) * K + g * gs;

        for (int k = 0; k < gs; k += 4) {
            if ((k & 15) == 0) _mm_prefetch(reinterpret_cast<const char*>(qp + 128), _MM_HINT_T0);
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
            qp += 16;
            __m128i lo_b = _mm_and_si128(raw, mask0f);
            __m128i hi_b = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);

            __m256 w = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_b));
            #pragma GCC unroll 9
            for (int m = 0; m < MR; ++m) ga[m] = _mm256_fmadd_ps(_mm256_broadcast_ss(xptr[m] + k + 0), w, ga[m]);

            w = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_b));
            #pragma GCC unroll 9
            for (int m = 0; m < MR; ++m) ga[m] = _mm256_fmadd_ps(_mm256_broadcast_ss(xptr[m] + k + 1), w, ga[m]);

            w = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_b, 8)));
            #pragma GCC unroll 9
            for (int m = 0; m < MR; ++m) ga[m] = _mm256_fmadd_ps(_mm256_broadcast_ss(xptr[m] + k + 2), w, ga[m]);

            w = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_b, 8)));
            #pragma GCC unroll 9
            for (int m = 0; m < MR; ++m) ga[m] = _mm256_fmadd_ps(_mm256_broadcast_ss(xptr[m] + k + 3), w, ga[m]);
        }

        __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(S + g * 8)));
        __m256 bv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(B + g * 8)));
        #pragma GCC unroll 9
        for (int m = 0; m < MR; ++m) {
            __m256 xs = _mm256_broadcast_ss(Xsum + static_cast<size_t>(m) * n_groups + g);
            __m256 a = _mm256_load_ps(&acc_buf[m][0]);
            a = _mm256_fmadd_ps(ga[m], sv, _mm256_fmadd_ps(xs, bv, a));
            _mm256_store_ps(&acc_buf[m][0], a);
        }
    }

    #pragma GCC unroll 9
    for (int m = 0; m < MR; ++m) {
        uint16_t* ym = Y_bf16 + static_cast<size_t>(m) * N + n_off;
        __m256 res = _mm256_load_ps(&acc_buf[m][0]);
        if constexpr (ADD_RESIDUAL) {
            res = _mm256_add_ps(res, bf16x8_to_fp32x8(ym));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(ym), fp32x8_to_bf16x8(res));
    }
}

template <bool ADD_RESIDUAL>
static inline void dispatch_mr(
    int mr, const float* Xr, const float* Xsr, const uint8_t* Qb, const uint16_t* Sb, const uint16_t* Bb,
    uint16_t* Yr, int K, int N, int gs, int ng, int n_off
) {
    switch (mr) {
        case 9: w4nr8_tile_kernel<9, ADD_RESIDUAL>(Xr, Xsr, Qb, Sb, Bb, Yr, K, N, gs, ng, n_off); break;
        case 8: w4nr8_tile_kernel<8, ADD_RESIDUAL>(Xr, Xsr, Qb, Sb, Bb, Yr, K, N, gs, ng, n_off); break;
        case 7: w4nr8_tile_kernel<7, ADD_RESIDUAL>(Xr, Xsr, Qb, Sb, Bb, Yr, K, N, gs, ng, n_off); break;
        case 6: w4nr8_tile_kernel<6, ADD_RESIDUAL>(Xr, Xsr, Qb, Sb, Bb, Yr, K, N, gs, ng, n_off); break;
        case 5: w4nr8_tile_kernel<5, ADD_RESIDUAL>(Xr, Xsr, Qb, Sb, Bb, Yr, K, N, gs, ng, n_off); break;
        case 4: w4nr8_tile_kernel<4, ADD_RESIDUAL>(Xr, Xsr, Qb, Sb, Bb, Yr, K, N, gs, ng, n_off); break;
        case 3: w4nr8_tile_kernel<3, ADD_RESIDUAL>(Xr, Xsr, Qb, Sb, Bb, Yr, K, N, gs, ng, n_off); break;
        case 2: w4nr8_tile_kernel<2, ADD_RESIDUAL>(Xr, Xsr, Qb, Sb, Bb, Yr, K, N, gs, ng, n_off); break;
        case 1: w4nr8_tile_kernel<1, ADD_RESIDUAL>(Xr, Xsr, Qb, Sb, Bb, Yr, K, N, gs, ng, n_off); break;
        default: break;
    }
}

struct PrepCtx {
    const uint16_t* src;
    float* dst;
    float* xsum;
    int M, K, gs, ng, total_threads;
};

static void prep_x_worker(int tid, int, int, int, void* vctx) {
    auto* c = static_cast<PrepCtx*>(vctx);
    const int total_tasks = c->M * c->ng;
    const int t0 = (total_tasks * tid) / c->total_threads;
    const int t1 = (total_tasks * (tid + 1)) / c->total_threads;
    for (int idx = t0; idx < t1; ++idx) {
        int m = idx / c->ng;
        int g = idx % c->ng;
        const uint16_t* sp = c->src + static_cast<size_t>(m) * c->K + g * c->gs;
        float* dp = c->dst + static_cast<size_t>(m) * c->K + g * c->gs;
        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < c->gs; k += 8) {
            __m256 fv = bf16x8_to_fp32x8(sp + k);
            _mm256_storeu_ps(dp + k, fv);
            acc = _mm256_add_ps(acc, fv);
        }
        c->xsum[idx] = hsum256_ps(acc);
    }
}

struct W4NR8Ctx {
    const ShardedW4NR8* w;
    const float* X;
    const float* Xsum;
    uint16_t* Y_bf16;
    int M;
    bool add_residual;
    alignas(64) std::atomic<int> next_b[MAX_SHARDS];
};

static void w4nr8_worker(int, int shard_idx, int, int local_n, void* vctx) {
    auto* c = static_cast<W4NR8Ctx*>(vctx);
    const ShardedW4NR8* w = c->w;
    if (shard_idx >= w->n_shards) return;
    const int n_blocks = w->shard_nr[shard_idx] / 8;
    const int n_base = w->shard_n0[shard_idx];
    const size_t q_blk_stride = static_cast<size_t>(w->n_groups) * (w->gs / 2) * 8;
    const size_t sb_blk_stride = static_cast<size_t>(w->n_groups) * 8;
    const uint8_t* Qs = w->q_shards[shard_idx];
    const uint16_t* Ss = w->s_shards[shard_idx];
    const uint16_t* Bs = w->b_shards[shard_idx];
    // Adaptive tile size: single-pass MR=M for M<=9 (cuts short-prompt weight reads),
    // zero-spill MR=8 for M>9 (maximizes Zen3 FMA utilization on medium/long prompts).
    const int step = (c->M <= 9) ? c->M : 8;
    const int chunk = std::max(1, std::min(8, n_blocks / (local_n * 4 + 1)));

    while (true) {
        int b0 = c->next_b[shard_idx].fetch_add(chunk, std::memory_order_relaxed);
        if (b0 >= n_blocks) break;
        int b1 = std::min(n_blocks, b0 + chunk);
        for (int b = b0; b < b1; ++b) {
            const uint8_t* Qb = Qs + static_cast<size_t>(b) * q_blk_stride;
            const uint16_t* Sb = Ss + static_cast<size_t>(b) * sb_blk_stride;
            const uint16_t* Bb = Bs + static_cast<size_t>(b) * sb_blk_stride;
            const int n_off = n_base + b * 8;
            int m0 = 0;
            if (c->add_residual) {
                for (; m0 + step <= c->M; m0 += step) {
                    dispatch_mr<true>(
                        step, c->X + static_cast<size_t>(m0) * w->K,
                        c->Xsum + static_cast<size_t>(m0) * w->n_groups,
                        Qb, Sb, Bb, c->Y_bf16 + static_cast<size_t>(m0) * w->N,
                        w->K, w->N, w->gs, w->n_groups, n_off
                    );
                }
                int rem = c->M - m0;
                if (rem > 0) {
                    dispatch_mr<true>(
                        rem, c->X + static_cast<size_t>(m0) * w->K,
                        c->Xsum + static_cast<size_t>(m0) * w->n_groups,
                        Qb, Sb, Bb, c->Y_bf16 + static_cast<size_t>(m0) * w->N,
                        w->K, w->N, w->gs, w->n_groups, n_off
                    );
                }
            } else {
                for (; m0 + step <= c->M; m0 += step) {
                    dispatch_mr<false>(
                        step, c->X + static_cast<size_t>(m0) * w->K,
                        c->Xsum + static_cast<size_t>(m0) * w->n_groups,
                        Qb, Sb, Bb, c->Y_bf16 + static_cast<size_t>(m0) * w->N,
                        w->K, w->N, w->gs, w->n_groups, n_off
                    );
                }
                int rem = c->M - m0;
                if (rem > 0) {
                    dispatch_mr<false>(
                        rem, c->X + static_cast<size_t>(m0) * w->K,
                        c->Xsum + static_cast<size_t>(m0) * w->n_groups,
                        Qb, Sb, Bb, c->Y_bf16 + static_cast<size_t>(m0) * w->N,
                        w->K, w->N, w->gs, w->n_groups, n_off
                    );
                }
            }
        }
    }
}

// =========================================================================
// Fast multi-threaded BF16 -> NR=8 W4A16 quantize & pack
// =========================================================================
struct QuantPackCtx {
    const uint16_t* w_bf16;
    uint8_t* q_out;
    uint16_t* s_out;
    uint16_t* b_out;
    int n_blocks, K, gs, n_groups, total_threads;
};

static void quant_pack_worker(int tid, int, int, int, void* vctx) {
    auto* c = static_cast<QuantPackCtx*>(vctx);
    const int b0 = (c->n_blocks * tid) / c->total_threads;
    const int b1 = (c->n_blocks * (tid + 1)) / c->total_threads;
    const int gs = c->gs;
    const int ng = c->n_groups;
    const size_t q_blk_stride = static_cast<size_t>(ng) * (gs / 2) * 8;
    const size_t sb_blk_stride = static_cast<size_t>(ng) * 8;
    std::vector<float> tmp(static_cast<size_t>(8) * gs);
    std::vector<uint8_t> qtmp(static_cast<size_t>(8) * gs);

    for (int nb = b0; nb < b1; ++nb) {
        uint8_t* qdst = c->q_out + static_cast<size_t>(nb) * q_blk_stride;
        uint16_t* sdst = c->s_out + static_cast<size_t>(nb) * sb_blk_stride;
        uint16_t* bdst = c->b_out + static_cast<size_t>(nb) * sb_blk_stride;
        for (int g = 0; g < ng; ++g) {
            for (int j = 0; j < 8; ++j) {
                const uint16_t* row = c->w_bf16 + static_cast<size_t>(nb * 8 + j) * c->K + g * gs;
                float* tf = tmp.data() + static_cast<size_t>(j) * gs;
                float wmin = 1e30f;
                float wmax = -1e30f;
                for (int k = 0; k < gs; k += 8) {
                    __m256 fv = bf16x8_to_fp32x8(row + k);
                    _mm256_storeu_ps(tf + k, fv);
                }
                for (int k = 0; k < gs; ++k) {
                    float v = tf[k];
                    if (v < wmin) wmin = v;
                    if (v > wmax) wmax = v;
                }
                float sc = std::max((wmax - wmin) / 15.0f, 1e-8f);
                float inv = 1.0f / sc;
                sdst[g * 8 + j] = f32_to_f16_scalar(sc);
                bdst[g * 8 + j] = f32_to_f16_scalar(wmin);
                uint8_t* qt = qtmp.data() + static_cast<size_t>(j) * gs;
                for (int k = 0; k < gs; ++k) {
                    int qv = static_cast<int>(std::lrintf((tf[k] - wmin) * inv));
                    qt[k] = static_cast<uint8_t>(std::max(0, std::min(15, qv)));
                }
            }
            uint8_t* qg = qdst + static_cast<size_t>(g) * (gs / 2) * 8;
            for (int k = 0; k < gs; k += 2) {
                for (int j = 0; j < 8; ++j) {
                    uint8_t v0 = qtmp[static_cast<size_t>(j) * gs + k];
                    uint8_t v1 = qtmp[static_cast<size_t>(j) * gs + k + 1];
                    qg[(k / 2) * 8 + j] = static_cast<uint8_t>(v0 | (v1 << 4));
                }
            }
        }
    }
}

// =========================================================================
// Fused AVX2 Non-GEMM Transformer Ops (RMSNorm, SiLU*mul, QK-Norm+RoPE+Transpose)
// =========================================================================
static inline void rmsnorm_row_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y,
    int D, float eps
) {
    __m256 sum_sq = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 v = bf16x8_to_fp32x8(x + d);
        sum_sq = _mm256_fmadd_ps(v, v, sum_sq);
    }
    float ss = hsum256_ps(sum_sq);
    for (; d < D; ++d) {
        float v = bf16_to_f32_scalar(x[d]);
        ss += v * v;
    }
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 xv = bf16x8_to_fp32x8(x + d);
        __m256 wv = bf16x8_to_fp32x8(w + d);
        // Match text_encoder.py RMSNorm: weight * (x * rsqrt).to(bf16) -> keep FP32 multiply then round to BF16
        __m256 out = _mm256_mul_ps(wv, _mm256_mul_ps(xv, vinv));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + d), fp32x8_to_bf16x8(out));
    }
    for (; d < D; ++d) {
        y[d] = f32_to_bf16_scalar(bf16_to_f32_scalar(w[d]) * (bf16_to_f32_scalar(x[d]) * inv));
    }
}

struct SiluMulCtx {
    const uint16_t* gate_up;
    uint16_t* out;
    int M, I, total_threads;
};

// Fast accurate AVX2 exp(-x) for SiLU(x) = x / (1 + exp(-x))
static inline __m256 fast_exp_neg_ps(__m256 x) {
    // Clamp -x to [-88, 88]
    __m256 nx = _mm256_sub_ps(_mm256_setzero_ps(), x);
    nx = _mm256_max_ps(nx, _mm256_set1_ps(-88.0f));
    nx = _mm256_min_ps(nx, _mm256_set1_ps(88.0f));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(nx, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, nx);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);
    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_cvttps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}

static void silu_mul_worker(int tid, int, int, int, void* vctx) {
    auto* c = static_cast<SiluMulCtx*>(vctx);
    const int I = c->I;
    const int vecs_per_row = I / 8;
    const int total_vecs = c->M * vecs_per_row;
    const int v0 = (total_vecs * tid) / c->total_threads;
    const int v1 = (total_vecs * (tid + 1)) / c->total_threads;
    const __m256 one = _mm256_set1_ps(1.0f);
    for (int idx = v0; idx < v1; ++idx) {
        int m = idx / vecs_per_row;
        int col = (idx % vecs_per_row) * 8;
        const uint16_t* gp = c->gate_up + static_cast<size_t>(m) * (2 * I) + col;
        const uint16_t* up = gp + I;
        __m256 gv = bf16x8_to_fp32x8(gp);
        __m256 uv = bf16x8_to_fp32x8(up);
        __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, fast_exp_neg_ps(gv)));
        __m256 res = _mm256_mul_ps(_mm256_mul_ps(gv, sig), uv);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(c->out + static_cast<size_t>(m) * I + col), fp32x8_to_bf16x8(res));
    }
}

struct QkNormRopeCtx {
    const uint16_t* qkv;
    const uint16_t* q_norm_w;
    const uint16_t* k_norm_w;
    const uint16_t* cos_bf16;
    const uint16_t* sin_bf16;
    uint16_t* q_out; // [H, M, D]
    uint16_t* k_out; // [KV, n_prefix + M, D] (writes at offset n_prefix)
    uint16_t* v_out; // [KV, n_prefix + M, D] (writes at offset n_prefix)
    const uint16_t* k_prefix; // [KV, k_pref_stride, D]
    const uint16_t* v_prefix; // [KV, v_pref_stride, D]
    int M, H, KV, D, n_prefix, k_pref_stride, total_threads;
    float eps;
};

static inline void norm_rope_head_bf16(
    const uint16_t* __restrict__ src,
    const uint16_t* __restrict__ nw,
    const uint16_t* __restrict__ cos_p,
    const uint16_t* __restrict__ sin_p,
    uint16_t* __restrict__ dst,
    int D, float eps
) {
    alignas(32) float tmp[256];
    __m256 sum_sq = _mm256_setzero_ps();
    for (int d = 0; d < D; d += 8) {
        __m256 v = bf16x8_to_fp32x8(src + d);
        _mm256_store_ps(tmp + d, v);
        sum_sq = _mm256_fmadd_ps(v, v, sum_sq);
    }
    float inv = 1.0f / std::sqrt(hsum256_ps(sum_sq) / static_cast<float>(D) + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    for (int d = 0; d < D; d += 8) {
        __m256 v = _mm256_mul_ps(_mm256_load_ps(tmp + d), vinv);
        v = _mm256_mul_ps(v, bf16x8_to_fp32x8(nw + d));
        _mm256_store_ps(tmp + d, v);
    }
    const int half = D / 2;
    for (int d = 0; d < half; d += 8) {
        __m256 x1 = _mm256_load_ps(tmp + d);
        __m256 x2 = _mm256_load_ps(tmp + d + half);
        __m256 c1 = bf16x8_to_fp32x8(cos_p + d);
        __m256 s1 = bf16x8_to_fp32x8(sin_p + d);
        __m256 c2 = bf16x8_to_fp32x8(cos_p + d + half);
        __m256 s2 = bf16x8_to_fp32x8(sin_p + d + half);
        __m256 r1 = _mm256_fnmadd_ps(x2, s1, _mm256_mul_ps(x1, c1));
        __m256 r2 = _mm256_fmadd_ps(x1, s2, _mm256_mul_ps(x2, c2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d), fp32x8_to_bf16x8(r1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d + half), fp32x8_to_bf16x8(r2));
    }
}

static void qk_norm_rope_worker(int tid, int, int, int, void* vctx) {
    auto* c = static_cast<QkNormRopeCtx*>(vctx);
    const int M = c->M, H = c->H, KV = c->KV, D = c->D;
    const int q_dim = H * D;
    const int kv_dim = KV * D;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const int kv_total_len = c->n_prefix + M;

    // 1. Parallelize Q norm + RoPE across H * M tasks
    const int q_tasks = H * M;
    const int qt0 = (q_tasks * tid) / c->total_threads;
    const int qt1 = (q_tasks * (tid + 1)) / c->total_threads;
    for (int idx = qt0; idx < qt1; ++idx) {
        int h = idx / M;
        int m = idx % M;
        const uint16_t* src = c->qkv + static_cast<size_t>(m) * qkv_stride + h * D;
        const uint16_t* cp = c->cos_bf16 + static_cast<size_t>(m) * D;
        const uint16_t* sp = c->sin_bf16 + static_cast<size_t>(m) * D;
        uint16_t* dst = c->q_out + (static_cast<size_t>(h) * M + m) * D;
        norm_rope_head_bf16(src, c->q_norm_w, cp, sp, dst, D, c->eps);
    }

    // 2. Parallelize K norm + RoPE and V transpose across KV * M tasks
    const int kv_tasks = KV * M;
    const int kt0 = (kv_tasks * tid) / c->total_threads;
    const int kt1 = (kv_tasks * (tid + 1)) / c->total_threads;
    for (int idx = kt0; idx < kt1; ++idx) {
        int h = idx / M;
        int m = idx % M;
        const uint16_t* ksrc = c->qkv + static_cast<size_t>(m) * qkv_stride + q_dim + h * D;
        const uint16_t* vsrc = c->qkv + static_cast<size_t>(m) * qkv_stride + q_dim + kv_dim + h * D;
        const uint16_t* cp = c->cos_bf16 + static_cast<size_t>(m) * D;
        const uint16_t* sp = c->sin_bf16 + static_cast<size_t>(m) * D;
        uint16_t* kdst = c->k_out + (static_cast<size_t>(h) * kv_total_len + c->n_prefix + m) * D;
        uint16_t* vdst = c->v_out + (static_cast<size_t>(h) * kv_total_len + c->n_prefix + m) * D;
        norm_rope_head_bf16(ksrc, c->k_norm_w, cp, sp, kdst, D, c->eps);
        memcpy(vdst, vsrc, static_cast<size_t>(D) * sizeof(uint16_t));
    }

    // 3. Parallelize prefix KV copy into k_out/v_out [KV, 0..n_prefix, D]
    if (c->n_prefix > 0 && c->k_prefix && c->v_prefix) {
        const int copy_tasks = KV * c->n_prefix;
        const int ct0 = (copy_tasks * tid) / c->total_threads;
        const int ct1 = (copy_tasks * (tid + 1)) / c->total_threads;
        const size_t row_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
        for (int idx = ct0; idx < ct1; ++idx) {
            int h = idx / c->n_prefix;
            int p = idx % c->n_prefix;
            const uint16_t* kp = c->k_prefix + (static_cast<size_t>(h) * c->k_pref_stride + p) * D;
            const uint16_t* vp = c->v_prefix + (static_cast<size_t>(h) * c->k_pref_stride + p) * D;
            uint16_t* kd = c->k_out + (static_cast<size_t>(h) * kv_total_len + p) * D;
            uint16_t* vd = c->v_out + (static_cast<size_t>(h) * kv_total_len + p) * D;
            memcpy(kd, kp, row_bytes);
            memcpy(vd, vp, row_bytes);
        }
    }
}

struct SdpaCtx {
    const uint16_t* Q;  // [H, M, D]
    const uint16_t* K;  // [KV, L_kv, D]
    const uint16_t* V;  // [KV, L_kv, D]
    uint16_t* Out;      // [M, H * D] (directly transposed for o_proj!)
    int M, H, KV, D, n_prefix, L_kv, total_threads;
    float scale;
    alignas(64) std::atomic<int> next_task{0};
};

static inline float dot_bf16_avx2(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, int D) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        acc0 = _mm256_fmadd_ps(bf16x8_to_fp32x8(a + d), bf16x8_to_fp32x8(b + d), acc0);
        acc1 = _mm256_fmadd_ps(bf16x8_to_fp32x8(a + d + 8), bf16x8_to_fp32x8(b + d + 8), acc1);
    }
    for (; d + 8 <= D; d += 8) {
        acc0 = _mm256_fmadd_ps(bf16x8_to_fp32x8(a + d), bf16x8_to_fp32x8(b + d), acc0);
    }
    return hsum256_ps(_mm256_add_ps(acc0, acc1));
}

static void sdpa_causal_gqa_worker(int, int, int, int, void* vctx) {
    auto* c = static_cast<SdpaCtx*>(vctx);
    const int M = c->M, H = c->H, KV = c->KV, D = c->D, L_kv = c->L_kv;
    const int rep = H / KV;
    const int total_tasks = H * M;
    const int chunk = std::max(1, std::min(8, total_tasks / (c->total_threads * 3 + 1)));
    std::vector<float> scores(static_cast<size_t>(L_kv));
    alignas(32) float acc[256];

    while (true) {
        int t0 = c->next_task.fetch_add(chunk, std::memory_order_relaxed);
        if (t0 >= total_tasks) break;
        int t1 = std::min(total_tasks, t0 + chunk);
        for (int idx = t0; idx < t1; ++idx) {
            int h = idx / M;
            int m = idx % M;
            int kv_h = h / rep;
            int valid_len = c->n_prefix + m + 1;
            const uint16_t* qp = c->Q + (static_cast<size_t>(h) * M + m) * D;
            const uint16_t* kh_base = c->K + static_cast<size_t>(kv_h) * L_kv * D;
            const uint16_t* vh_base = c->V + static_cast<size_t>(kv_h) * L_kv * D;

            // 1. Q @ K^T * scale + track max
            float max_s = -1e30f;
            for (int j = 0; j < valid_len; ++j) {
                float s = dot_bf16_avx2(qp, kh_base + static_cast<size_t>(j) * D, D) * c->scale;
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            // 2. Softmax
            float sum_e = 0.0f;
            for (int j = 0; j < valid_len; ++j) {
                float e = std::exp(scores[j] - max_s);
                scores[j] = e;
                sum_e += e;
            }
            float inv_sum = 1.0f / sum_e;
            // 3. Weighted sum of V
            memset(acc, 0, static_cast<size_t>(D) * sizeof(float));
            for (int j = 0; j < valid_len; ++j) {
                __m256 w = _mm256_set1_ps(scores[j] * inv_sum);
                const uint16_t* vp = vh_base + static_cast<size_t>(j) * D;
                for (int d = 0; d < D; d += 8) {
                    __m256 a = _mm256_load_ps(acc + d);
                    a = _mm256_fmadd_ps(w, bf16x8_to_fp32x8(vp + d), a);
                    _mm256_store_ps(acc + d, a);
                }
            }
            // 4. Write directly transposed to Out[m, h * D .. (h+1) * D]
            uint16_t* dst = c->Out + (static_cast<size_t>(m) * H + h) * D;
            for (int d = 0; d < D; d += 8) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d), fp32x8_to_bf16x8(_mm256_load_ps(acc + d)));
            }
        }
    }
}

extern "C" {

void* amd_pool_create(int n_shards, const int* cpus_flat, int t_per_shard) {
    if (n_shards <= 0 || n_shards > MAX_SHARDS || t_per_shard <= 0) return nullptr;
    auto* p = new NumaPool();
    if (!p->init(n_shards, cpus_flat, t_per_shard)) {
        delete p;
        return nullptr;
    }
    return p;
}

int amd_probe_numa_mbind(int numa_node) {
    int mbind_failed = 0;
    void* p = alloc_numa_hp(4096, numa_node, &mbind_failed);
    if (!p) return -1;
    free_numa_hp(p, 4096);
    return mbind_failed ? 0 : 1;
}

void amd_pool_destroy(void* ptr) {
    delete static_cast<NumaPool*>(ptr);
}

void amd_w4nr8_quantize_pack_bf16(
    void* pool_ptr,
    const uint16_t* w_bf16,
    uint8_t* q_out,
    uint16_t* s_out,
    uint16_t* b_out,
    int N, int K, int gs
) {
    auto* pool = static_cast<NumaPool*>(pool_ptr);
    QuantPackCtx ctx{w_bf16, q_out, s_out, b_out, N / 8, K, gs, K / gs, pool->total_threads};
    pool->run(quant_pack_worker, &ctx);
}

void* amd_w4nr8_load_sharded(
    const uint8_t* q_packed,
    const uint16_t* s_f16,
    const uint16_t* b_f16,
    int N, int K, int gs, int n_shards, const int* numa_nodes
) {
    if (n_shards <= 0 || n_shards > MAX_SHARDS || (N % 8) != 0 || (K % gs) != 0 || (gs % 4) != 0) {
        return nullptr;
    }
    auto* w = new ShardedW4NR8();
    memset(w, 0, sizeof(*w));
    w->N = N;
    w->K = K;
    w->gs = gs;
    w->n_groups = K / gs;
    w->n_shards = n_shards;
    const int blocks_total = N / 8;
    const size_t q_blk_stride = static_cast<size_t>(w->n_groups) * (gs / 2) * 8;
    const size_t sb_blk_stride = static_cast<size_t>(w->n_groups) * 8;

    for (int s = 0; s < n_shards; ++s) {
        int b0 = (blocks_total * s) / n_shards;
        int b1 = (blocks_total * (s + 1)) / n_shards;
        int nb = b1 - b0;
        w->shard_n0[s] = b0 * 8;
        w->shard_nr[s] = nb * 8;
        if (nb <= 0) continue;
        size_t qb = static_cast<size_t>(nb) * q_blk_stride;
        size_t sbb = static_cast<size_t>(nb) * sb_blk_stride * sizeof(uint16_t);
        size_t qb_aligned = (qb + 63u) & ~size_t(63);
        size_t sbb_aligned = (sbb + 63u) & ~size_t(63);
        size_t total_slab = qb_aligned + 2 * sbb_aligned;
        void* slab = alloc_numa_hp(total_slab, numa_nodes[s]);
        if (!slab) {
            for (int k = 0; k < s; ++k) {
                free_numa_hp(w->slab_shards[k], w->slab_bytes[k]);
            }
            delete w;
            return nullptr;
        }
        w->slab_shards[s] = slab;
        w->slab_bytes[s] = total_slab;
        w->q_shards[s] = static_cast<uint8_t*>(slab);
        w->s_shards[s] = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(slab) + qb_aligned);
        w->b_shards[s] = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(slab) + qb_aligned + sbb_aligned);
        memcpy(w->q_shards[s], q_packed + static_cast<size_t>(b0) * q_blk_stride, qb);
        memcpy(w->s_shards[s], s_f16 + static_cast<size_t>(b0) * sb_blk_stride, sbb);
        memcpy(w->b_shards[s], b_f16 + static_cast<size_t>(b0) * sb_blk_stride, sbb);
    }
    return w;
}

void amd_w4nr8_free(void* ptr) {
    if (!ptr) return;
    auto* w = static_cast<ShardedW4NR8*>(ptr);
    for (int s = 0; s < w->n_shards; ++s) {
        free_numa_hp(w->slab_shards[s], w->slab_bytes[s]);
    }
    delete w;
}

void amd_w4nr8_mm_bf16(
    void* pool_ptr, void* w_ptr, const uint16_t* X_bf16, uint16_t* Y_bf16, int M, int add_residual
) {
    auto* pool = static_cast<NumaPool*>(pool_ptr);
    auto* w = static_cast<ShardedW4NR8*>(w_ptr);
    static thread_local std::vector<float> xbuf;
    static thread_local std::vector<float> xsum;
    const size_t xsz = static_cast<size_t>(M) * w->K;
    const size_t xssz = static_cast<size_t>(M) * w->n_groups;
    if (xbuf.size() < xsz) xbuf.resize(xsz);
    if (xsum.size() < xssz) xsum.resize(xssz);

    PrepCtx pctx{X_bf16, xbuf.data(), xsum.data(), M, w->K, w->gs, w->n_groups, pool->total_threads};
    pool->run(prep_x_worker, &pctx);

    W4NR8Ctx ctx;
    ctx.w = w;
    ctx.X = xbuf.data();
    ctx.Xsum = xsum.data();
    ctx.Y_bf16 = Y_bf16;
    ctx.M = M;
    ctx.add_residual = (add_residual != 0);
    for (int s = 0; s < w->n_shards; ++s) {
        ctx.next_b[s].store(0, std::memory_order_relaxed);
    }
    pool->run(w4nr8_worker, &ctx);
}

void amd_rmsnorm_bf16(
    const uint16_t* X_bf16, const uint16_t* W_bf16, uint16_t* Y_bf16, int M, int D, float eps
) {
    for (int m = 0; m < M; ++m) {
        rmsnorm_row_bf16(X_bf16 + static_cast<size_t>(m) * D, W_bf16, Y_bf16 + static_cast<size_t>(m) * D, D, eps);
    }
}

void amd_silu_mul_bf16(void* pool_ptr, const uint16_t* gate_up_bf16, uint16_t* out_bf16, int M, int I) {
    auto* pool = static_cast<NumaPool*>(pool_ptr);
    SiluMulCtx ctx{gate_up_bf16, out_bf16, M, I, pool->total_threads};
    pool->run(silu_mul_worker, &ctx);
}

void amd_qk_norm_rope_cat_bf16(
    void* pool_ptr,
    const uint16_t* qkv_bf16,
    const uint16_t* q_norm_w,
    const uint16_t* k_norm_w,
    const uint16_t* cos_bf16,
    const uint16_t* sin_bf16,
    const uint16_t* k_prefix,
    const uint16_t* v_prefix,
    uint16_t* q_out,
    uint16_t* k_out,
    uint16_t* v_out,
    int M, int H, int KV, int D, int n_prefix, int k_pref_stride, float eps
) {
    auto* pool = static_cast<NumaPool*>(pool_ptr);
    QkNormRopeCtx ctx{
        qkv_bf16, q_norm_w, k_norm_w, cos_bf16, sin_bf16,
        q_out, k_out, v_out, k_prefix, v_prefix,
        M, H, KV, D, n_prefix, k_pref_stride, pool->total_threads, eps,
    };
    pool->run(qk_norm_rope_worker, &ctx);
}

void amd_sdpa_causal_gqa_bf16(
    void* pool_ptr,
    const uint16_t* Q_bf16,
    const uint16_t* K_bf16,
    const uint16_t* V_bf16,
    uint16_t* Out_bf16,
    int M, int H, int KV, int D, int n_prefix
) {
    auto* pool = static_cast<NumaPool*>(pool_ptr);
    SdpaCtx ctx;
    ctx.Q = Q_bf16;
    ctx.K = K_bf16;
    ctx.V = V_bf16;
    ctx.Out = Out_bf16;
    ctx.M = M;
    ctx.H = H;
    ctx.KV = KV;
    ctx.D = D;
    ctx.n_prefix = n_prefix;
    ctx.L_kv = n_prefix + M;
    ctx.total_threads = pool->total_threads;
    ctx.scale = 1.0f / std::sqrt(static_cast<float>(D));
    ctx.next_task.store(0, std::memory_order_relaxed);
    pool->run(sdpa_causal_gqa_worker, &ctx);
}

} // extern "C"
