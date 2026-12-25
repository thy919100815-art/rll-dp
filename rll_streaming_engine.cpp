#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <io.h>
#else
#include <unistd.h>
#include <sys/resource.h>
#endif

// ============================================================================
// OS Process Physical Memory (RSS) & Standard CRC-64-ECMA Checksum
// ============================================================================
struct MemStats {
    double peak_rss_mib = 0.0;
    double working_set_mib = 0.0;
};

static MemStats get_memory_info_mib() {
    MemStats ms;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        ms.peak_rss_mib = static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
        ms.working_set_mib = static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
        double rss_mib = static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
        double rss_mib = static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
        ms.peak_rss_mib = rss_mib;
        ms.working_set_mib = rss_mib;
    }
#endif
    return ms;
}

static inline uint64_t crc64_ecma_update(uint64_t crc, const void* data, size_t nbytes) {
    static const uint64_t* tbl = []() {
        static uint64_t t[256];
        constexpr uint64_t POLY = 0xC96C5795D7870F42ULL; // Reflected ECMA-182 polynomial
        for (uint64_t i = 0; i < 256; ++i) {
            uint64_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1ULL) ? ((c >> 1) ^ POLY) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint64_t c = crc ^ 0xFFFFFFFFFFFFFFFFULL;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        c = tbl[(c ^ p[i]) & 0xFFULL] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFFFFFFFFFULL;
}

// ============================================================================
// Persistent Thread Pool
// ============================================================================
class ThreadPool {
public:
    explicit ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)), stop_(false), task_id_(0), active_(0) {
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++task_id_;
        }
        cv_start_.notify_all();
        for (auto& th : workers_) th.join();
    }
    int num_threads() const { return n_threads_; }

    template <typename Fn>
    void parallel_for_chunks(Fn&& fn) {
        if (n_threads_ == 1) {
            fn(0);
            return;
        }
        cur_fn_ = std::ref(fn);
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_ = n_threads_ - 1;
            ++task_id_;
        }
        cv_start_.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return active_ == 0; });
    }

private:
    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_start_.wait(lk, [&]() { return task_id_ != seen; });
            seen = task_id_;
            bool is_stop = stop_;
            lk.unlock();
            if (is_stop) return;
            cur_fn_(tid);
            lk.lock();
            if (--active_ == 0) cv_done_.notify_one();
            lk.unlock();
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    bool stop_;
    uint64_t task_id_;
    int active_;
    std::function<void(int)> cur_fn_;
};

// ============================================================================
// Deterministic SplitMix64 + Exact Canonne Discrete Gaussian + 3-pt PAVA
// ============================================================================
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    inline uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline double next_uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline bool bernoulli(double p) {
        if (p <= 0.0) return false;
        if (p >= 1.0) return true;
        return next_uniform01() < p;
    }
};

// Canonne-Kamath-Steinke (2020) Discrete Gaussian N_Z(0, sigma^2) sampler.
// Note: Uses IEEE-754 double log/exp for rejection acceptance and deterministic SplitMix64
// benchmark RNG for timing reproducibility; production deployments should use exact
// rational sampling and an OS CSPRNG.
static int64_t sample_discrete_gaussian(double sigma, SplitMix64& rng) {
    if (sigma <= 0.0) return 0;
    const double t = std::floor(sigma) + 1.0;
    const double inv_t = 1.0 / t;
    const double log_1mp = -inv_t;
    const double sigma2 = sigma * sigma;
    const double target_shift = sigma2 / t;

    while (true) {
        // Sample Geom0(1 - exp(-1/t)) via inverse CDF cleanly in O(1)
        double u = std::max(1e-18, rng.next_uniform01());
        double y_mag_d = std::floor(std::log(u) / log_1mp);
        int64_t y_abs = static_cast<int64_t>(y_mag_d);
        if (y_abs == 0 && (rng.next_u64() & 1ULL)) {
            continue; // Symmetrized DLap rejection of -0 -> ensures exact DLap(t) normalization
        }
        int64_t sign = (rng.next_u64() & 1ULL) ? 1 : -1;
        int64_t y = sign * y_abs;
        double diff = static_cast<double>(y_abs) - target_shift;
        double acc_prob = std::exp(-(diff * diff) / (2.0 * sigma2));
        if (rng.bernoulli(acc_prob)) {
            return y;
        }
    }
}

// Exact 3-point weighted isotonic regression (W=7 <= W=30 <= W=90) + nonneg clip
static void pava_3win_nonneg(const double in[3], const double w[3], double out[3]) {
    double v0 = in[0], v1 = in[1], v2 = in[2];
    double w0 = w[0], w1 = w[1], w2 = w[2];
    if (v0 <= v1 && v1 <= v2) {
        out[0] = std::max(0.0, v0);
        out[1] = std::max(0.0, v1);
        out[2] = std::max(0.0, v2);
        return;
    }
    if (v0 > v1) {
        double m01 = (v0 * w0 + v1 * w1) / (w0 + w1);
        if (m01 <= v2) {
            out[0] = out[1] = std::max(0.0, m01);
            out[2] = std::max(0.0, v2);
            return;
        }
        double m012 = (v0 * w0 + v1 * w1 + v2 * w2) / (w0 + w1 + w2);
        out[0] = out[1] = out[2] = std::max(0.0, m012);
        return;
    }
    // v1 > v2
    double m12 = (v1 * w1 + v2 * w2) / (w1 + w2);
    if (v0 <= m12) {
        out[0] = std::max(0.0, v0);
        out[1] = out[2] = std::max(0.0, m12);
        return;
    }
    double m012 = (v0 * w0 + v1 * w1 + v2 * w2) / (w0 + w1 + w2);
    out[0] = out[1] = out[2] = std::max(0.0, m012);
}

// Exact 32-bit salted personal reset phase matching rll_dp_core.py bit-for-bit
static inline uint32_t personal_phase(uint32_t uid, uint32_t W) {
    uint32_t x = static_cast<uint32_t>(uid * 2654435761u + W * 2246822519u + 0x9E3779B9u);
    x ^= (x >> 16);
    x *= 0x85EBCA6Bu;
    x ^= (x >> 13);
    return x % W;
}

// ============================================================================
// Latency Summary Stats
// ============================================================================
struct LatencyStats {
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double max_ms = 0.0;
    double total_s = 0.0;
};

static LatencyStats compute_latency_stats(std::vector<double> ms_vec) {
    LatencyStats st;
    if (ms_vec.empty()) return st;
    double sum = 0.0;
    for (double x : ms_vec) sum += x;
    st.total_s = sum / 1000.0;
    st.mean_ms = sum / static_cast<double>(ms_vec.size());
    std::sort(ms_vec.begin(), ms_vec.end());
    auto pct = [&](double q) -> double {
        double pos = q * static_cast<double>(ms_vec.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(pos));
        size_t hi = std::min(ms_vec.size() - 1, lo + 1);
        double frac = pos - static_cast<double>(lo);
        return ms_vec[lo] * (1.0 - frac) + ms_vec[hi] * frac;
    };
    st.p50_ms = pct(0.50);
    st.p95_ms = pct(0.95);
    st.p99_ms = pct(0.99);
    st.max_ms = ms_vec.back();
    return st;
}

// ============================================================================
// 1. 1-Byte uint8 Distinct Operator (SoA layout, lock-free sharded parallelism)
// ============================================================================
class DistinctEngine {
public:
    static constexpr int K_WIN = 3;
    static constexpr uint8_t W_MAX = 90;
    static constexpr int W_LIST[3] = {7, 30, 90};
    static constexpr uint8_t THR[3] = {84, 61, 1};

    int32_t n_users = 0;
    int32_t m_svc = 5;
    int32_t q_den = 20;
    int32_t p_nums[3] = {11, 15, 17};
    // Certified Fixed 1/3 (Standard rho/3, m=5) scales from results/cert_bundle.json
    // (rows_full_precision["RLL-DP Coupled (Equal-MSE)"], p_nums={11,15,17}, q_den=20, 0 int violations).
    double sigma_m5[3] = {74.204724986093, 64.774251615544, 59.069093732577};
    double pava_w[3] = {1.0 / (88.85 * 88.85), 1.0 / (97.93 * 97.93), 1.0 / (112.13 * 112.13)};
    int32_t warmup_days = 91; // Algorithm 1 line 9: public release gated on day_id >= warmup_days (1-indexed t >= 92)
    bool public_ready = false;
    uint64_t master_seed = 20261201ULL;

    // State (SoA: m_svc contiguous arrays of uint8_t[n_users])
    std::vector<uint8_t> r_state;
    int32_t last_committed_day = -1;
    std::vector<int64_t> prev_D;     // [3 * m_svc]
    std::vector<int64_t> cur_D;      // [3 * m_svc]
    std::vector<int64_t> cur_Z;      // [3 * m_svc]
    std::vector<double> hat_D;       // [3 * m_svc]
    std::vector<double> pava_D;      // [3 * m_svc]
    std::vector<double> public_D;    // [3 * m_svc] (zeros while day_id < warmup_days)
    int64_t idempotent_skipped_days = 0;

    // Per-thread scratch for sharded ingestion without locks
    std::vector<std::vector<uint32_t>> shard_ev_u; // [n_threads * m_svc]

    void set_pava_weights(double w7, double w30, double w90) {
        if (w7 > 0.0 && w30 > 0.0 && w90 > 0.0) {
            pava_w[0] = w7;
            pava_w[1] = w30;
            pava_w[2] = w90;
        }
    }

    void init(int32_t nu, int32_t ms, int n_threads) {
        n_users = nu;
        m_svc = ms;
        r_state.assign(static_cast<size_t>(ms) * static_cast<size_t>(nu), 0);
        last_committed_day = -1;
        public_ready = false;
        prev_D.assign(3 * ms, 0);
        cur_D.assign(3 * ms, 0);
        cur_Z.assign(3 * ms, 0);
        hat_D.assign(3 * ms, 0.0);
        pava_D.assign(3 * ms, 0.0);
        public_D.assign(3 * ms, 0.0);
        idempotent_skipped_days = 0;
        shard_ev_u.assign(static_cast<size_t>(n_threads) * static_cast<size_t>(ms), {});
    }

    size_t state_payload_bytes() const {
        return r_state.size();
    }

    // Ingest day events + advance 1 day, returning whether actually executed (false if idempotent skip)
    bool step_day(
        int32_t day_id,
        const uint32_t* ev_u,
        const uint8_t* ev_s,
        size_t n_ev,
        ThreadPool& pool,
        bool sort_blocks = true
    ) {
        if (day_id <= last_committed_day) {
            ++idempotent_skipped_days;
            return false;
        }
        const int T = pool.num_threads();
        for (auto& v : shard_ev_u) v.clear();

        if (T == 1) {
            for (size_t i = 0; i < n_ev; ++i) {
                shard_ev_u[ev_s[i]].push_back(ev_u[i]);
            }
        } else {
            for (size_t i = 0; i < n_ev; ++i) {
                uint32_t u = ev_u[i];
                int tid = static_cast<int>((static_cast<uint64_t>(u) * static_cast<uint64_t>(T)) / static_cast<uint64_t>(n_users));
                if (tid >= T) tid = T - 1;
                while (tid + 1 < T && static_cast<int64_t>(u) >= (static_cast<int64_t>(n_users) * (tid + 1)) / T) ++tid;
                while (tid > 0 && static_cast<int64_t>(u) < (static_cast<int64_t>(n_users) * tid) / T) --tid;
                shard_ev_u[static_cast<size_t>(tid) * m_svc + ev_s[i]].push_back(u);
            }
        }

        std::vector<int64_t> local_counts(static_cast<size_t>(T) * 3 * m_svc, 0);

        pool.parallel_for_chunks([&](int tid) {
            int32_t u0 = static_cast<int32_t>((static_cast<int64_t>(n_users) * tid) / T);
            int32_t u1 = static_cast<int32_t>((static_cast<int64_t>(n_users) * (tid + 1)) / T);
            constexpr int32_t BLK = 16384; // 16 KB stays strictly inside L1d cache!

            for (int s = 0; s < m_svc; ++s) {
                uint8_t* __restrict__ p = r_state.data() + static_cast<size_t>(s) * static_cast<size_t>(n_users);
                auto& ev = shard_ev_u[static_cast<size_t>(tid) * m_svc + s];
                int64_t c7 = 0, c30 = 0, c90 = 0;

                if (sort_blocks && !ev.empty()) {
                    std::sort(ev.begin(), ev.end());
                    size_t ei = 0;
                    const size_t en = ev.size();
                    for (int32_t b0 = u0; b0 < u1; b0 += BLK) {
                        int32_t b1 = std::min(u1, b0 + BLK);
                        // Pass 1: decrement in L1
                        for (int32_t i = b0; i < b1; ++i) {
                            uint8_t v = p[i];
                            p[i] = v - (v != 0);
                        }
                        // Set active events inside [b0, b1) while block is in L1
                        while (ei < en && static_cast<int32_t>(ev[ei]) < b1) {
                            p[ev[ei]] = W_MAX;
                            ++ei;
                        }
                        // Count in L1 (branchless SIMD)
                        for (int32_t i = b0; i < b1; ++i) {
                            uint8_t v = p[i];
                            c90 += (v >= 1);
                            c30 += (v >= 61);
                            c7 += (v >= 84);
                        }
                    }
                } else {
                    for (int32_t b0 = u0; b0 < u1; b0 += BLK) {
                        int32_t b1 = std::min(u1, b0 + BLK);
                        for (int32_t i = b0; i < b1; ++i) {
                            uint8_t v = p[i];
                            p[i] = v - (v != 0);
                        }
                    }
                    for (uint32_t u : ev) {
                        p[u] = W_MAX;
                    }
                    for (int32_t b0 = u0; b0 < u1; b0 += BLK) {
                        int32_t b1 = std::min(u1, b0 + BLK);
                        for (int32_t i = b0; i < b1; ++i) {
                            uint8_t v = p[i];
                            c90 += (v >= 1);
                            c30 += (v >= 61);
                            c7 += (v >= 84);
                        }
                    }
                }

                size_t loff = (static_cast<size_t>(tid) * 3) * m_svc + s;
                local_counts[loff + 0 * m_svc] = c7;
                local_counts[loff + 1 * m_svc] = c30;
                local_counts[loff + 2 * m_svc] = c90;
            }
        });

        for (int w = 0; w < 3; ++w) {
            for (int s = 0; s < m_svc; ++s) {
                int64_t sum = 0;
                for (int t = 0; t < T; ++t) {
                    sum += local_counts[(static_cast<size_t>(t) * 3 + w) * m_svc + s];
                }
                int idx = w * m_svc + s;
                cur_D[idx] = sum;
                cur_Z[idx] = static_cast<int64_t>(q_den) * sum - static_cast<int64_t>(p_nums[w]) * prev_D[idx];
            }
        }

        // Deterministic Canonne Discrete Gaussian release + AR(1) IIR + 3-point PAVA
        SplitMix64 rng(master_seed ^ (static_cast<uint64_t>(day_id) * 0x9E3779B97F4A7C15ULL) ^ 0xD15714C7ULL);
        for (int s = 0; s < m_svc; ++s) {
            double tmp_in[3];
            for (int w = 0; w < 3; ++w) {
                int idx = w * m_svc + s;
                int64_t eta = sample_discrete_gaussian(static_cast<double>(q_den) * sigma_m5[w], rng);
                double z_noisy = static_cast<double>(cur_Z[idx] + eta);
                double gamma = static_cast<double>(p_nums[w]) / static_cast<double>(q_den);
                hat_D[idx] = gamma * hat_D[idx] + z_noisy / static_cast<double>(q_den);
                tmp_in[w] = hat_D[idx];
            }
            double tmp_out[3];
            pava_3win_nonneg(tmp_in, pava_w, tmp_out);
            for (int w = 0; w < 3; ++w) {
                pava_D[w * m_svc + s] = tmp_out[w];
                prev_D[w * m_svc + s] = cur_D[w * m_svc + s];
            }
        }
        public_ready = (day_id >= warmup_days);
        if (public_ready) {
            std::copy(pava_D.begin(), pava_D.end(), public_D.begin());
        } else {
            std::fill(public_D.begin(), public_D.end(), 0.0);
        }
        last_committed_day = day_id;
        return true;
    }

    uint64_t state_crc64() const {
        uint64_t h = 0ULL;
        h = crc64_ecma_update(h, &last_committed_day, sizeof(last_committed_day));
        h = crc64_ecma_update(h, r_state.data(), r_state.size());
        h = crc64_ecma_update(h, prev_D.data(), prev_D.size() * sizeof(int64_t));
        h = crc64_ecma_update(h, hat_D.data(), hat_D.size() * sizeof(double));
        return h;
    }
};

// ============================================================================
// 2. Compact O(K|A|) Hard-Reset Top-k Engine vs Dense O(W|A|) Ring Engine
// ============================================================================
static inline void topk_throttle_compact(
    uint32_t& cur_mask,
    uint8_t& rem,
    uint32_t tgt_mask,
    int tgt_sz,
    const float* __restrict__ sc,
    int /*n_cats*/
) {
    int cur_sz = __builtin_popcount(cur_mask);
    // Adds while cur_sz < tgt_sz and rem >= 1
    while (cur_sz < tgt_sz && rem >= 1) {
        int ba = -1;
        double best_sc = -1e300;
        uint32_t cand = tgt_mask & ~cur_mask;
        while (cand) {
            int a = __builtin_ctz(cand);
            cand &= (cand - 1);
            double s = static_cast<double>(sc[a]);
            if (ba < 0 || s > best_sc || (s == best_sc && a < ba)) {
                best_sc = s;
                ba = a;
            }
        }
        if (ba < 0) break;
        cur_mask |= (1u << ba);
        ++cur_sz;
        --rem;
    }
    // Paired swaps while rem >= 2 (matching rll_dp_core.py simulate_topk_compact_oA bit-for-bit!)
    while (rem >= 2) {
        uint32_t add_m = tgt_mask & ~cur_mask;
        uint32_t rem_m = cur_mask & ~tgt_mask;
        if (!add_m || !rem_m) break;
        int bin = -1;
        double b_in = -1e300;
        while (add_m) {
            int a = __builtin_ctz(add_m);
            add_m &= (add_m - 1);
            double s = static_cast<double>(sc[a]);
            if (bin < 0 || s > b_in || (s == b_in && a < bin)) {
                b_in = s;
                bin = a;
            }
        }
        int bout = -1;
        double b_out = 1e300;
        while (rem_m) {
            int a = __builtin_ctz(rem_m);
            rem_m &= (rem_m - 1);
            double s = static_cast<double>(sc[a]);
            // Python min(rem_c, key=lambda a: (float(dec_score[a]), -a)): tie breaks to LARGEST a!
            if (bout < 0 || s < b_out || (s == b_out && a > bout)) {
                b_out = s;
                bout = a;
            }
        }
        cur_mask |= (1u << bin);
        cur_mask &= ~(1u << bout);
        rem -= 2;
    }
    // Excess drops while cur_sz > tgt_sz and rem >= 1
    while (cur_sz > tgt_sz && rem >= 1) {
        uint32_t rem_m = cur_mask & ~tgt_mask;
        if (!rem_m) break;
        int bout = -1;
        double b_out = 1e300;
        while (rem_m) {
            int a = __builtin_ctz(rem_m);
            rem_m &= (rem_m - 1);
            double s = static_cast<double>(sc[a]);
            if (bout < 0 || s < b_out || (s == b_out && a > bout)) {
                b_out = s;
                bout = a;
            }
        }
        cur_mask &= ~(1u << bout);
        --cur_sz;
        --rem;
    }
}

static inline void topk_throttle_ring_exact(
    uint32_t& cur_mask,
    uint8_t& rem,
    uint32_t tgt_mask,
    int tgt_sz,
    const int32_t* __restrict__ wsum,
    int /*n_cats*/
) {
    // Matches _bench_ring / run_final_rev_extensions swaps_first=False AND core_v2 tie-breaking!
    int cur_sz = __builtin_popcount(cur_mask);
    while (cur_sz < tgt_sz && rem >= 1) {
        uint32_t add_m = tgt_mask & ~cur_mask;
        if (!add_m) break;
        int ba = -1;
        int32_t bsc = std::numeric_limits<int32_t>::min();
        while (add_m) {
            int a = __builtin_ctz(add_m);
            add_m &= (add_m - 1);
            int32_t s = wsum[a];
            if (ba < 0 || s > bsc || (s == bsc && a < ba)) {
                bsc = s;
                ba = a;
            }
        }
        cur_mask |= (1u << ba);
        ++cur_sz;
        --rem;
    }
    while (cur_sz > tgt_sz && rem >= 1) {
        uint32_t rem_m = cur_mask & ~tgt_mask;
        if (!rem_m) break;
        int bo = -1;
        int32_t bsc = std::numeric_limits<int32_t>::max();
        while (rem_m) {
            int a = __builtin_ctz(rem_m);
            rem_m &= (rem_m - 1);
            int32_t s = wsum[a];
            if (bo < 0 || s < bsc || (s == bsc && a < bo)) { // swaps_first=false -> smaller a drops first
                bsc = s;
                bo = a;
            }
        }
        cur_mask &= ~(1u << bo);
        --cur_sz;
        --rem;
    }
    while (rem >= 2) {
        uint32_t add_m = tgt_mask & ~cur_mask;
        uint32_t rem_m = cur_mask & ~tgt_mask;
        if (!add_m || !rem_m) break;
        int bi = -1;
        int32_t bsi = std::numeric_limits<int32_t>::min();
        while (add_m) {
            int a = __builtin_ctz(add_m);
            add_m &= (add_m - 1);
            int32_t s = wsum[a];
            if (bi < 0 || s > bsi || (s == bsi && a < bi)) {
                bsi = s;
                bi = a;
            }
        }
        int bo = -1;
        int32_t bso = std::numeric_limits<int32_t>::max();
        while (rem_m) {
            int a = __builtin_ctz(rem_m);
            rem_m &= (rem_m - 1);
            int32_t s = wsum[a];
            if (bo < 0 || s < bso || (s == bso && a < bo)) {
                bso = s;
                bo = a;
            }
        }
        cur_mask |= (1u << bi);
        cur_mask &= ~(1u << bo);
        rem -= 2;
    }
}

static inline int shard_of_user(uint32_t u, int32_t n_users, int T) {
    if (T <= 1) return 0;
    int tid = static_cast<int>((static_cast<uint64_t>(u) * static_cast<uint64_t>(T)) / static_cast<uint64_t>(n_users));
    if (tid >= T) tid = T - 1;
    while (tid + 1 < T && static_cast<int64_t>(u) >= (static_cast<int64_t>(n_users) * (tid + 1)) / T) ++tid;
    while (tid > 0 && static_cast<int64_t>(u) < (static_cast<int64_t>(n_users) * tid) / T) --tid;
    return tid;
}

class CompactTopkEngine {
public:
    static constexpr int K_WIN = 3;
    static constexpr int W_LIST[3] = {7, 30, 90};
    int32_t n_users = 0;
    int32_t n_cats = 20;
    int32_t B_cat = 4;
    int32_t topk_k = 3;
    int32_t last_committed_day = -1;
    // Certified Fixed 1/3 Top-k (Standard rho/3, B_cat=4, k=3) scales from results/cert_bundle.json
    // (topk_common_bound_certificate["B4"], p_nums={5,11,15}, q_den=20, 0 int violations on [1..995]).
    int32_t q_den = 20;
    int32_t p_nums[3] = {5, 11, 15}; // zeta = (0.25, 0.55, 0.75)
    double sigma_unit[3] = {158.48163252462393, 171.34305578218778, 157.10102107218947};
    uint64_t master_seed = 20261201ULL;

    struct WinState {
        int W = 30;
        float decay = 0.0f;
        std::vector<uint8_t> ttl;      // [n_users * n_cats]
        std::vector<float> score;      // [n_users * n_cats]
        std::vector<uint32_t> cur;     // [n_users]
        std::vector<uint8_t> rem;      // [n_users]
        std::vector<uint8_t> active;   // [n_users]
    };
    WinState ws[3];
    std::vector<int32_t> cur_V;  // [3 * n_cats]
    std::vector<int32_t> prev_V; // [3 * n_cats]
    std::vector<int64_t> cur_ZV; // [3 * n_cats]
    std::vector<double> hat_V;   // [3 * n_cats]

    struct TkEv {
        uint32_t u;
        uint8_t c;
        int32_t v;
    };
    std::vector<std::vector<TkEv>> shard_ev;

    void init(int32_t nu, int32_t nc, int32_t bcat, int32_t ktop, int n_threads) {
        n_users = nu;
        n_cats = nc;
        B_cat = bcat;
        topk_k = ktop;
        last_committed_day = -1;
        for (int iw = 0; iw < 3; ++iw) {
            ws[iw].W = W_LIST[iw];
            ws[iw].decay = static_cast<float>(1.0 - 1.0 / static_cast<double>(W_LIST[iw]));
            ws[iw].ttl.assign(static_cast<size_t>(nu) * nc, 0);
            ws[iw].score.assign(static_cast<size_t>(nu) * nc, 0.0f);
            ws[iw].cur.assign(nu, 0);
            ws[iw].rem.assign(nu, static_cast<uint8_t>(bcat));
            ws[iw].active.assign(nu, 0);
        }
        cur_V.assign(3 * nc, 0);
        prev_V.assign(3 * nc, 0);
        cur_ZV.assign(3 * nc, 0);
        hat_V.assign(3 * nc, 0.0);
        shard_ev.assign(n_threads, {});
    }

    size_t state_payload_bytes() const {
        size_t tot = 0;
        for (int iw = 0; iw < 3; ++iw) {
            tot += ws[iw].ttl.size();
            tot += ws[iw].score.size() * sizeof(float);
            tot += ws[iw].cur.size() * sizeof(uint32_t);
            tot += ws[iw].rem.size();
            tot += ws[iw].active.size();
        }
        return tot;
    }

    bool step_day(
        int32_t day_id,
        const uint32_t* ev_u,
        const uint8_t* ev_c,
        const int32_t* ev_v,
        size_t n_ev,
        ThreadPool& pool
    ) {
        if (day_id <= last_committed_day) return false;
        const int T = pool.num_threads();
        for (auto& s : shard_ev) s.clear();
        for (size_t i = 0; i < n_ev; ++i) {
            uint32_t u = ev_u[i];
            int tid = shard_of_user(u, n_users, T);
            shard_ev[tid].push_back({u, ev_c[i], ev_v[i]});
        }
        if (T > 1 || n_ev > 0) {
            pool.parallel_for_chunks([&](int tid) {
                auto& v = shard_ev[tid];
                std::sort(v.begin(), v.end(), [](const TkEv& a, const TkEv& b) {
                    if (a.u != b.u) return a.u < b.u;
                    return a.c < b.c;
                });
            });
        }

        std::vector<int32_t> local_V(static_cast<size_t>(T) * 3 * n_cats, 0);

        pool.parallel_for_chunks([&](int tid) {
            int32_t u0 = static_cast<int32_t>((static_cast<int64_t>(n_users) * tid) / T);
            int32_t u1 = static_cast<int32_t>((static_cast<int64_t>(n_users) * (tid + 1)) / T);
            const auto& ev = shard_ev[tid];
            const size_t en = ev.size();

            for (int iw = 0; iw < 3; ++iw) {
                WinState& st = ws[iw];
                const int W = st.W;
                const float dec = st.decay;
                const int mod_t = day_id % W;
                size_t ei = 0;
                int32_t* loc_v = local_V.data() + (static_cast<size_t>(tid) * 3 + iw) * n_cats;

                for (int32_t u = u0; u < u1; ++u) {
                    bool has_ev = (ei < en && ev[ei].u == static_cast<uint32_t>(u));
                    if (!st.active[u] && !has_ev) continue;

                    uint8_t* __restrict__ uttl = st.ttl.data() + static_cast<size_t>(u) * n_cats;
                    float* __restrict__ usc = st.score.data() + static_cast<size_t>(u) * n_cats;
                    bool is_rst = (static_cast<int32_t>(personal_phase(static_cast<uint32_t>(u), static_cast<uint32_t>(W))) == mod_t);

                    uint32_t act_bits = 0;
                    if (st.active[u]) {
                        for (int a = 0; a < n_cats; ++a) {
                            uint8_t ta = uttl[a];
                            uint8_t t_new = (ta > 0) ? static_cast<uint8_t>(ta - 1) : 0;
                            uttl[a] = t_new;
                            if (t_new > 0) {
                                act_bits |= (1u << a);
                                if (is_rst) {
                                    usc[a] = static_cast<float>(static_cast<double>(t_new) / static_cast<double>(W));
                                } else {
                                    usc[a] = usc[a] * dec;
                                }
                            } else {
                                usc[a] = 0.0f;
                            }
                        }
                    }

                    while (ei < en && ev[ei].u == static_cast<uint32_t>(u)) {
                        uint8_t c = ev[ei].c;
                        uttl[c] = static_cast<uint8_t>(W);
                        usc[c] = usc[c] + static_cast<float>(ev[ei].v);
                        act_bits |= (1u << c);
                        ++ei;
                    }

                    // Compute target top-k mask
                    uint32_t tgt_mask = 0;
                    int tgt_sz = 0;
                    if (act_bits) {
                        int n_act = __builtin_popcount(act_bits);
                        tgt_sz = std::min(topk_k, n_act);
                        uint32_t rem_bits = act_bits;
                        for (int ik = 0; ik < tgt_sz; ++ik) {
                            int best_a = -1;
                            double best_s = -1e300;
                            uint32_t scan = rem_bits;
                            while (scan) {
                                int a = __builtin_ctz(scan);
                                scan &= (scan - 1);
                                double s = static_cast<double>(usc[a]);
                                if (best_a < 0 || s > best_s || (s == best_s && a < best_a)) {
                                    best_s = s;
                                    best_a = a;
                                }
                            }
                            tgt_mask |= (1u << best_a);
                            rem_bits &= ~(1u << best_a);
                        }
                    }

                    uint32_t cm = st.cur[u];
                    uint8_t rm = st.rem[u];
                    if (is_rst) {
                        cm = tgt_mask;
                        rm = static_cast<uint8_t>(B_cat);
                    } else if (cm != tgt_mask && rm > 0) {
                        topk_throttle_compact(cm, rm, tgt_mask, tgt_sz, usc, n_cats);
                    }
                    st.cur[u] = cm;
                    st.rem[u] = rm;

                    uint32_t m = cm;
                    while (m) {
                        int a = __builtin_ctz(m);
                        m &= (m - 1);
                        ++loc_v[a];
                    }

                    st.active[u] = (act_bits != 0 || cm != 0 || rm != static_cast<uint8_t>(B_cat)) ? 1 : 0;
                }
            }
        });

        for (int iw = 0; iw < 3; ++iw) {
            for (int c = 0; c < n_cats; ++c) {
                int32_t s = 0;
                for (int t = 0; t < T; ++t) {
                    s += local_V[(static_cast<size_t>(t) * 3 + iw) * n_cats + c];
                }
                cur_V[iw * n_cats + c] = s;
            }
        }
        // Full Top-k noisy release: exact integer differencing + Discrete Gaussian + AR(1) IIR decode
        SplitMix64 rng(master_seed ^ (static_cast<uint64_t>(day_id) * 0x9E3779B97F4A7C15ULL) ^ 0x709C0DE1ULL);
        for (int iw = 0; iw < 3; ++iw) {
            double zeta = static_cast<double>(p_nums[iw]) / static_cast<double>(q_den);
            double sig_q = static_cast<double>(q_den) * sigma_unit[iw];
            for (int c = 0; c < n_cats; ++c) {
                int idx = iw * n_cats + c;
                int64_t z_val = static_cast<int64_t>(q_den) * static_cast<int64_t>(cur_V[idx])
                              - static_cast<int64_t>(p_nums[iw]) * static_cast<int64_t>(prev_V[idx]);
                cur_ZV[idx] = z_val;
                int64_t eta = sample_discrete_gaussian(sig_q, rng);
                hat_V[idx] = zeta * hat_V[idx] + static_cast<double>(z_val + eta) / static_cast<double>(q_den);
                prev_V[idx] = cur_V[idx];
            }
        }
        last_committed_day = day_id;
        return true;
    }

    uint64_t state_crc64() const {
        uint64_t h = 0ULL;
        h = crc64_ecma_update(h, &last_committed_day, sizeof(last_committed_day));
        for (int iw = 0; iw < 3; ++iw) {
            h = crc64_ecma_update(h, ws[iw].ttl.data(), ws[iw].ttl.size());
            h = crc64_ecma_update(h, ws[iw].score.data(), ws[iw].score.size() * sizeof(float));
            h = crc64_ecma_update(h, ws[iw].cur.data(), ws[iw].cur.size() * sizeof(uint32_t));
            h = crc64_ecma_update(h, ws[iw].rem.data(), ws[iw].rem.size());
        }
        h = crc64_ecma_update(h, prev_V.data(), prev_V.size() * sizeof(int32_t));
        h = crc64_ecma_update(h, hat_V.data(), hat_V.size() * sizeof(double));
        return h;
    }
};

class DenseRingTopkEngine {
public:
    static constexpr int K_WIN = 3;
    static constexpr int W_LIST[3] = {7, 30, 90};
    int32_t n_users = 0;
    int32_t n_cats = 20;
    int32_t B_cat = 4;
    int32_t topk_k = 3;
    int32_t last_committed_day = -1;

    struct WinRing {
        int W = 30;
        std::vector<int32_t> ring;   // [W * n_users * n_cats]
        std::vector<int32_t> wsum;   // [n_users * n_cats]
        std::vector<uint32_t> cur;   // [n_users]
        std::vector<uint8_t> rem;    // [n_users]
    };
    WinRing wr[3];
    std::vector<int32_t> cur_V;

    struct TkEv { uint32_t u; uint8_t c; int32_t v; };
    std::vector<std::vector<TkEv>> shard_ev;

    void init(int32_t nu, int32_t nc, int32_t bcat, int32_t ktop, int n_threads) {
        n_users = nu;
        n_cats = nc;
        B_cat = bcat;
        topk_k = ktop;
        last_committed_day = -1;
        for (int iw = 0; iw < 3; ++iw) {
            wr[iw].W = W_LIST[iw];
            wr[iw].ring.assign(static_cast<size_t>(W_LIST[iw]) * nu * nc, 0);
            wr[iw].wsum.assign(static_cast<size_t>(nu) * nc, 0);
            wr[iw].cur.assign(nu, 0);
            wr[iw].rem.assign(nu, static_cast<uint8_t>(bcat));
        }
        cur_V.assign(3 * nc, 0);
        shard_ev.assign(n_threads, {});
    }

    size_t state_payload_bytes() const {
        size_t tot = 0;
        for (int iw = 0; iw < 3; ++iw) {
            tot += wr[iw].ring.size() * sizeof(int32_t);
            tot += wr[iw].wsum.size() * sizeof(int32_t);
            tot += wr[iw].cur.size() * sizeof(uint32_t);
            tot += wr[iw].rem.size();
        }
        return tot;
    }

    bool step_day(
        int32_t day_id,
        const uint32_t* ev_u,
        const uint8_t* ev_c,
        const int32_t* ev_v,
        size_t n_ev,
        ThreadPool& pool
    ) {
        if (day_id <= last_committed_day) return false;
        const int T = pool.num_threads();
        for (auto& s : shard_ev) s.clear();
        for (size_t i = 0; i < n_ev; ++i) {
            uint32_t u = ev_u[i];
            int tid = shard_of_user(u, n_users, T);
            shard_ev[tid].push_back({u, ev_c[i], ev_v[i]});
        }
        pool.parallel_for_chunks([&](int tid) {
            auto& v = shard_ev[tid];
            std::sort(v.begin(), v.end(), [](const TkEv& a, const TkEv& b) {
                if (a.u != b.u) return a.u < b.u;
                return a.c < b.c;
            });
        });

        std::vector<int32_t> local_V(static_cast<size_t>(T) * 3 * n_cats, 0);
        pool.parallel_for_chunks([&](int tid) {
            int32_t u0 = static_cast<int32_t>((static_cast<int64_t>(n_users) * tid) / T);
            int32_t u1 = static_cast<int32_t>((static_cast<int64_t>(n_users) * (tid + 1)) / T);
            const auto& ev = shard_ev[tid];
            const size_t en = ev.size();

            for (int iw = 0; iw < 3; ++iw) {
                WinRing& st = wr[iw];
                const int W = st.W;
                const int slot = day_id % W;
                int32_t* __restrict__ rg_slot = st.ring.data() + static_cast<size_t>(slot) * n_users * n_cats;
                int32_t* loc_v = local_V.data() + (static_cast<size_t>(tid) * 3 + iw) * n_cats;
                size_t ei = 0;

                // Full dense ring eviction + wsum update across [u0, u1)
                for (int32_t u = u0; u < u1; ++u) {
                    int32_t* __restrict__ usum = st.wsum.data() + static_cast<size_t>(u) * n_cats;
                    int32_t* __restrict__ urgs = rg_slot + static_cast<size_t>(u) * n_cats;
                    for (int a = 0; a < n_cats; ++a) {
                        int32_t oldv = urgs[a];
                        if (oldv != 0) {
                            usum[a] -= oldv;
                            urgs[a] = 0;
                        }
                    }
                    while (ei < en && ev[ei].u == static_cast<uint32_t>(u)) {
                        uint8_t c = ev[ei].c;
                        int32_t vv = ev[ei].v;
                        urgs[c] += vv;
                        usum[c] += vv;
                        ++ei;
                    }

                    uint32_t act_bits = 0;
                    for (int a = 0; a < n_cats; ++a) {
                        if (usum[a] > 0) act_bits |= (1u << a);
                    }
                    uint32_t tgt_mask = 0;
                    int tgt_sz = 0;
                    if (act_bits) {
                        int n_act = __builtin_popcount(act_bits);
                        tgt_sz = std::min(topk_k, n_act);
                        uint32_t rem_bits = act_bits;
                        for (int ik = 0; ik < tgt_sz; ++ik) {
                            int best_a = -1;
                            int32_t best_s = std::numeric_limits<int32_t>::min();
                            uint32_t scan = rem_bits;
                            while (scan) {
                                int a = __builtin_ctz(scan);
                                scan &= (scan - 1);
                                int32_t s = usum[a];
                                if (best_a < 0 || s > best_s || (s == best_s && a < best_a)) {
                                    best_s = s;
                                    best_a = a;
                                }
                            }
                            tgt_mask |= (1u << best_a);
                            rem_bits &= ~(1u << best_a);
                        }
                    }

                    bool is_rst = (static_cast<int32_t>(personal_phase(static_cast<uint32_t>(u), static_cast<uint32_t>(W))) == slot);
                    uint32_t cm = st.cur[u];
                    uint8_t rm = st.rem[u];
                    if (is_rst) {
                        cm = tgt_mask;
                        rm = static_cast<uint8_t>(B_cat);
                    } else if ((act_bits != 0 || cm != 0) && cm != tgt_mask && rm > 0) {
                        topk_throttle_ring_exact(cm, rm, tgt_mask, tgt_sz, usum, n_cats);
                    }
                    st.cur[u] = cm;
                    st.rem[u] = rm;

                    uint32_t m = cm;
                    while (m) {
                        int a = __builtin_ctz(m);
                        m &= (m - 1);
                        ++loc_v[a];
                    }
                }
            }
        });

        for (int iw = 0; iw < 3; ++iw) {
            for (int c = 0; c < n_cats; ++c) {
                int32_t s = 0;
                for (int t = 0; t < T; ++t) s += local_V[(static_cast<size_t>(t) * 3 + iw) * n_cats + c];
                cur_V[iw * n_cats + c] = s;
            }
        }
        last_committed_day = day_id;
        return true;
    }
};

// ============================================================================
// 3. Per-Service Clipped Additive Operator (for 3-Family Amazon Replay)
// ============================================================================
class AdditiveEngine {
public:
    int32_t n_users = 0;
    int32_t m_svc = 5;
    int32_t C_clip = 50;
    // Certified Fixed 1/3 Additive (Standard rho/3, m=5, C=50) scale from results/cert_bundle.json
    // (additive_m5_certificate.sigma_daily_per_svc).
    double sigma_add = 4854.321444702774;
    uint64_t master_seed = 20261201ULL;
    std::vector<int32_t> daily_acc; // [n_users * m_svc], cleared O(DAU)
    std::vector<int64_t> cur_sum;   // [m_svc]
    std::vector<double> noisy_sum;  // [m_svc]
    std::vector<uint32_t> touched;

    void init(int32_t nu, int32_t ms, int32_t c_clip) {
        n_users = nu;
        m_svc = ms;
        C_clip = c_clip;
        daily_acc.assign(static_cast<size_t>(nu) * ms, 0);
        cur_sum.assign(ms, 0);
        noisy_sum.assign(ms, 0.0);
        touched.reserve(32768);
    }

    size_t state_payload_bytes() const { return daily_acc.size() * sizeof(int32_t); }

    void step_day(int32_t day_id, const uint32_t* ev_u, const uint8_t* ev_s, const int32_t* ev_v, size_t n_ev) {
        touched.clear();
        std::fill(cur_sum.begin(), cur_sum.end(), 0);
        for (size_t i = 0; i < n_ev; ++i) {
            size_t idx = static_cast<size_t>(ev_u[i]) * m_svc + ev_s[i];
            if (daily_acc[idx] == 0) touched.push_back(static_cast<uint32_t>(idx));
            daily_acc[idx] += ev_v[i];
        }
        for (uint32_t idx : touched) {
            int s = static_cast<int>(idx % static_cast<uint32_t>(m_svc));
            int32_t c = daily_acc[idx];
            cur_sum[s] += (c > C_clip) ? C_clip : c;
            daily_acc[idx] = 0;
        }
        SplitMix64 rng(master_seed ^ (static_cast<uint64_t>(day_id) * 0x9E3779B97F4A7C15ULL) ^ 0xADD171FEULL);
        for (int s = 0; s < m_svc; ++s) {
            int64_t eta = sample_discrete_gaussian(sigma_add, rng);
            noisy_sum[s] = static_cast<double>(cur_sum[s] + eta);
        }
    }
};

// ============================================================================
// 4. Atomic Versioned Binary Checkpointing (Distinct +/- CompactTopk)
// ============================================================================
struct CkptHeader {
    char magic[8];
    uint32_t version;
    uint32_t flags; // bit0=has_distinct, bit1=has_topk
    int32_t last_committed_day;
    int32_t n_users;
    int32_t m_svc;
    int32_t n_cats;
    int32_t B_cat;
    int32_t topk_k;
    int32_t reserved;
    uint64_t payload_bytes;
    uint64_t payload_crc64;
};

static bool save_checkpoint_atomic(
    const std::string& path,
    const DistinctEngine& de,
    const CompactTopkEngine* tk
) {
    CkptHeader hdr{};
    std::memcpy(hdr.magic, "RLLCHK01", 8);
    hdr.version = 1;
    hdr.flags = 1u | (tk ? 2u : 0u);
    hdr.last_committed_day = de.last_committed_day;
    hdr.n_users = de.n_users;
    hdr.m_svc = de.m_svc;
    hdr.n_cats = tk ? tk->n_cats : 0;
    hdr.B_cat = tk ? tk->B_cat : 0;
    hdr.topk_k = tk ? tk->topk_k : 0;

    std::vector<std::pair<const void*, size_t>> segs;
    segs.push_back({de.r_state.data(), de.r_state.size()});
    segs.push_back({de.prev_D.data(), de.prev_D.size() * sizeof(int64_t)});
    segs.push_back({de.cur_D.data(), de.cur_D.size() * sizeof(int64_t)});
    segs.push_back({de.hat_D.data(), de.hat_D.size() * sizeof(double)});
    if (tk) {
        for (int iw = 0; iw < 3; ++iw) {
            segs.push_back({tk->ws[iw].ttl.data(), tk->ws[iw].ttl.size()});
            segs.push_back({tk->ws[iw].score.data(), tk->ws[iw].score.size() * sizeof(float)});
            segs.push_back({tk->ws[iw].cur.data(), tk->ws[iw].cur.size() * sizeof(uint32_t)});
            segs.push_back({tk->ws[iw].rem.data(), tk->ws[iw].rem.size()});
            segs.push_back({tk->ws[iw].active.data(), tk->ws[iw].active.size()});
        }
        segs.push_back({tk->cur_V.data(), tk->cur_V.size() * sizeof(int32_t)});
        segs.push_back({tk->prev_V.data(), tk->prev_V.size() * sizeof(int32_t)});
        segs.push_back({tk->hat_V.data(), tk->hat_V.size() * sizeof(double)});
    }

    uint64_t crc = 0ULL;
    uint64_t tot_bytes = 0;
    for (const auto& sg : segs) {
        tot_bytes += sg.second;
        crc = crc64_ecma_update(crc, sg.first, sg.second);
    }
    hdr.payload_bytes = tot_bytes;
    hdr.payload_crc64 = crc;

    std::string tmp_path = path + ".tmp";
    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) return false;
    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    constexpr size_t CHUNK = 32ULL * 1024ULL * 1024ULL;
    for (const auto& sg : segs) {
        if (!ok) break;
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(sg.first);
        size_t rem_b = sg.second;
        while (rem_b > 0) {
            size_t take = std::min(CHUNK, rem_b);
            if (std::fwrite(ptr, 1, take, fp) != take) { ok = false; break; }
            ptr += take;
            rem_b -= take;
        }
    }
    if (ok && std::fflush(fp) != 0) ok = false;
#ifdef _WIN32
    if (ok && _commit(_fileno(fp)) != 0) ok = false;
#else
    if (ok && ::fsync(fileno(fp)) != 0) ok = false;
#endif
    std::fclose(fp);
    if (!ok) return false;

#ifdef _WIN32
    bool moved = false;
    for (int retry = 0; retry < 25; ++retry) {
        if (MoveFileExA(tmp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            moved = true;
            break;
        }
        DWORD err = GetLastError();
        if (err == ERROR_SHARING_VIOLATION || err == ERROR_ACCESS_DENIED) {
            Sleep(25);
            continue;
        }
        break;
    }
    if (!moved) {
        std::fprintf(stderr, "MoveFileExA failed err=%lu\n", static_cast<unsigned long>(GetLastError()));
        return false;
    }
#else
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) return false;
#endif
    return true;
}

static bool load_checkpoint(
    const std::string& path,
    DistinctEngine& de,
    CompactTopkEngine* tk,
    int n_threads
) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    CkptHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) { std::fclose(fp); return false; }
    if (std::memcmp(hdr.magic, "RLLCHK01", 8) != 0 || hdr.version != 1) { std::fclose(fp); return false; }

    de.init(hdr.n_users, hdr.m_svc, n_threads);
    de.last_committed_day = hdr.last_committed_day;
    de.public_ready = (hdr.last_committed_day >= de.warmup_days);
    std::vector<std::pair<void*, size_t>> segs;
    segs.push_back({de.r_state.data(), de.r_state.size()});
    segs.push_back({de.prev_D.data(), de.prev_D.size() * sizeof(int64_t)});
    segs.push_back({de.cur_D.data(), de.cur_D.size() * sizeof(int64_t)});
    segs.push_back({de.hat_D.data(), de.hat_D.size() * sizeof(double)});
    if (tk && (hdr.flags & 2u)) {
        tk->init(hdr.n_users, hdr.n_cats, hdr.B_cat, hdr.topk_k, n_threads);
        tk->last_committed_day = hdr.last_committed_day;
        for (int iw = 0; iw < 3; ++iw) {
            segs.push_back({tk->ws[iw].ttl.data(), tk->ws[iw].ttl.size()});
            segs.push_back({tk->ws[iw].score.data(), tk->ws[iw].score.size() * sizeof(float)});
            segs.push_back({tk->ws[iw].cur.data(), tk->ws[iw].cur.size() * sizeof(uint32_t)});
            segs.push_back({tk->ws[iw].rem.data(), tk->ws[iw].rem.size()});
            segs.push_back({tk->ws[iw].active.data(), tk->ws[iw].active.size()});
        }
        segs.push_back({tk->cur_V.data(), tk->cur_V.size() * sizeof(int32_t)});
        segs.push_back({tk->prev_V.data(), tk->prev_V.size() * sizeof(int32_t)});
        segs.push_back({tk->hat_V.data(), tk->hat_V.size() * sizeof(double)});
    }

    uint64_t crc = 0ULL;
    uint64_t tot = 0;
    constexpr size_t CHUNK = 32ULL * 1024ULL * 1024ULL;
    for (auto& sg : segs) {
        uint8_t* ptr = reinterpret_cast<uint8_t*>(sg.first);
        size_t rem_b = sg.second;
        while (rem_b > 0) {
            size_t take = std::min(CHUNK, rem_b);
            if (std::fread(ptr, 1, take, fp) != take) {
                std::fclose(fp);
                return false;
            }
            ptr += take;
            rem_b -= take;
        }
        tot += sg.second;
        crc = crc64_ecma_update(crc, sg.first, sg.second);
    }
    std::fclose(fp);
    return (tot == hdr.payload_bytes && crc == hdr.payload_crc64);
}

// ============================================================================
// 5. Binary Stream Loader ("RLLSTR01")
// ============================================================================
struct StreamDataset {
    int32_t n_users = 0, m_svc = 5, n_cats = 20, T_total = 0;
    int64_t n_dist = 0, n_tk = 0, n_add = 0;
    std::vector<int64_t> dist_off, tk_off, add_off;
    std::vector<uint32_t> dist_u, tk_u, add_u;
    std::vector<uint8_t> dist_s, tk_c, add_s;
    std::vector<int32_t> tk_v, add_v;
};

static bool load_stream_bin(const std::string& path, StreamDataset& ds) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    char magic[8];
    if (std::fread(magic, 8, 1, fp) != 1 || std::memcmp(magic, "RLLSTR01", 8) != 0) {
        std::fclose(fp);
        return false;
    }
    int32_t ints[4];
    int64_t counts[3];
    if (std::fread(ints, sizeof(int32_t), 4, fp) != 4 || std::fread(counts, sizeof(int64_t), 3, fp) != 3) {
        std::fclose(fp);
        return false;
    }
    ds.n_users = ints[0]; ds.m_svc = ints[1]; ds.n_cats = ints[2]; ds.T_total = ints[3];
    ds.n_dist = counts[0]; ds.n_tk = counts[1]; ds.n_add = counts[2];

    ds.dist_off.resize(ds.T_total + 1);
    ds.tk_off.resize(ds.T_total + 1);
    ds.add_off.resize(ds.T_total + 1);
    if (std::fread(ds.dist_off.data(), sizeof(int64_t), ds.T_total + 1, fp) != static_cast<size_t>(ds.T_total + 1)) return false;
    ds.dist_u.resize(ds.n_dist);
    ds.dist_s.resize(ds.n_dist);
    if (ds.n_dist > 0) {
        if (std::fread(ds.dist_u.data(), sizeof(uint32_t), ds.n_dist, fp) != static_cast<size_t>(ds.n_dist)) return false;
        if (std::fread(ds.dist_s.data(), sizeof(uint8_t), ds.n_dist, fp) != static_cast<size_t>(ds.n_dist)) return false;
    }

    if (std::fread(ds.tk_off.data(), sizeof(int64_t), ds.T_total + 1, fp) != static_cast<size_t>(ds.T_total + 1)) return false;
    ds.tk_u.resize(ds.n_tk);
    ds.tk_c.resize(ds.n_tk);
    ds.tk_v.resize(ds.n_tk);
    if (ds.n_tk > 0) {
        if (std::fread(ds.tk_u.data(), sizeof(uint32_t), ds.n_tk, fp) != static_cast<size_t>(ds.n_tk)) return false;
        if (std::fread(ds.tk_c.data(), sizeof(uint8_t), ds.n_tk, fp) != static_cast<size_t>(ds.n_tk)) return false;
        if (std::fread(ds.tk_v.data(), sizeof(int32_t), ds.n_tk, fp) != static_cast<size_t>(ds.n_tk)) return false;
    }

    if (std::fread(ds.add_off.data(), sizeof(int64_t), ds.T_total + 1, fp) != static_cast<size_t>(ds.T_total + 1)) return false;
    ds.add_u.resize(ds.n_add);
    ds.add_s.resize(ds.n_add);
    ds.add_v.resize(ds.n_add);
    if (ds.n_add > 0) {
        if (std::fread(ds.add_u.data(), sizeof(uint32_t), ds.n_add, fp) != static_cast<size_t>(ds.n_add)) return false;
        if (std::fread(ds.add_s.data(), sizeof(uint8_t), ds.n_add, fp) != static_cast<size_t>(ds.n_add)) return false;
        if (std::fread(ds.add_v.data(), sizeof(int32_t), ds.n_add, fp) != static_cast<size_t>(ds.n_add)) return false;
    }
    std::fclose(fp);
    return true;
}

// ============================================================================
// 6. Mode Drivers
// ============================================================================
static int run_scale_distinct(int32_t n_users, int n_days, int n_threads, const std::string& ckpt_path) {
    ThreadPool pool(n_threads);
    DistinctEngine de;
    de.init(n_users, 5, n_threads);

    size_t dau_ev = std::max<size_t>(1000, static_cast<size_t>(0.02 * static_cast<double>(n_users)));
    std::vector<uint32_t> ev_u(dau_ev);
    std::vector<uint8_t> ev_s(dau_ev);
    std::vector<double> day_ms;
    day_ms.reserve(n_days);

    uint64_t checksum_d = 0;
    for (int d = 0; d < n_days; ++d) {
        // Pre-populate synthetic 2%-DAU day outside step_day timing
        SplitMix64 gen(1234567ULL + static_cast<uint64_t>(d) * 999983ULL);
        for (size_t i = 0; i < dau_ev; ++i) {
            ev_u[i] = static_cast<uint32_t>(gen.next_u64() % static_cast<uint64_t>(n_users));
            ev_s[i] = static_cast<uint8_t>(gen.next_u64() % 5ULL);
        }
        auto t0 = std::chrono::steady_clock::now();
        de.step_day(d, ev_u.data(), ev_s.data(), dau_ev, pool, true);
        auto t1 = std::chrono::steady_clock::now();
        day_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        for (int k = 0; k < 15; ++k) checksum_d ^= static_cast<uint64_t>(de.cur_D[k]);
    }

    auto lat = compute_latency_stats(day_ms);
    double total_events = static_cast<double>(dau_ev) * static_cast<double>(n_days);
    double throughput_mev_s = (total_events / 1e6) / std::max(1e-9, lat.total_s);

    // Measure atomic checkpoint write & crash restore
    double ckpt_write_ms = 0.0, ckpt_restore_ms = 0.0, ckpt_size_mib = 0.0;
    bool ckpt_ok = false;
    if (!ckpt_path.empty()) {
        uint64_t crc_before = de.state_crc64();
        auto tw0 = std::chrono::steady_clock::now();
        bool w_ok = save_checkpoint_atomic(ckpt_path, de, nullptr);
        auto tw1 = std::chrono::steady_clock::now();
        ckpt_write_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        FILE* fp = std::fopen(ckpt_path.c_str(), "rb");
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            long sz = std::ftell(fp);
            ckpt_size_mib = static_cast<double>(sz) / (1024.0 * 1024.0);
            std::fclose(fp);
        }

        // Destroy original state buffer? Reuse a fresh DistinctEngine if N <= 50M, else reuse de in-place after wiping!
        std::vector<uint8_t>().swap(de.r_state); // release r_state so restore stays within same RSS footprint!
        auto tr0 = std::chrono::steady_clock::now();
        bool r_ok = load_checkpoint(ckpt_path, de, nullptr, n_threads);
        auto tr1 = std::chrono::steady_clock::now();
        ckpt_restore_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
        ckpt_ok = w_ok && r_ok && (de.state_crc64() == crc_before);
        std::remove(ckpt_path.c_str());
    }

    auto ms = get_memory_info_mib();
    double payload_mib = static_cast<double>(static_cast<size_t>(n_users) * 5ULL) / (1024.0 * 1024.0);

    std::cout << std::setprecision(10)
              << "{\"mode\":\"scale_distinct\""
              << ",\"n_users\":" << n_users
              << ",\"m_services\":5"
              << ",\"n_days\":" << n_days
              << ",\"n_threads\":" << n_threads
              << ",\"dau_events_per_day\":" << dau_ev
              << ",\"state_payload_mib\":" << payload_mib
              << ",\"peak_rss_mib\":" << ms.peak_rss_mib
              << ",\"throughput_mev_s\":" << throughput_mev_s
              << ",\"latency_ms\":{\"mean\":" << lat.mean_ms << ",\"p50\":" << lat.p50_ms
              << ",\"p95\":" << lat.p95_ms << ",\"p99\":" << lat.p99_ms << ",\"max\":" << lat.max_ms << "}"
              << ",\"ckpt_write_ms\":" << ckpt_write_ms
              << ",\"ckpt_restore_ms\":" << ckpt_restore_ms
              << ",\"ckpt_size_mib\":" << ckpt_size_mib
              << ",\"ckpt_crc_verified\":" << (ckpt_ok ? "true" : "false")
              << ",\"checksum_d\":" << checksum_d
              << "}\n";
    return ckpt_path.empty() || ckpt_ok ? 0 : 2;
}

static int run_verify_dataset(
    const std::string& in_path,
    const std::string& out_path,
    int n_threads,
    const std::string& variant
) {
    StreamDataset ds;
    if (!load_stream_bin(in_path, ds)) return 1;
    ThreadPool pool(n_threads);

    DistinctEngine de;
    de.init(ds.n_users, ds.m_svc, n_threads);
    bool use_ring = (variant == "ring");
    CompactTopkEngine tk_c;
    DenseRingTopkEngine tk_r;
    if (use_ring) tk_r.init(ds.n_users, ds.n_cats, 4, 3, n_threads);
    else tk_c.init(ds.n_users, ds.n_cats, 4, 3, n_threads);

    const int32_t T_tot = ds.T_total;
    std::vector<int64_t> out_D(static_cast<size_t>(T_tot) * 3 * ds.m_svc);
    std::vector<int64_t> out_Z(static_cast<size_t>(T_tot) * 3 * ds.m_svc);
    std::vector<int32_t> out_V(static_cast<size_t>(T_tot) * 3 * ds.n_cats);
    std::vector<double> day_dist_ms(T_tot), day_tk_ms(T_tot), day_tot_ms(T_tot);

    for (int32_t t = 0; t < T_tot; ++t) {
        size_t d0 = static_cast<size_t>(ds.dist_off[t]), d1 = static_cast<size_t>(ds.dist_off[t + 1]);
        size_t k0 = static_cast<size_t>(ds.tk_off[t]), k1 = static_cast<size_t>(ds.tk_off[t + 1]);

        auto t0 = std::chrono::steady_clock::now();
        de.step_day(t, ds.dist_u.data() + d0, ds.dist_s.data() + d0, d1 - d0, pool, true);
        auto t1 = std::chrono::steady_clock::now();
        if (use_ring) {
            tk_r.step_day(t, ds.tk_u.data() + k0, ds.tk_c.data() + k0, ds.tk_v.data() + k0, k1 - k0, pool);
        } else {
            tk_c.step_day(t, ds.tk_u.data() + k0, ds.tk_c.data() + k0, ds.tk_v.data() + k0, k1 - k0, pool);
        }
        auto t2 = std::chrono::steady_clock::now();

        day_dist_ms[t] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        day_tk_ms[t] = std::chrono::duration<double, std::milli>(t2 - t1).count();
        day_tot_ms[t] = day_dist_ms[t] + day_tk_ms[t];

        std::memcpy(&out_D[static_cast<size_t>(t) * 3 * ds.m_svc], de.cur_D.data(), sizeof(int64_t) * 3 * ds.m_svc);
        std::memcpy(&out_Z[static_cast<size_t>(t) * 3 * ds.m_svc], de.cur_Z.data(), sizeof(int64_t) * 3 * ds.m_svc);
        const int32_t* vp = use_ring ? tk_r.cur_V.data() : tk_c.cur_V.data();
        std::memcpy(&out_V[static_cast<size_t>(t) * 3 * ds.n_cats], vp, sizeof(int32_t) * 3 * ds.n_cats);
    }

    if (!out_path.empty()) {
        FILE* fp = std::fopen(out_path.c_str(), "wb");
        if (!fp) return 2;
        std::fwrite(out_D.data(), sizeof(int64_t), out_D.size(), fp);
        std::fwrite(out_Z.data(), sizeof(int64_t), out_Z.size(), fp);
        std::fwrite(out_V.data(), sizeof(int32_t), out_V.size(), fp);
        std::fclose(fp);
    }

    auto l_dist = compute_latency_stats(day_dist_ms);
    (void)l_dist;
    auto l_tk = compute_latency_stats(day_tk_ms);
    auto l_tot = compute_latency_stats(day_tot_ms);
    auto ms = get_memory_info_mib();
    size_t tk_pay = use_ring ? tk_r.state_payload_bytes() : tk_c.state_payload_bytes();

    std::cout << std::setprecision(10)
              << "{\"mode\":\"verify_dataset\""
              << ",\"variant\":\"" << variant << "\""
              << ",\"n_users\":" << ds.n_users
              << ",\"n_cats\":" << ds.n_cats
              << ",\"T_total\":" << T_tot
              << ",\"n_dist_pairs\":" << ds.n_dist
              << ",\"n_tk_records\":" << ds.n_tk
              << ",\"n_threads\":" << n_threads
              << ",\"distinct_payload_mib\":" << (static_cast<double>(de.state_payload_bytes()) / 1048576.0)
              << ",\"topk_payload_mib\":" << (static_cast<double>(tk_pay) / 1048576.0)
              << ",\"peak_rss_mib\":" << ms.peak_rss_mib
              << ",\"topk_latency_ms\":{\"mean\":" << l_tk.mean_ms << ",\"p50\":" << l_tk.p50_ms
              << ",\"p95\":" << l_tk.p95_ms << ",\"p99\":" << l_tk.p99_ms << ",\"total_s\":" << l_tk.total_s << "}"
              << ",\"total_latency_ms\":{\"mean\":" << l_tot.mean_ms << ",\"p50\":" << l_tot.p50_ms
              << ",\"p95\":" << l_tot.p95_ms << ",\"p99\":" << l_tot.p99_ms << ",\"total_s\":" << l_tot.total_s << "}"
              << ",\"topk_throughput_mev_s\":" << ((static_cast<double>(ds.n_tk) / 1e6) / std::max(1e-9, l_tk.total_s))
              << "}\n";
    return 0;
}

static int run_crash_recovery(const std::string& in_path, const std::string& ckpt_dir, int n_threads) {
    StreamDataset ds;
    if (!load_stream_bin(in_path, ds)) return 1;
    ThreadPool pool(n_threads);
    const int32_t T_run = std::min<int32_t>(420, ds.T_total);
    const int32_t crash_day = 199;

    // Run A: Uninterrupted 420-day execution
    DistinctEngine de_a;
    CompactTopkEngine tk_a;
    de_a.init(ds.n_users, ds.m_svc, n_threads);
    tk_a.init(ds.n_users, ds.n_cats, 4, 3, n_threads);

    std::vector<int64_t> a_D(static_cast<size_t>(T_run) * 3 * ds.m_svc);
    std::vector<int64_t> a_Z(static_cast<size_t>(T_run) * 3 * ds.m_svc);
    std::vector<double> a_hatD(static_cast<size_t>(T_run) * 3 * ds.m_svc);
    std::vector<int32_t> a_V(static_cast<size_t>(T_run) * 3 * ds.n_cats);
    std::vector<double> a_hatV(static_cast<size_t>(T_run) * 3 * ds.n_cats);

    for (int32_t t = 0; t < T_run; ++t) {
        size_t d0 = static_cast<size_t>(ds.dist_off[t]), d1 = static_cast<size_t>(ds.dist_off[t + 1]);
        size_t k0 = static_cast<size_t>(ds.tk_off[t]), k1 = static_cast<size_t>(ds.tk_off[t + 1]);
        de_a.step_day(t, ds.dist_u.data() + d0, ds.dist_s.data() + d0, d1 - d0, pool, true);
        tk_a.step_day(t, ds.tk_u.data() + k0, ds.tk_c.data() + k0, ds.tk_v.data() + k0, k1 - k0, pool);
        std::memcpy(&a_D[static_cast<size_t>(t) * 3 * ds.m_svc], de_a.cur_D.data(), sizeof(int64_t) * 3 * ds.m_svc);
        std::memcpy(&a_Z[static_cast<size_t>(t) * 3 * ds.m_svc], de_a.cur_Z.data(), sizeof(int64_t) * 3 * ds.m_svc);
        std::memcpy(&a_hatD[static_cast<size_t>(t) * 3 * ds.m_svc], de_a.pava_D.data(), sizeof(double) * 3 * ds.m_svc);
        std::memcpy(&a_V[static_cast<size_t>(t) * 3 * ds.n_cats], tk_a.cur_V.data(), sizeof(int32_t) * 3 * ds.n_cats);
        std::memcpy(&a_hatV[static_cast<size_t>(t) * 3 * ds.n_cats], tk_a.hat_V.data(), sizeof(double) * 3 * ds.n_cats);
    }
    uint64_t crc_de_a = de_a.state_crc64();
    uint64_t crc_tk_a = tk_a.state_crc64();

    // Run B: Crash at day 200 (after atomic ckpt at day 199), truncated .tmp left behind, duplicate replays 198,199,250
    std::string ckpt_path = ckpt_dir + "/rll_crash_test.ckpt";
    std::string tmp_path = ckpt_path + ".tmp";
    std::vector<int64_t> b_D(a_D.size(), -999);
    std::vector<int64_t> b_Z(a_Z.size(), -999);
    std::vector<double> b_hatD(a_hatD.size(), -999.0);
    std::vector<int32_t> b_V(a_V.size(), -999);
    std::vector<double> b_hatV(a_hatV.size(), -999.0);

    double ckpt_write_ms = 0.0, ckpt_restore_ms = 0.0;
    int64_t ckpt_size_bytes = 0;
    {
        DistinctEngine de_b1;
        CompactTopkEngine tk_b1;
        de_b1.init(ds.n_users, ds.m_svc, n_threads);
        tk_b1.init(ds.n_users, ds.n_cats, 4, 3, n_threads);
        for (int32_t t = 0; t <= crash_day; ++t) {
            size_t d0 = static_cast<size_t>(ds.dist_off[t]), d1 = static_cast<size_t>(ds.dist_off[t + 1]);
            size_t k0 = static_cast<size_t>(ds.tk_off[t]), k1 = static_cast<size_t>(ds.tk_off[t + 1]);
            de_b1.step_day(t, ds.dist_u.data() + d0, ds.dist_s.data() + d0, d1 - d0, pool, true);
            tk_b1.step_day(t, ds.tk_u.data() + k0, ds.tk_c.data() + k0, ds.tk_v.data() + k0, k1 - k0, pool);
            std::memcpy(&b_D[static_cast<size_t>(t) * 3 * ds.m_svc], de_b1.cur_D.data(), sizeof(int64_t) * 3 * ds.m_svc);
            std::memcpy(&b_Z[static_cast<size_t>(t) * 3 * ds.m_svc], de_b1.cur_Z.data(), sizeof(int64_t) * 3 * ds.m_svc);
            std::memcpy(&b_hatD[static_cast<size_t>(t) * 3 * ds.m_svc], de_b1.pava_D.data(), sizeof(double) * 3 * ds.m_svc);
            std::memcpy(&b_V[static_cast<size_t>(t) * 3 * ds.n_cats], tk_b1.cur_V.data(), sizeof(int32_t) * 3 * ds.n_cats);
            std::memcpy(&b_hatV[static_cast<size_t>(t) * 3 * ds.n_cats], tk_b1.hat_V.data(), sizeof(double) * 3 * ds.n_cats);
            if (t == 49 || t == 99 || t == 149 || t == crash_day) {
                auto tw0 = std::chrono::steady_clock::now();
                bool ok = save_checkpoint_atomic(ckpt_path, de_b1, &tk_b1);
                auto tw1 = std::chrono::steady_clock::now();
                if (!ok) return 3;
                ckpt_write_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            }
        }
        // Inject a half-written corrupted .tmp file from simulated mid-write crash on day 200
        FILE* f_cor = std::fopen(tmp_path.c_str(), "wb");
        if (f_cor) {
            const char junk[64] = "PARTIAL_CRASH_WRITE_RLLCHK01_CORRUPT";
            std::fwrite(junk, 1, 36, f_cor);
            std::fclose(f_cor);
        }
    }

    FILE* fs = std::fopen(ckpt_path.c_str(), "rb");
    if (fs) {
        std::fseek(fs, 0, SEEK_END);
        ckpt_size_bytes = static_cast<int64_t>(std::ftell(fs));
        std::fclose(fs);
    }

    DistinctEngine de_b2;
    CompactTopkEngine tk_b2;
    auto tr0 = std::chrono::steady_clock::now();
    bool loaded = load_checkpoint(ckpt_path, de_b2, &tk_b2, n_threads);
    auto tr1 = std::chrono::steady_clock::now();
    ckpt_restore_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
    if (!loaded || de_b2.last_committed_day != crash_day || tk_b2.last_committed_day != crash_day) return 4;

    // Replay WAL from t = 198 (duplicate 198, duplicate 199), continue to 419, and duplicate day 250 again
    std::vector<int32_t> wal_days;
    for (int32_t t = crash_day - 1; t < T_run; ++t) {
        wal_days.push_back(t);
        if (t == 250) wal_days.push_back(250);
    }
    for (int32_t t : wal_days) {
        size_t d0 = static_cast<size_t>(ds.dist_off[t]), d1 = static_cast<size_t>(ds.dist_off[t + 1]);
        size_t k0 = static_cast<size_t>(ds.tk_off[t]), k1 = static_cast<size_t>(ds.tk_off[t + 1]);
        bool ex_d = de_b2.step_day(t, ds.dist_u.data() + d0, ds.dist_s.data() + d0, d1 - d0, pool, true);
        bool ex_k = tk_b2.step_day(t, ds.tk_u.data() + k0, ds.tk_c.data() + k0, ds.tk_v.data() + k0, k1 - k0, pool);
        if (ex_d && ex_k) {
            std::memcpy(&b_D[static_cast<size_t>(t) * 3 * ds.m_svc], de_b2.cur_D.data(), sizeof(int64_t) * 3 * ds.m_svc);
            std::memcpy(&b_Z[static_cast<size_t>(t) * 3 * ds.m_svc], de_b2.cur_Z.data(), sizeof(int64_t) * 3 * ds.m_svc);
            std::memcpy(&b_hatD[static_cast<size_t>(t) * 3 * ds.m_svc], de_b2.pava_D.data(), sizeof(double) * 3 * ds.m_svc);
            std::memcpy(&b_V[static_cast<size_t>(t) * 3 * ds.n_cats], tk_b2.cur_V.data(), sizeof(int32_t) * 3 * ds.n_cats);
            std::memcpy(&b_hatV[static_cast<size_t>(t) * 3 * ds.n_cats], tk_b2.hat_V.data(), sizeof(double) * 3 * ds.n_cats);
        }
    }

    int64_t max_diff_D = 0, max_diff_Z = 0;
    int32_t max_diff_V = 0;
    double max_diff_hatD = 0.0, max_diff_hatV = 0.0;
    for (size_t i = 0; i < a_D.size(); ++i) {
        max_diff_D = std::max(max_diff_D, std::abs(a_D[i] - b_D[i]));
        max_diff_Z = std::max(max_diff_Z, std::abs(a_Z[i] - b_Z[i]));
        max_diff_hatD = std::max(max_diff_hatD, std::abs(a_hatD[i] - b_hatD[i]));
    }
    for (size_t i = 0; i < a_V.size(); ++i) {
        max_diff_V = std::max(max_diff_V, std::abs(a_V[i] - b_V[i]));
        max_diff_hatV = std::max(max_diff_hatV, std::abs(a_hatV[i] - b_hatV[i]));
    }
    bool crc_match = (de_b2.state_crc64() == crc_de_a) && (tk_b2.state_crc64() == crc_tk_a);
    bool bit_exact = (max_diff_D == 0 && max_diff_Z == 0 && max_diff_hatD == 0.0 && max_diff_V == 0 && max_diff_hatV == 0.0 && crc_match);

    std::remove(ckpt_path.c_str());
    std::remove(tmp_path.c_str());

    std::cout << std::setprecision(10)
              << "{\"mode\":\"crash_recovery\""
              << ",\"T_days\":" << T_run
              << ",\"crash_after_day\":" << crash_day
              << ",\"idempotent_skipped_days\":" << de_b2.idempotent_skipped_days
              << ",\"ckpt_size_bytes\":" << ckpt_size_bytes
              << ",\"ckpt_size_mib\":" << (static_cast<double>(ckpt_size_bytes) / 1048576.0)
              << ",\"ckpt_write_ms\":" << ckpt_write_ms
              << ",\"ckpt_restore_ms\":" << ckpt_restore_ms
              << ",\"max_diff_D\":" << max_diff_D
              << ",\"max_diff_Z\":" << max_diff_Z
              << ",\"max_diff_hatD\":" << max_diff_hatD
              << ",\"max_diff_V\":" << max_diff_V
              << ",\"max_diff_hatV\":" << max_diff_hatV
              << ",\"crc64_match\":" << (crc_match ? "true" : "false")
              << ",\"bit_exact\":" << (bit_exact ? "true" : "false")
              << "}\n";
    return bit_exact ? 0 : 5;
}

static int run_amazon_e2e(const std::string& in_path, const std::string& out_path, int n_threads) {
    // Timing scope: per-day event ingestion, state updates, daily rollovers, and noisy releases
    // across all three families (Distinct + Compact Top-k + Additive), excluding offline CSV parsing,
    // ID-index construction, and binary stream loading. Fixed SplitMix64 benchmark seed ensures reproducible timing.
    StreamDataset ds;
    if (!load_stream_bin(in_path, ds)) return 1;
    ThreadPool pool(n_threads);

    DistinctEngine de;
    CompactTopkEngine tk;
    AdditiveEngine ad;
    de.init(ds.n_users, ds.m_svc, n_threads);
    tk.init(ds.n_users, ds.n_cats, 4, 3, n_threads);
    ad.init(ds.n_users, ds.m_svc, 50);

    const int32_t T_tot = ds.T_total;
    const int32_t warmup_days = 91;
    std::vector<int64_t> out_D(static_cast<size_t>(T_tot) * 3 * ds.m_svc);
    std::vector<int64_t> out_Z(static_cast<size_t>(T_tot) * 3 * ds.m_svc);
    std::vector<int32_t> out_V(static_cast<size_t>(T_tot) * 3 * ds.n_cats);
    std::vector<int64_t> out_A(static_cast<size_t>(T_tot) * ds.m_svc);
    std::vector<double> day_ms(T_tot);

    int64_t total_add_events = 0;
    int64_t eval_420d_events = 0;
    double eval_420d_s = 0.0;
    for (int32_t t = 0; t < T_tot; ++t) {
        size_t d0 = static_cast<size_t>(ds.dist_off[t]), d1 = static_cast<size_t>(ds.dist_off[t + 1]);
        size_t k0 = static_cast<size_t>(ds.tk_off[t]), k1 = static_cast<size_t>(ds.tk_off[t + 1]);
        size_t a0 = static_cast<size_t>(ds.add_off[t]), a1 = static_cast<size_t>(ds.add_off[t + 1]);
        int64_t day_ev = 0;
        for (size_t i = a0; i < a1; ++i) day_ev += ds.add_v[i];
        total_add_events += day_ev;
        if (t >= warmup_days) eval_420d_events += day_ev;

        auto t0 = std::chrono::steady_clock::now();
        de.step_day(t, ds.dist_u.data() + d0, ds.dist_s.data() + d0, d1 - d0, pool, true);
        tk.step_day(t, ds.tk_u.data() + k0, ds.tk_c.data() + k0, ds.tk_v.data() + k0, k1 - k0, pool);
        ad.step_day(t, ds.add_u.data() + a0, ds.add_s.data() + a0, ds.add_v.data() + a0, a1 - a0);
        auto t1 = std::chrono::steady_clock::now();
        double ms_d = std::chrono::duration<double, std::milli>(t1 - t0).count();
        day_ms[t] = ms_d;
        if (t >= warmup_days) eval_420d_s += ms_d / 1000.0;

        std::memcpy(&out_D[static_cast<size_t>(t) * 3 * ds.m_svc], de.cur_D.data(), sizeof(int64_t) * 3 * ds.m_svc);
        std::memcpy(&out_Z[static_cast<size_t>(t) * 3 * ds.m_svc], de.cur_Z.data(), sizeof(int64_t) * 3 * ds.m_svc);
        std::memcpy(&out_V[static_cast<size_t>(t) * 3 * ds.n_cats], tk.cur_V.data(), sizeof(int32_t) * 3 * ds.n_cats);
        std::memcpy(&out_A[static_cast<size_t>(t) * ds.m_svc], ad.cur_sum.data(), sizeof(int64_t) * ds.m_svc);
    }

    if (!out_path.empty()) {
        FILE* fp = std::fopen(out_path.c_str(), "wb");
        if (!fp) return 2;
        std::fwrite(out_D.data(), sizeof(int64_t), out_D.size(), fp);
        std::fwrite(out_Z.data(), sizeof(int64_t), out_Z.size(), fp);
        std::fwrite(out_V.data(), sizeof(int32_t), out_V.size(), fp);
        std::fwrite(out_A.data(), sizeof(int64_t), out_A.size(), fp);
        std::fclose(fp);
    }

    auto lat = compute_latency_stats(day_ms);
    auto ms = get_memory_info_mib();
    double payload_mib = static_cast<double>(de.state_payload_bytes() + tk.state_payload_bytes() + ad.state_payload_bytes()) / 1048576.0;

    std::cout << std::setprecision(10)
              << "{\"mode\":\"amazon_e2e\""
              << ",\"n_users\":" << ds.n_users
              << ",\"T_total\":" << T_tot
              << ",\"n_threads\":" << n_threads
              << ",\"n_dist_pairs\":" << ds.n_dist
              << ",\"n_tk_records\":" << ds.n_tk
              << ",\"n_add_records\":" << ds.n_add
              << ",\"total_raw_events\":" << total_add_events
              << ",\"eval_420d_raw_events\":" << eval_420d_events
              << ",\"eval_420d_s\":" << eval_420d_s
              << ",\"eval_420d_throughput_mev_s\":" << ((static_cast<double>(eval_420d_events) / 1e6) / std::max(1e-9, eval_420d_s))
              << ",\"state_payload_mib\":" << payload_mib
              << ",\"peak_rss_mib\":" << ms.peak_rss_mib
              << ",\"total_s\":" << lat.total_s
              << ",\"throughput_raw_mev_s\":" << ((static_cast<double>(total_add_events) / 1e6) / std::max(1e-9, lat.total_s))
              << ",\"latency_ms\":{\"mean\":" << lat.mean_ms << ",\"p50\":" << lat.p50_ms
              << ",\"p95\":" << lat.p95_ms << ",\"p99\":" << lat.p99_ms << ",\"max\":" << lat.max_ms << "}"
              << "}\n";
    return 0;
}

static int run_crash_self_test(
    const std::string& ckpt_dir,
    int n_threads,
    int32_t warmup_days,
    const double pava_w[3]
) {
    ThreadPool pool(n_threads);
    const int32_t n_users = 5000;
    const int32_t m_svc = 5;
    const int32_t n_cats = 20;
    const int32_t T_run = 420;
    const int32_t crash_day = 199;

    // Build deterministic synthetic 420-day multi-family stream in memory
    std::vector<std::vector<uint32_t>> du(T_run), tu(T_run);
    std::vector<std::vector<uint8_t>> ds_v(T_run), tc_v(T_run);
    std::vector<std::vector<int32_t>> tv_v(T_run);
    for (int32_t t = 0; t < T_run; ++t) {
        SplitMix64 gen(987654321ULL + static_cast<uint64_t>(t) * 1000003ULL);
        for (size_t i = 0; i < 180; ++i) {
            uint32_t u = static_cast<uint32_t>(gen.next_u64() % static_cast<uint64_t>(n_users));
            uint8_t s = static_cast<uint8_t>(gen.next_u64() % static_cast<uint64_t>(m_svc));
            uint8_t c = static_cast<uint8_t>(gen.next_u64() % static_cast<uint64_t>(n_cats));
            du[t].push_back(u);
            ds_v[t].push_back(s);
            tu[t].push_back(u);
            tc_v[t].push_back(c);
            tv_v[t].push_back(1 + static_cast<int32_t>(gen.next_u64() % 3ULL));
        }
    }

    DistinctEngine de_a;
    CompactTopkEngine tk_a;
    de_a.warmup_days = warmup_days;
    de_a.set_pava_weights(pava_w[0], pava_w[1], pava_w[2]);
    de_a.init(n_users, m_svc, n_threads);
    tk_a.init(n_users, n_cats, 4, 3, n_threads);

    std::vector<int64_t> a_D(static_cast<size_t>(T_run) * 3 * m_svc);
    std::vector<int64_t> a_Z(static_cast<size_t>(T_run) * 3 * m_svc);
    std::vector<double> a_pubD(static_cast<size_t>(T_run) * 3 * m_svc);
    std::vector<int32_t> a_V(static_cast<size_t>(T_run) * 3 * n_cats);
    std::vector<double> a_hatV(static_cast<size_t>(T_run) * 3 * n_cats);
    bool pre_warmup_zero = true;
    bool post_warmup_nonempty = true;

    for (int32_t t = 0; t < T_run; ++t) {
        de_a.step_day(t, du[t].data(), ds_v[t].data(), du[t].size(), pool, true);
        tk_a.step_day(t, tu[t].data(), tc_v[t].data(), tv_v[t].data(), tu[t].size(), pool);
        if (t < warmup_days) {
            if (de_a.public_ready) pre_warmup_zero = false;
            for (double v : de_a.public_D) if (v != 0.0) pre_warmup_zero = false;
        } else if (t == warmup_days) {
            double ssum = 0.0;
            for (double v : de_a.public_D) ssum += v;
            if (!de_a.public_ready || ssum <= 0.0) post_warmup_nonempty = false;
        }
        std::memcpy(&a_D[static_cast<size_t>(t) * 3 * m_svc], de_a.cur_D.data(), sizeof(int64_t) * 3 * m_svc);
        std::memcpy(&a_Z[static_cast<size_t>(t) * 3 * m_svc], de_a.cur_Z.data(), sizeof(int64_t) * 3 * m_svc);
        std::memcpy(&a_pubD[static_cast<size_t>(t) * 3 * m_svc], de_a.public_D.data(), sizeof(double) * 3 * m_svc);
        std::memcpy(&a_V[static_cast<size_t>(t) * 3 * n_cats], tk_a.cur_V.data(), sizeof(int32_t) * 3 * n_cats);
        std::memcpy(&a_hatV[static_cast<size_t>(t) * 3 * n_cats], tk_a.hat_V.data(), sizeof(double) * 3 * n_cats);
    }
    uint64_t crc_de_a = de_a.state_crc64();
    uint64_t crc_tk_a = tk_a.state_crc64();

    std::string ckpt_path = ckpt_dir + "/rll_self_test.ckpt";
    std::string tmp_path = ckpt_path + ".tmp";
    std::vector<int64_t> b_D(a_D.size(), -999);
    std::vector<int64_t> b_Z(a_Z.size(), -999);
    std::vector<double> b_pubD(a_pubD.size(), -999.0);
    std::vector<int32_t> b_V(a_V.size(), -999);
    std::vector<double> b_hatV(a_hatV.size(), -999.0);

    {
        DistinctEngine de_b1;
        CompactTopkEngine tk_b1;
        de_b1.warmup_days = warmup_days;
        de_b1.set_pava_weights(pava_w[0], pava_w[1], pava_w[2]);
        de_b1.init(n_users, m_svc, n_threads);
        tk_b1.init(n_users, n_cats, 4, 3, n_threads);
        for (int32_t t = 0; t <= crash_day; ++t) {
            de_b1.step_day(t, du[t].data(), ds_v[t].data(), du[t].size(), pool, true);
            tk_b1.step_day(t, tu[t].data(), tc_v[t].data(), tv_v[t].data(), tu[t].size(), pool);
            std::memcpy(&b_D[static_cast<size_t>(t) * 3 * m_svc], de_b1.cur_D.data(), sizeof(int64_t) * 3 * m_svc);
            std::memcpy(&b_Z[static_cast<size_t>(t) * 3 * m_svc], de_b1.cur_Z.data(), sizeof(int64_t) * 3 * m_svc);
            std::memcpy(&b_pubD[static_cast<size_t>(t) * 3 * m_svc], de_b1.public_D.data(), sizeof(double) * 3 * m_svc);
            std::memcpy(&b_V[static_cast<size_t>(t) * 3 * n_cats], tk_b1.cur_V.data(), sizeof(int32_t) * 3 * n_cats);
            std::memcpy(&b_hatV[static_cast<size_t>(t) * 3 * n_cats], tk_b1.hat_V.data(), sizeof(double) * 3 * n_cats);
            if (t == crash_day && !save_checkpoint_atomic(ckpt_path, de_b1, &tk_b1)) return 3;
        }
        FILE* f_cor = std::fopen(tmp_path.c_str(), "wb");
        if (f_cor) {
            const char junk[64] = "PARTIAL_CRASH_WRITE_RLLCHK01_CORRUPT";
            std::fwrite(junk, 1, 36, f_cor);
            std::fclose(f_cor);
        }
    }

    DistinctEngine de_b2;
    CompactTopkEngine tk_b2;
    de_b2.warmup_days = warmup_days;
    de_b2.set_pava_weights(pava_w[0], pava_w[1], pava_w[2]);
    if (!load_checkpoint(ckpt_path, de_b2, &tk_b2, n_threads)) return 4;
    de_b2.set_pava_weights(pava_w[0], pava_w[1], pava_w[2]);

    std::vector<int32_t> wal_days;
    for (int32_t t = crash_day - 1; t < T_run; ++t) {
        wal_days.push_back(t);
        if (t == 250) wal_days.push_back(250);
    }
    for (int32_t t : wal_days) {
        bool ex_d = de_b2.step_day(t, du[t].data(), ds_v[t].data(), du[t].size(), pool, true);
        bool ex_k = tk_b2.step_day(t, tu[t].data(), tc_v[t].data(), tv_v[t].data(), tu[t].size(), pool);
        if (ex_d && ex_k) {
            std::memcpy(&b_D[static_cast<size_t>(t) * 3 * m_svc], de_b2.cur_D.data(), sizeof(int64_t) * 3 * m_svc);
            std::memcpy(&b_Z[static_cast<size_t>(t) * 3 * m_svc], de_b2.cur_Z.data(), sizeof(int64_t) * 3 * m_svc);
            std::memcpy(&b_pubD[static_cast<size_t>(t) * 3 * m_svc], de_b2.public_D.data(), sizeof(double) * 3 * m_svc);
            std::memcpy(&b_V[static_cast<size_t>(t) * 3 * n_cats], tk_b2.cur_V.data(), sizeof(int32_t) * 3 * n_cats);
            std::memcpy(&b_hatV[static_cast<size_t>(t) * 3 * n_cats], tk_b2.hat_V.data(), sizeof(double) * 3 * n_cats);
        }
    }

    int64_t max_diff_D = 0, max_diff_Z = 0;
    int32_t max_diff_V = 0;
    double max_diff_pubD = 0.0, max_diff_hatV = 0.0;
    for (size_t i = 0; i < a_D.size(); ++i) {
        max_diff_D = std::max(max_diff_D, std::abs(a_D[i] - b_D[i]));
        max_diff_Z = std::max(max_diff_Z, std::abs(a_Z[i] - b_Z[i]));
        max_diff_pubD = std::max(max_diff_pubD, std::abs(a_pubD[i] - b_pubD[i]));
    }
    for (size_t i = 0; i < a_V.size(); ++i) {
        max_diff_V = std::max(max_diff_V, std::abs(a_V[i] - b_V[i]));
        max_diff_hatV = std::max(max_diff_hatV, std::abs(a_hatV[i] - b_hatV[i]));
    }
    bool crc_match = (de_b2.state_crc64() == crc_de_a) && (tk_b2.state_crc64() == crc_tk_a);
    bool warmup_gated = pre_warmup_zero && post_warmup_nonempty;
    bool bit_exact = (max_diff_D == 0 && max_diff_Z == 0 && max_diff_pubD == 0.0 && max_diff_V == 0 && max_diff_hatV == 0.0 && crc_match);
    std::remove(ckpt_path.c_str());
    std::remove(tmp_path.c_str());

    std::cout << std::setprecision(10)
              << "{\"mode\":\"crash_self_test\""
              << ",\"n_users\":" << n_users
              << ",\"T_days\":" << T_run
              << ",\"warmup_days\":" << warmup_days
              << ",\"warmup_gated\":" << (warmup_gated ? "true" : "false")
              << ",\"idempotent_skipped_days\":" << de_b2.idempotent_skipped_days
              << ",\"max_diff_hatV\":" << max_diff_hatV
              << ",\"crc64_ecma_match\":" << (crc_match ? "true" : "false")
              << ",\"bit_exact\":" << (bit_exact ? "true" : "false")
              << ",\"pava_weights\":[" << pava_w[0] << "," << pava_w[1] << "," << pava_w[2] << "]"
              << "}\n";
    return (bit_exact && warmup_gated) ? 0 : 5;
}

int main(int argc, char** argv) {
    std::string mode, in_path, out_path, ckpt_path, variant = "compact";
    int32_t n_users = 100000;
    int n_days = 40;
    int32_t warmup_days = 91;
    double pava_w[3] = {1.0 / (88.85 * 88.85), 1.0 / (97.93 * 97.93), 1.0 / (112.13 * 112.13)};
    int n_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (n_threads <= 0) n_threads = 8;
    if (n_threads > 16) n_threads = 16;

    for (int i = 1; i + 1 < argc; ++i) {
        std::string k = argv[i];
        std::string v = argv[i + 1];
        if (k == "--mode") { mode = v; ++i; }
        else if (k == "--n-users") { n_users = static_cast<int32_t>(std::atoll(v.c_str())); ++i; }
        else if (k == "--days") { n_days = std::atoi(v.c_str()); ++i; }
        else if (k == "--warmup-days") { warmup_days = static_cast<int32_t>(std::atoi(v.c_str())); ++i; }
        else if (k == "--pava-weights") {
            double w0 = 0.0, w1 = 0.0, w2 = 0.0;
            if (std::sscanf(v.c_str(), "%lf,%lf,%lf", &w0, &w1, &w2) == 3 && w0 > 0.0 && w1 > 0.0 && w2 > 0.0) {
                pava_w[0] = w0; pava_w[1] = w1; pava_w[2] = w2;
            }
            ++i;
        }
        else if (k == "--threads") { n_threads = std::max(1, std::atoi(v.c_str())); ++i; }
        else if (k == "--input") { in_path = v; ++i; }
        else if (k == "--out-bin") { out_path = v; ++i; }
        else if (k == "--ckpt-path" || k == "--ckpt-dir") { ckpt_path = v; ++i; }
        else if (k == "--variant") { variant = v; ++i; }
    }

    if (mode == "scale_distinct") return run_scale_distinct(n_users, n_days, n_threads, ckpt_path);
    if (mode == "verify_dataset") return run_verify_dataset(in_path, out_path, n_threads, variant);
    if (mode == "crash_recovery") return run_crash_recovery(in_path, ckpt_path.empty() ? "." : ckpt_path, n_threads);
    if (mode == "crash_self_test") return run_crash_self_test(ckpt_path.empty() ? "." : ckpt_path, n_threads, warmup_days, pava_w);
    if (mode == "amazon_e2e") return run_amazon_e2e(in_path, out_path, n_threads);
    std::cerr << "Unknown or missing --mode: " << mode << "\n";
    return 1;
}
