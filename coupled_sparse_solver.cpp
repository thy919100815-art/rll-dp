#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <queue>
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
#else
#include <sys/resource.h>
#endif

// ============================================================================
// Persistent lightweight thread pool (partitioned over base states 0..N_base-1)
// ============================================================================
class ThreadPool {
public:
    explicit ThreadPool(int n_threads) : stop_(false), task_id_(0), active_workers_(0) {
        n_threads_ = std::max(1, n_threads);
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
    void parallel_for_base(int N_base, Fn&& fn) {
        if (n_threads_ == 1 || N_base < n_threads_ * 2) {
            fn(0, N_base, 0);
            return;
        }
        cur_fn_ = [&](int tid) {
            int start = (N_base * tid) / n_threads_;
            int end = (N_base * (tid + 1)) / n_threads_;
            fn(start, end, tid);
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_workers_ = n_threads_ - 1;
            ++task_id_;
        }
        cv_start_.notify_all();
        cur_fn_(0);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return active_workers_ == 0; });
    }

private:
    void worker_loop(int tid) {
        uint64_t seen_id = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_start_.wait(lk, [&]() { return task_id_ != seen_id; });
            seen_id = task_id_;
            bool is_stop = stop_;
            lk.unlock();
            if (is_stop) return;
            cur_fn_(tid);
            lk.lock();
            if (--active_workers_ == 0) {
                cv_done_.notify_one();
            }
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
    int active_workers_;
    std::function<void(int)> cur_fn_;
};

static double get_peak_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
        return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
    }
    return 0.0;
#endif
}

// ============================================================================
// Coupled + Sparse (0,1,7) 6,036,849-State Solver
//   Base state: (r, rp) in {0..W_max}^2, N_base = (W_max+1)^2 = 8,281
//   History: 6 lags (h0..h5) in {-1,0,+1}^6, H_STATES = 729
//   Total state idx = base * 729 + hist
//   hist = d0*243 + d1*81 + d2*27 + d3*9 + d4*3 + d5, dk = hk + 1 in {0,1,2}
//   Diagonal initial states: r == rp AND hist == 364 (all 0) -> S states
// ============================================================================
static constexpr int H_STATES = 729;
static constexpr int HIST_ZERO = 364; // (1,1,1,1,1,1) in base 3
static constexpr int64_t INT_SCALE = 100000000000000LL; // 10^14

struct SolverWorkspace {
    int W_max = -1;
    int S = 0;
    int N_base = 0;
    int N = 0;

    // Small base tables
    std::vector<int> r_of, rp_of, level_of;
    std::vector<uint8_t> is_diag_base;
    std::vector<int> d7_of, d30_of, d90_of;
    std::vector<int> nxt_base[4];
    std::vector<double> c30_tab[4];
    std::vector<double> c90_tab[4];
    double c7_lut[3][3][3]; // [d_nxt+1][d_cur+1][h5+1]

    // Precomputed hist transitions:
    // For any state (base, hist), hist = 3*q + rem (q in 0..242, rem in 0..2).
    // For action a in {0..3}, nxt_idx = nxt_base[a][base] * 729 + new_hist,
    // where new_hist = (d7_of[base] + 1) * 243 + q.

    // Large reusable arrays (~290 MB for W_max=90 -> N = 6,036,849)
    // Pool size: 6 * N doubles (= 289.8 MB) + N int32 (= 24.1 MB) + N uint8 pol (= 6.0 MB) + N uint8 reach (= 6.0 MB)
    std::vector<double> buf0, buf1, buf2, buf3, buf4, buf5;
    std::vector<int32_t> mark;
    std::vector<uint8_t> pol;
    std::vector<uint8_t> reachable;
    int64_t n_reachable = 0;

    ThreadPool pool;

    explicit SolverWorkspace(int n_threads) : pool(n_threads) {}

    void init_geometry(int w_max) {
        if (W_max == w_max) return;
        W_max = w_max;
        S = W_max + 1;
        N_base = S * S;
        N = N_base * H_STATES;

        r_of.resize(N_base);
        rp_of.resize(N_base);
        level_of.resize(N_base);
        is_diag_base.resize(N_base);
        d7_of.resize(N_base);
        d30_of.resize(N_base);
        d90_of.resize(N_base);
        for (int a = 0; a < 4; ++a) {
            nxt_base[a].resize(N_base);
            c30_tab[a].assign(N_base, 0.0);
            c90_tab[a].assign(N_base, 0.0);
        }

        const int thr7 = std::max(1, W_max - 7 + 1);
        const int thr30 = std::max(1, W_max - 30 + 1);
        const int thr90 = std::max(1, W_max - 90 + 1);

        for (int r = 0; r < S; ++r) {
            for (int rp = 0; rp < S; ++rp) {
                int b = r * S + rp;
                r_of[b] = r;
                rp_of[b] = rp;
                level_of[b] = std::max(r, rp);
                is_diag_base[b] = (r == rp) ? 1 : 0;
                d7_of[b] = (r >= thr7 ? 1 : 0) - (rp >= thr7 ? 1 : 0);
                d30_of[b] = (W_max >= 30) ? ((r >= thr30 ? 1 : 0) - (rp >= thr30 ? 1 : 0)) : 0;
                d90_of[b] = (W_max >= 90) ? ((r >= thr90 ? 1 : 0) - (rp >= thr90 ? 1 : 0)) : 0;

                int r0 = std::max(0, r - 1);
                int rp0 = std::max(0, rp - 1);
                nxt_base[0][b] = r0 * S + rp0;
                nxt_base[1][b] = r0 * S + W_max;
                nxt_base[2][b] = W_max * S + rp0;
                nxt_base[3][b] = W_max * S + W_max;
            }
        }

        buf0.resize(N);
        buf1.resize(N);
        buf2.resize(N);
        buf3.resize(N);
        buf4.resize(N);
        buf5.resize(N);
        mark.resize(N);
        pol.resize(N);
        compute_reachability();
    }

    void compute_reachability() {
        reachable.assign(N, 0);
        std::queue<int32_t> q;
        for (int r = 0; r < S; ++r) {
            int b = r * S + r;
            int32_t st = static_cast<int32_t>(b) * H_STATES + HIST_ZERO;
            reachable[st] = 1;
            q.push(st);
        }
        int64_t cnt = 0;
        while (!q.empty()) {
            int32_t u = q.front();
            q.pop();
            ++cnt;
            int b = u / H_STATES;
            int hist = u % H_STATES;
            int qh = hist / 3;
            int new_hist = (d7_of[b] + 1) * 243 + qh;
            for (int a = 0; a < 4; ++a) {
                int bn = nxt_base[a][b];
                int32_t v = static_cast<int32_t>(bn) * H_STATES + new_hist;
                if (!reachable[v]) {
                    reachable[v] = 1;
                    q.push(v);
                }
            }
        }
        n_reachable = cnt;
    }

    void setup_edge_tables(double a1, double a7, double g30, double g90) {
        for (int dn = -1; dn <= 1; ++dn) {
            for (int dc = -1; dc <= 1; ++dc) {
                for (int h5 = -1; h5 <= 1; ++h5) {
                    double res = static_cast<double>(dn) + a1 * static_cast<double>(dc) + a7 * static_cast<double>(h5);
                    c7_lut[dn + 1][dc + 1][h5 + 1] = res * res;
                }
            }
        }
        for (int b = 0; b < N_base; ++b) {
            for (int a = 0; a < 4; ++a) {
                int bn = nxt_base[a][b];
                if (W_max >= 30) {
                    double diff30 = static_cast<double>(d30_of[bn]) - g30 * static_cast<double>(d30_of[b]);
                    c30_tab[a][b] = diff30 * diff30;
                } else {
                    c30_tab[a][b] = 0.0;
                }
                if (W_max >= 90) {
                    double diff90 = static_cast<double>(d90_of[bn]) - g90 * static_cast<double>(d90_of[b]);
                    c90_tab[a][b] = diff90 * diff90;
                } else {
                    c90_tab[a][b] = 0.0;
                }
            }
        }
    }

    inline double edge_comp(int k, int b, int a, int rem) const {
        if (k == 0) {
            int bn = nxt_base[a][b];
            return c7_lut[d7_of[bn] + 1][d7_of[b] + 1][rem];
        } else if (k == 1) {
            return c30_tab[a][b];
        } else {
            return c90_tab[a][b];
        }
    }

    // Exact topological V_tail into vt_out[N] (and optional components for feat tracking)
    void compute_vtail(
        double alpha7, double alpha30, double alpha90,
        double* vt_out,
        double* vt_f1_out = nullptr, int k1 = -1,
        double* vt_f2_out = nullptr, int k2 = -1
    ) {
        // Step A: on r == rp, synchronized actions (0,0) and (1,1) keep r_nxt == rp_nxt,
        // d7_cur = d7_nxt = 0, c30 = c90 = 0, and shift 0 (index 1) into hist!
        double vt_diag[H_STATES];
        double f1_diag[H_STATES];
        double f2_diag[H_STATES];
        std::fill(vt_diag, vt_diag + H_STATES, 0.0);
        std::fill(f1_diag, f1_diag + H_STATES, 0.0);
        std::fill(f2_diag, f2_diag + H_STATES, 0.0);
        for (int iter = 0; iter < 8; ++iter) {
            double nxt_vt[H_STATES], nxt_f1[H_STATES], nxt_f2[H_STATES];
            for (int h = 0; h < H_STATES; ++h) {
                int qh = h / 3;
                int rem = h % 3;
                int nh = 1 * 243 + qh; // d7_cur = 0 -> index 1
                double c7 = c7_lut[1][1][rem];
                double w = alpha7 * c7;
                nxt_vt[h] = w + vt_diag[nh];
                if (vt_f1_out) {
                    nxt_f1[h] = (k1 == 0 ? c7 : 0.0) + f1_diag[nh];
                    nxt_f2[h] = (k2 == 0 ? c7 : 0.0) + f2_diag[nh];
                }
            }
            for (int h = 0; h < H_STATES; ++h) {
                vt_diag[h] = nxt_vt[h];
                f1_diag[h] = nxt_f1[h];
                f2_diag[h] = nxt_f2[h];
            }
        }
        // Scatter to all r == rp states
        for (int r = 0; r < S; ++r) {
            int b = r * S + r;
            double* vp = vt_out + static_cast<size_t>(b) * H_STATES;
            for (int h = 0; h < H_STATES; ++h) vp[h] = vt_diag[h];
            if (vt_f1_out) {
                double* fp1 = vt_f1_out + static_cast<size_t>(b) * H_STATES;
                double* fp2 = vt_f2_out + static_cast<size_t>(b) * H_STATES;
                for (int h = 0; h < H_STATES; ++h) {
                    fp1[h] = f1_diag[h];
                    fp2[h] = f2_diag[h];
                }
            }
        }
        // Step B: reverse topological order by level = max(r, rp) = 1..W_max for r != rp
        for (int lv = 1; lv <= W_max; ++lv) {
            for (int b = 0; b < N_base; ++b) {
                if (is_diag_base[b] || level_of[b] != lv) continue;
                int bn0 = nxt_base[0][b];
                int bn3 = nxt_base[3][b];
                int d_cur = d7_of[b];
                int d_cur_p1 = d_cur + 1;
                int d0_p1 = d7_of[bn0] + 1;
                int d3_p1 = d7_of[bn3] + 1;
                double c30_0 = c30_tab[0][b], c90_0 = c90_tab[0][b];
                double c30_3 = c30_tab[3][b], c90_3 = c90_tab[3][b];
                double base30_0 = alpha30 * c30_0 + alpha90 * c90_0;
                double base30_3 = alpha30 * c30_3 + alpha90 * c90_3;

                const double* vt0 = vt_out + static_cast<size_t>(bn0) * H_STATES;
                const double* vt3 = vt_out + static_cast<size_t>(bn3) * H_STATES;
                double* vout = vt_out + static_cast<size_t>(b) * H_STATES;

                for (int h = 0; h < H_STATES; ++h) {
                    int qh = h / 3;
                    int rem = h % 3;
                    int nh = d_cur_p1 * 243 + qh;
                    double c7_0 = c7_lut[d0_p1][d_cur_p1][rem];
                    double c7_3 = c7_lut[d3_p1][d_cur_p1][rem];
                    double val0 = alpha7 * c7_0 + base30_0 + vt0[nh];
                    double val3 = alpha7 * c7_3 + base30_3 + vt3[nh];
                    bool take0 = (val0 >= val3);
                    vout[h] = take0 ? val0 : val3;
                    if (vt_f1_out) {
                        double c_list_0[3] = {c7_0, c30_0, c90_0};
                        double c_list_3[3] = {c7_3, c30_3, c90_3};
                        const double* f1_base = take0 ? (vt_f1_out + static_cast<size_t>(bn0) * H_STATES)
                                                      : (vt_f1_out + static_cast<size_t>(bn3) * H_STATES);
                        const double* f2_base = take0 ? (vt_f2_out + static_cast<size_t>(bn0) * H_STATES)
                                                      : (vt_f2_out + static_cast<size_t>(bn3) * H_STATES);
                        vt_f1_out[static_cast<size_t>(b) * H_STATES + h] = (take0 ? c_list_0[k1] : c_list_3[k1]) + f1_base[nh];
                        vt_f2_out[static_cast<size_t>(b) * H_STATES + h] = (take0 ? c_list_0[k2] : c_list_3[k2]) + f2_base[nh];
                    }
                }
            }
        }
    }

    struct EvalResult {
        std::vector<double> opt;
        std::vector<double> feat_by_h; // h_knot * 3
        double lam_star = 0.0;
        double lam_cert = 0.0;
        double B_tail = 0.0;
        double cyc_feat[3] = {0.0, 0.0, 0.0};
        int howard_iters = 0;
        int phi_iters = 0;
        double vt_max_res = 0.0;
        double phi_edge_viol = 0.0;
        double runtime_dp_s = 0.0;
        double runtime_howard_s = 0.0;
        double runtime_phi_s = 0.0;
    };

    EvalResult run_eval(
        int h_knot,
        double alpha7, double alpha30, double alpha90,
        bool keep_phi_in_buf1 = false
    ) {
        EvalResult res;
        res.opt.resize(h_knot);
        res.feat_by_h.resize(static_cast<size_t>(h_knot) * 3);

        // Pick largest alpha as recovered component k_rec so division by alpha[k_rec] is maximally conditioned
        double alphas[3] = {alpha7, alpha30, alpha90};
        int k_rec = 0;
        if (alphas[1] > alphas[k_rec]) k_rec = 1;
        if (alphas[2] > alphas[k_rec]) k_rec = 2;
        if (alphas[k_rec] <= 0.0) alphas[k_rec] = 1.0;
        int k1 = (k_rec + 1) % 3;
        int k2 = (k_rec + 2) % 3;

        // 1) Finite-horizon DP with feature tracking using buf0..buf5:
        //    buf0 = J_cur, buf1 = J_nxt
        //    buf2 = F1_cur, buf3 = F1_nxt
        //    buf4 = F2_cur, buf5 = F2_nxt
        auto t_dp0 = std::chrono::steady_clock::now();
        double* J_cur = buf0.data();
        double* J_nxt = buf1.data();
        double* F1_cur = buf2.data();
        double* F1_nxt = buf3.data();
        double* F2_cur = buf4.data();
        double* F2_nxt = buf5.data();

        compute_vtail(alpha7, alpha30, alpha90, J_cur, F1_cur, k1, F2_cur, k2);

        // Self-check V_tail Bellman equation
        double vt_res = 0.0;
        for (int b = 0; b < N_base; ++b) {
            int bn0 = nxt_base[0][b], bn3 = nxt_base[3][b];
            int dcp1 = d7_of[b] + 1;
            double b0 = alpha30 * c30_tab[0][b] + alpha90 * c90_tab[0][b];
            double b3 = alpha30 * c30_tab[3][b] + alpha90 * c90_tab[3][b];
            const double* p0 = J_cur + static_cast<size_t>(bn0) * H_STATES;
            const double* p3 = J_cur + static_cast<size_t>(bn3) * H_STATES;
            const double* pc = J_cur + static_cast<size_t>(b) * H_STATES;
            for (int h = 0; h < H_STATES; ++h) {
                int nh = dcp1 * 243 + (h / 3);
                int rem = h % 3;
                double v0 = alpha7 * c7_lut[d7_of[bn0] + 1][dcp1][rem] + b0 + p0[nh];
                double v3 = alpha7 * c7_lut[d7_of[bn3] + 1][dcp1][rem] + b3 + p3[nh];
                vt_res = std::max(vt_res, std::abs(pc[h] - std::max(v0, v3)));
            }
        }
        res.vt_max_res = vt_res;

        for (int step = 0; step < h_knot; ++step) {
            pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
                for (int b = b_start; b < b_end; ++b) {
                    int d_cur_p1 = d7_of[b] + 1;
                    int bn0 = nxt_base[0][b], bn1 = nxt_base[1][b], bn2 = nxt_base[2][b], bn3 = nxt_base[3][b];
                    int dn0 = d7_of[bn0] + 1, dn1 = d7_of[bn1] + 1, dn2 = d7_of[bn2] + 1, dn3 = d7_of[bn3] + 1;

                    double b30_0 = alpha30 * c30_tab[0][b] + alpha90 * c90_tab[0][b];
                    double b30_1 = alpha30 * c30_tab[1][b] + alpha90 * c90_tab[1][b];
                    double b30_2 = alpha30 * c30_tab[2][b] + alpha90 * c90_tab[2][b];
                    double b30_3 = alpha30 * c30_tab[3][b] + alpha90 * c90_tab[3][b];

                    double c1_0 = (k1 == 1 ? c30_tab[0][b] : (k1 == 2 ? c90_tab[0][b] : 0.0));
                    double c1_1 = (k1 == 1 ? c30_tab[1][b] : (k1 == 2 ? c90_tab[1][b] : 0.0));
                    double c1_2 = (k1 == 1 ? c30_tab[2][b] : (k1 == 2 ? c90_tab[2][b] : 0.0));
                    double c1_3 = (k1 == 1 ? c30_tab[3][b] : (k1 == 2 ? c90_tab[3][b] : 0.0));

                    double c2_0 = (k2 == 1 ? c30_tab[0][b] : (k2 == 2 ? c90_tab[0][b] : 0.0));
                    double c2_1 = (k2 == 1 ? c30_tab[1][b] : (k2 == 2 ? c90_tab[1][b] : 0.0));
                    double c2_2 = (k2 == 1 ? c30_tab[2][b] : (k2 == 2 ? c90_tab[2][b] : 0.0));
                    double c2_3 = (k2 == 1 ? c30_tab[3][b] : (k2 == 2 ? c90_tab[3][b] : 0.0));

                    const double* j0 = J_cur + static_cast<size_t>(bn0) * H_STATES;
                    const double* j1 = J_cur + static_cast<size_t>(bn1) * H_STATES;
                    const double* j2 = J_cur + static_cast<size_t>(bn2) * H_STATES;
                    const double* j3 = J_cur + static_cast<size_t>(bn3) * H_STATES;

                    double* jout = J_nxt + static_cast<size_t>(b) * H_STATES;
                    double* f1out = F1_nxt + static_cast<size_t>(b) * H_STATES;
                    double* f2out = F2_nxt + static_cast<size_t>(b) * H_STATES;

                    const double* p_f1[4] = {
                        F1_cur + static_cast<size_t>(bn0) * H_STATES,
                        F1_cur + static_cast<size_t>(bn1) * H_STATES,
                        F1_cur + static_cast<size_t>(bn2) * H_STATES,
                        F1_cur + static_cast<size_t>(bn3) * H_STATES
                    };
                    const double* p_f2[4] = {
                        F2_cur + static_cast<size_t>(bn0) * H_STATES,
                        F2_cur + static_cast<size_t>(bn1) * H_STATES,
                        F2_cur + static_cast<size_t>(bn2) * H_STATES,
                        F2_cur + static_cast<size_t>(bn3) * H_STATES
                    };

                    for (int qh = 0; qh < 243; ++qh) {
                        int nh = d_cur_p1 * 243 + qh;
                        double jn0 = j0[nh] + b30_0;
                        double jn1 = j1[nh] + b30_1;
                        double jn2 = j2[nh] + b30_2;
                        double jn3 = j3[nh] + b30_3;

                        const double* lut0 = c7_lut[dn0][d_cur_p1];
                        const double* lut1 = c7_lut[dn1][d_cur_p1];
                        const double* lut2 = c7_lut[dn2][d_cur_p1];
                        const double* lut3 = c7_lut[dn3][d_cur_p1];

                        int h_base = 3 * qh;
                        for (int rem = 0; rem < 3; ++rem) {
                            double v0 = alpha7 * lut0[rem] + jn0;
                            double v1 = alpha7 * lut1[rem] + jn1;
                            double v2 = alpha7 * lut2[rem] + jn2;
                            double v3 = alpha7 * lut3[rem] + jn3;

                            int ba = 0;
                            double bv = v0;
                            if (v1 > bv) { bv = v1; ba = 1; }
                            if (v2 > bv) { bv = v2; ba = 2; }
                            if (v3 > bv) { bv = v3; ba = 3; }

                            int h_idx = h_base + rem;
                            jout[h_idx] = bv;

                            double c7_b = (ba == 0 ? lut0[rem] : (ba == 1 ? lut1[rem] : (ba == 2 ? lut2[rem] : lut3[rem])));
                            double c1_add = (k1 == 0 ? c7_b : (ba == 0 ? c1_0 : (ba == 1 ? c1_1 : (ba == 2 ? c1_2 : c1_3))));
                            double c2_add = (k2 == 0 ? c7_b : (ba == 0 ? c2_0 : (ba == 1 ? c2_1 : (ba == 2 ? c2_2 : c2_3))));
                            f1out[h_idx] = c1_add + p_f1[ba][nh];
                            f2out[h_idx] = c2_add + p_f2[ba][nh];
                        }
                    }
                }
            });
            std::swap(J_cur, J_nxt);
            std::swap(F1_cur, F1_nxt);
            std::swap(F2_cur, F2_nxt);

            double best_d = -1.0;
            int best_idx = 0;
            for (int r = 0; r < S; ++r) {
                int u = (r * S + r) * H_STATES + HIST_ZERO;
                if (J_cur[u] > best_d) {
                    best_d = J_cur[u];
                    best_idx = u;
                }
            }
            res.opt[step] = best_d;
            double f_arr[3] = {0.0, 0.0, 0.0};
            f_arr[k1] = F1_cur[best_idx];
            f_arr[k2] = F2_cur[best_idx];
            f_arr[k_rec] = std::max(0.0, (best_d - alphas[k1] * f_arr[k1] - alphas[k2] * f_arr[k2]) / alphas[k_rec]);
            res.feat_by_h[static_cast<size_t>(step) * 3 + 0] = f_arr[0];
            res.feat_by_h[static_cast<size_t>(step) * 3 + 1] = f_arr[1];
            res.feat_by_h[static_cast<size_t>(step) * 3 + 2] = f_arr[2];
        }
        auto t_dp1 = std::chrono::steady_clock::now();
        res.runtime_dp_s = std::chrono::duration<double>(t_dp1 - t_dp0).count();

        // 2) Multi-chain Howard Policy Iteration
        // Warm-start pol using 12 damped VI steps on buf0/buf1
        auto t_hw0 = std::chrono::steady_clock::now();
        double* vw_cur = buf0.data();
        double* vw_nxt = buf1.data();
        pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
            for (int b = b_start; b < b_end; ++b) {
                std::fill(vw_cur + static_cast<size_t>(b) * H_STATES,
                          vw_cur + static_cast<size_t>(b + 1) * H_STATES, 0.0);
            }
        });
        for (int it_w = 0; it_w < 16; ++it_w) {
            pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
                for (int b = b_start; b < b_end; ++b) {
                    int dcp1 = d7_of[b] + 1;
                    int bn0 = nxt_base[0][b], bn1 = nxt_base[1][b], bn2 = nxt_base[2][b], bn3 = nxt_base[3][b];
                    int dn0 = d7_of[bn0] + 1, dn1 = d7_of[bn1] + 1, dn2 = d7_of[bn2] + 1, dn3 = d7_of[bn3] + 1;
                    double b30_0 = alpha30 * c30_tab[0][b] + alpha90 * c90_tab[0][b];
                    double b30_1 = alpha30 * c30_tab[1][b] + alpha90 * c90_tab[1][b];
                    double b30_2 = alpha30 * c30_tab[2][b] + alpha90 * c90_tab[2][b];
                    double b30_3 = alpha30 * c30_tab[3][b] + alpha90 * c90_tab[3][b];
                    const double* j0 = vw_cur + static_cast<size_t>(bn0) * H_STATES;
                    const double* j1 = vw_cur + static_cast<size_t>(bn1) * H_STATES;
                    const double* j2 = vw_cur + static_cast<size_t>(bn2) * H_STATES;
                    const double* j3 = vw_cur + static_cast<size_t>(bn3) * H_STATES;
                    const double* jself = vw_cur + static_cast<size_t>(b) * H_STATES;
                    double* jout = vw_nxt + static_cast<size_t>(b) * H_STATES;
                    for (int qh = 0; qh < 243; ++qh) {
                        int nh = dcp1 * 243 + qh;
                        double jn0 = j0[nh] + b30_0;
                        double jn1 = j1[nh] + b30_1;
                        double jn2 = j2[nh] + b30_2;
                        double jn3 = j3[nh] + b30_3;
                        const double* lut0 = c7_lut[dn0][dcp1];
                        const double* lut1 = c7_lut[dn1][dcp1];
                        const double* lut2 = c7_lut[dn2][dcp1];
                        const double* lut3 = c7_lut[dn3][dcp1];
                        int hb = 3 * qh;
                        for (int rem = 0; rem < 3; ++rem) {
                            double v0 = alpha7 * lut0[rem] + jn0;
                            double v1 = alpha7 * lut1[rem] + jn1;
                            double v2 = alpha7 * lut2[rem] + jn2;
                            double v3 = alpha7 * lut3[rem] + jn3;
                            double mv = std::max(std::max(v0, v1), std::max(v2, v3));
                            jout[hb + rem] = 0.8 * mv + 0.2 * jself[hb + rem];
                        }
                    }
                }
            });
            std::swap(vw_cur, vw_nxt);
        }

        // Initial greedy policy from vw_cur
        double max_edge_w = 1.0;
        pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
            for (int b = b_start; b < b_end; ++b) {
                int dcp1 = d7_of[b] + 1;
                int bn0 = nxt_base[0][b], bn1 = nxt_base[1][b], bn2 = nxt_base[2][b], bn3 = nxt_base[3][b];
                int dn0 = d7_of[bn0] + 1, dn1 = d7_of[bn1] + 1, dn2 = d7_of[bn2] + 1, dn3 = d7_of[bn3] + 1;
                double b30_0 = alpha30 * c30_tab[0][b] + alpha90 * c90_tab[0][b];
                double b30_1 = alpha30 * c30_tab[1][b] + alpha90 * c90_tab[1][b];
                double b30_2 = alpha30 * c30_tab[2][b] + alpha90 * c90_tab[2][b];
                double b30_3 = alpha30 * c30_tab[3][b] + alpha90 * c90_tab[3][b];
                const double* j0 = vw_cur + static_cast<size_t>(bn0) * H_STATES;
                const double* j1 = vw_cur + static_cast<size_t>(bn1) * H_STATES;
                const double* j2 = vw_cur + static_cast<size_t>(bn2) * H_STATES;
                const double* j3 = vw_cur + static_cast<size_t>(bn3) * H_STATES;
                uint8_t* pout = pol.data() + static_cast<size_t>(b) * H_STATES;
                for (int qh = 0; qh < 243; ++qh) {
                    int nh = dcp1 * 243 + qh;
                    double jn0 = j0[nh] + b30_0, jn1 = j1[nh] + b30_1, jn2 = j2[nh] + b30_2, jn3 = j3[nh] + b30_3;
                    const double* lut0 = c7_lut[dn0][dcp1];
                    const double* lut1 = c7_lut[dn1][dcp1];
                    const double* lut2 = c7_lut[dn2][dcp1];
                    const double* lut3 = c7_lut[dn3][dcp1];
                    int hb = 3 * qh;
                    for (int rem = 0; rem < 3; ++rem) {
                        double v0 = alpha7 * lut0[rem] + jn0;
                        double v1 = alpha7 * lut1[rem] + jn1;
                        double v2 = alpha7 * lut2[rem] + jn2;
                        double v3 = alpha7 * lut3[rem] + jn3;
                        uint8_t ba = 0;
                        double bv = v0;
                        if (v1 > bv) { bv = v1; ba = 1; }
                        if (v2 > bv) { bv = v2; ba = 2; }
                        if (v3 > bv) { bv = v3; ba = 3; }
                        pout[hb + rem] = ba;
                    }
                }
            }
        });
        for (int b = 0; b < N_base; ++b) {
            for (int a = 0; a < 4; ++a) {
                double bw = alpha30 * c30_tab[a][b] + alpha90 * c90_tab[a][b];
                for (int h5 = 0; h5 < 3; ++h5) {
                    double wmax = bw + alpha7 * c7_lut[d7_of[nxt_base[a][b]] + 1][d7_of[b] + 1][h5];
                    if (wmax > max_edge_w) max_edge_w = wmax;
                }
            }
        }
        const double tol_l = 1e-13 * max_edge_w;
        const double tol_v = 1e-11 * max_edge_w;
        const double tie_l = 1e-14 * max_edge_w;

        double* lam = buf2.data();
        double* val = buf3.data();
        double* w_pol = buf4.data();
        int32_t* succ = reinterpret_cast<int32_t*>(buf5.data()); // reuse buf5 bytes for succ[N] (4*N < 8*N)

        std::vector<int32_t> path_buf;
        path_buf.reserve(4096);
        int how_it = 0;
        for (; how_it < 300; ++how_it) {
            // Compute w_pol and succ in parallel
            pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
                for (int b = b_start; b < b_end; ++b) {
                    int dcp1 = d7_of[b] + 1;
                    const uint8_t* pin = pol.data() + static_cast<size_t>(b) * H_STATES;
                    double* wout = w_pol + static_cast<size_t>(b) * H_STATES;
                    int32_t* sout = succ + static_cast<size_t>(b) * H_STATES;
                    for (int h = 0; h < H_STATES; ++h) {
                        uint8_t a = pin[h];
                        int bn = nxt_base[a][b];
                        int nh = dcp1 * 243 + (h / 3);
                        int rem = h % 3;
                        sout[h] = static_cast<int32_t>(bn) * H_STATES + nh;
                        wout[h] = alpha7 * c7_lut[d7_of[bn] + 1][dcp1][rem]
                                + alpha30 * c30_tab[a][b]
                                + alpha90 * c90_tab[a][b];
                    }
                }
            });

            std::fill(mark.begin(), mark.end(), 0);
            int32_t mark_id = 0;
            for (int32_t start = 0; start < N; ++start) {
                if (mark[start] != 0) continue;
                ++mark_id;
                path_buf.clear();
                int32_t curr = start;
                while (mark[curr] == 0) {
                    mark[curr] = mark_id;
                    path_buf.push_back(curr);
                    curr = succ[curr];
                }
                double c_target, v_target;
                int fill_end;
                if (mark[curr] == mark_id) {
                    int cyc_idx = 0;
                    while (path_buf[cyc_idx] != curr) ++cyc_idx;
                    int cyc_len = static_cast<int>(path_buf.size()) - cyc_idx;
                    double c_sum = 0.0;
                    for (int k = cyc_idx; k < static_cast<int>(path_buf.size()); ++k) {
                        c_sum += w_pol[path_buf[k]];
                    }
                    double c_mean = c_sum / static_cast<double>(cyc_len);
                    lam[path_buf[cyc_idx]] = c_mean;
                    val[path_buf[cyc_idx]] = 0.0;
                    double running = 0.0;
                    for (int k = static_cast<int>(path_buf.size()) - 1; k > cyc_idx; --k) {
                        int32_t u = path_buf[k];
                        running = w_pol[u] - c_mean + running;
                        lam[u] = c_mean;
                        val[u] = running;
                    }
                    c_target = c_mean;
                    v_target = val[curr];
                    fill_end = cyc_idx;
                } else {
                    c_target = lam[curr];
                    v_target = val[curr];
                    fill_end = static_cast<int>(path_buf.size());
                }
                for (int k = fill_end - 1; k >= 0; --k) {
                    int32_t u = path_buf[k];
                    v_target = w_pol[u] - c_target + v_target;
                    lam[u] = c_target;
                    val[u] = v_target;
                }
            }

            // Policy improvement in parallel
            std::atomic<int> any_imp{0};
            pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
                int local_imp = 0;
                for (int b = b_start; b < b_end; ++b) {
                    int dcp1 = d7_of[b] + 1;
                    int bn0 = nxt_base[0][b], bn1 = nxt_base[1][b], bn2 = nxt_base[2][b], bn3 = nxt_base[3][b];
                    int dn0 = d7_of[bn0] + 1, dn1 = d7_of[bn1] + 1, dn2 = d7_of[bn2] + 1, dn3 = d7_of[bn3] + 1;
                    double b30_0 = alpha30 * c30_tab[0][b] + alpha90 * c90_tab[0][b];
                    double b30_1 = alpha30 * c30_tab[1][b] + alpha90 * c90_tab[1][b];
                    double b30_2 = alpha30 * c30_tab[2][b] + alpha90 * c90_tab[2][b];
                    double b30_3 = alpha30 * c30_tab[3][b] + alpha90 * c90_tab[3][b];

                    const double* l0 = lam + static_cast<size_t>(bn0) * H_STATES;
                    const double* l1 = lam + static_cast<size_t>(bn1) * H_STATES;
                    const double* l2 = lam + static_cast<size_t>(bn2) * H_STATES;
                    const double* l3 = lam + static_cast<size_t>(bn3) * H_STATES;
                    const double* v0p = val + static_cast<size_t>(bn0) * H_STATES;
                    const double* v1p = val + static_cast<size_t>(bn1) * H_STATES;
                    const double* v2p = val + static_cast<size_t>(bn2) * H_STATES;
                    const double* v3p = val + static_cast<size_t>(bn3) * H_STATES;

                    const double* lc = lam + static_cast<size_t>(b) * H_STATES;
                    const double* vc = val + static_cast<size_t>(b) * H_STATES;
                    uint8_t* pout = pol.data() + static_cast<size_t>(b) * H_STATES;

                    const double* lut0 = c7_lut[dn0][dcp1];
                    const double* lut1 = c7_lut[dn1][dcp1];
                    const double* lut2 = c7_lut[dn2][dcp1];
                    const double* lut3 = c7_lut[dn3][dcp1];

                    for (int qh = 0; qh < 243; ++qh) {
                        int nh = dcp1 * 243 + qh;
                        double ln[4] = {l0[nh], l1[nh], l2[nh], l3[nh]};
                        double max_ln = std::max(std::max(ln[0], ln[1]), std::max(ln[2], ln[3]));
                        double vn[4] = {
                            v0p[nh] + b30_0 - ln[0],
                            v1p[nh] + b30_1 - ln[1],
                            v2p[nh] + b30_2 - ln[2],
                            v3p[nh] + b30_3 - ln[3]
                        };
                        int hb = 3 * qh;
                        for (int rem = 0; rem < 3; ++rem) {
                            int u_h = hb + rem;
                            double cur_l = lc[u_h];
                            double cur_v = vc[u_h];
                            double cs[4] = {
                                vn[0] + alpha7 * lut0[rem],
                                vn[1] + alpha7 * lut1[rem],
                                vn[2] + alpha7 * lut2[rem],
                                vn[3] + alpha7 * lut3[rem]
                            };
                            bool imp = false;
                            for (int a = 0; a < 4; ++a) {
                                if (ln[a] > cur_l + tol_l || (std::abs(ln[a] - cur_l) <= tol_l && cs[a] > cur_v + tol_v)) {
                                    imp = true;
                                    break;
                                }
                            }
                            if (imp) {
                                uint8_t ba = 0;
                                double bscore = -1e300;
                                for (int a = 0; a < 4; ++a) {
                                    if (ln[a] >= max_ln - tie_l && cs[a] > bscore) {
                                        bscore = cs[a];
                                        ba = static_cast<uint8_t>(a);
                                    }
                                }
                                pout[u_h] = ba;
                                local_imp = 1;
                            }
                        }
                    }
                }
                if (local_imp) any_imp.store(1, std::memory_order_relaxed);
            });
            if (!any_imp.load(std::memory_order_relaxed)) {
                ++how_it;
                break;
            }
        }
        res.howard_iters = how_it;

        // Extract maximizing cycle and its exact 3-component mean features
        int32_t max_u = 0;
        double best_lam_v = lam[0];
        for (int32_t u = 1; u < N; ++u) {
            if (lam[u] > best_lam_v) {
                best_lam_v = lam[u];
                max_u = u;
            }
        }
        std::fill(mark.begin(), mark.end(), -1);
        path_buf.clear();
        int32_t cu = max_u;
        while (mark[cu] == -1) {
            mark[cu] = static_cast<int32_t>(path_buf.size());
            path_buf.push_back(cu);
            int b = cu / H_STATES;
            int h = cu % H_STATES;
            uint8_t a = pol[cu];
            cu = static_cast<int32_t>(nxt_base[a][b]) * H_STATES + (d7_of[b] + 1) * 243 + (h / 3);
        }
        int cyc_start = mark[cu];
        int cyc_len = static_cast<int>(path_buf.size()) - cyc_start;
        double sum_f[3] = {0.0, 0.0, 0.0};
        for (int k = cyc_start; k < static_cast<int>(path_buf.size()); ++k) {
            int32_t u = path_buf[k];
            int b = u / H_STATES;
            int rem = u % 3;
            uint8_t a = pol[u];
            sum_f[0] += edge_comp(0, b, a, rem);
            sum_f[1] += edge_comp(1, b, a, rem);
            sum_f[2] += edge_comp(2, b, a, rem);
        }
        for (int j = 0; j < 3; ++j) res.cyc_feat[j] = sum_f[j] / static_cast<double>(cyc_len);
        res.lam_star = alpha7 * res.cyc_feat[0] + alpha30 * res.cyc_feat[1] + alpha90 * res.cyc_feat[2];
        res.lam_cert = res.lam_star * (1.0 + 1e-10) + 1e-13;
        auto t_hw1 = std::chrono::steady_clock::now();
        res.runtime_howard_s = std::chrono::duration<double>(t_hw1 - t_hw0).count();

        // 3) Infinite-horizon potential Phi_inf relaxation starting from V_tail
        // Use buf0 = V_tail, buf1 = Phi_cur, buf2 = Phi_nxt
        auto t_phi0 = std::chrono::steady_clock::now();
        double* vt_arr = buf0.data();
        compute_vtail(alpha7, alpha30, alpha90, vt_arr);
        double* phi_cur = buf1.data();
        double* phi_nxt = buf2.data();
        pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
            std::copy(vt_arr + static_cast<size_t>(b_start) * H_STATES,
                      vt_arr + static_cast<size_t>(b_end) * H_STATES,
                      phi_cur + static_cast<size_t>(b_start) * H_STATES);
        });
        const double lam_c = res.lam_cert;
        int phi_it = 0;
        for (; phi_it < 5000; ++phi_it) {
            std::vector<double> max_diffs(pool.num_threads(), 0.0);
            pool.parallel_for_base(N_base, [&](int b_start, int b_end, int tid) {
                double ldiff = 0.0;
                for (int b = b_start; b < b_end; ++b) {
                    int dcp1 = d7_of[b] + 1;
                    int bn0 = nxt_base[0][b], bn1 = nxt_base[1][b], bn2 = nxt_base[2][b], bn3 = nxt_base[3][b];
                    int dn0 = d7_of[bn0] + 1, dn1 = d7_of[bn1] + 1, dn2 = d7_of[bn2] + 1, dn3 = d7_of[bn3] + 1;
                    double b30_0 = alpha30 * c30_tab[0][b] + alpha90 * c90_tab[0][b] - lam_c;
                    double b30_1 = alpha30 * c30_tab[1][b] + alpha90 * c90_tab[1][b] - lam_c;
                    double b30_2 = alpha30 * c30_tab[2][b] + alpha90 * c90_tab[2][b] - lam_c;
                    double b30_3 = alpha30 * c30_tab[3][b] + alpha90 * c90_tab[3][b] - lam_c;
                    const double* p0 = phi_cur + static_cast<size_t>(bn0) * H_STATES;
                    const double* p1 = phi_cur + static_cast<size_t>(bn1) * H_STATES;
                    const double* p2 = phi_cur + static_cast<size_t>(bn2) * H_STATES;
                    const double* p3 = phi_cur + static_cast<size_t>(bn3) * H_STATES;
                    const double* pself = phi_cur + static_cast<size_t>(b) * H_STATES;
                    const double* vtself = vt_arr + static_cast<size_t>(b) * H_STATES;
                    double* pout = phi_nxt + static_cast<size_t>(b) * H_STATES;
                    const double* lut0 = c7_lut[dn0][dcp1];
                    const double* lut1 = c7_lut[dn1][dcp1];
                    const double* lut2 = c7_lut[dn2][dcp1];
                    const double* lut3 = c7_lut[dn3][dcp1];
                    for (int qh = 0; qh < 243; ++qh) {
                        int nh = dcp1 * 243 + qh;
                        double j0 = p0[nh] + b30_0, j1 = p1[nh] + b30_1, j2 = p2[nh] + b30_2, j3 = p3[nh] + b30_3;
                        int hb = 3 * qh;
                        for (int rem = 0; rem < 3; ++rem) {
                            int uh = hb + rem;
                            double bv = std::max(
                                std::max(alpha7 * lut0[rem] + j0, alpha7 * lut1[rem] + j1),
                                std::max(alpha7 * lut2[rem] + j2, alpha7 * lut3[rem] + j3)
                            );
                            double nv = std::max(vtself[uh], bv);
                            pout[uh] = nv;
                            ldiff = std::max(ldiff, std::abs(nv - pself[uh]));
                        }
                    }
                }
                max_diffs[tid] = ldiff;
            });
            std::swap(phi_cur, phi_nxt);
            double gdiff = 0.0;
            for (double d : max_diffs) gdiff = std::max(gdiff, d);
            if (gdiff <= 1e-13) {
                ++phi_it;
                break;
            }
        }
        res.phi_iters = phi_it;

        // Check edge violation and compute B_tail on is_diag states (r == rp, hist == 364)
        double b_tail = -1e300;
        for (int r = 0; r < S; ++r) {
            int u = (r * S + r) * H_STATES + HIST_ZERO;
            b_tail = std::max(b_tail, phi_cur[u]);
        }
        res.B_tail = b_tail;

        std::vector<double> max_viols(pool.num_threads(), 0.0);
        pool.parallel_for_base(N_base, [&](int b_start, int b_end, int tid) {
            double lv = -1e300;
            for (int b = b_start; b < b_end; ++b) {
                int dcp1 = d7_of[b] + 1;
                const double* pself = phi_cur + static_cast<size_t>(b) * H_STATES;
                for (int a = 0; a < 4; ++a) {
                    int bn = nxt_base[a][b];
                    double bw = alpha30 * c30_tab[a][b] + alpha90 * c90_tab[a][b] - lam_c;
                    const double* pn = phi_cur + static_cast<size_t>(bn) * H_STATES;
                    const double* lut = c7_lut[d7_of[bn] + 1][dcp1];
                    for (int qh = 0; qh < 243; ++qh) {
                        int nh = dcp1 * 243 + qh;
                        double pv = pn[nh] + bw;
                        int hb = 3 * qh;
                        for (int rem = 0; rem < 3; ++rem) {
                            lv = std::max(lv, (alpha7 * lut[rem] + pv) - pself[hb + rem]);
                        }
                    }
                }
            }
            max_viols[tid] = lv;
        });
        double ev = -1e300;
        for (double v : max_viols) ev = std::max(ev, v);
        res.phi_edge_viol = ev;

        if (keep_phi_in_buf1 && phi_cur != buf1.data()) {
            pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
                std::copy(phi_cur + static_cast<size_t>(b_start) * H_STATES,
                          phi_cur + static_cast<size_t>(b_end) * H_STATES,
                          buf1.data() + static_cast<size_t>(b_start) * H_STATES);
            });
        }
        auto t_phi1 = std::chrono::steady_clock::now();
        res.runtime_phi_s = std::chrono::duration<double>(t_phi1 - t_phi0).count();
        return res;
    }

    struct IntCertResult {
        int64_t int_scale = INT_SCALE;
        int64_t lam_int = 0;
        int64_t B_all_int = 0;
        int64_t B_tail_int = 0;
        int64_t min_term_diff_int = 0;
        int64_t max_edge_res_int = 0;
        int64_t max_abs_i64 = 0;
        int64_t max_curve_margin_int = 0;
        int relax_iters_int = 0;
        int violations = 0;
        double lam_cert_exact = 0.0;
        double B_tail_exact = 0.0;
        double runtime_int_s = 0.0;
    };

    IntCertResult run_integer_certify(
        int h_knot,
        double alpha7, double alpha30, double alpha90,
        double lam_cert,
        double beta_tail,
        const std::vector<double>& rho_prefix
    ) {
        auto t0 = std::chrono::steady_clock::now();
        IntCertResult ic;
        const double scale_d = static_cast<double>(INT_SCALE);

        // Precompute rounded-up integer edge component tables:
        // Since each edge weight is non-negative, w_int(b, a, rem) = ceil(w * 10^14).
        // Compute small table w_base_i64[4][N_base][3] -> 4 * 8,281 * 3 * 8B = 795 KB!
        std::vector<int64_t> w_lut(static_cast<size_t>(N_base) * 12, 0);
        auto w_at = [&](int b, int a, int rem) -> int64_t {
            return w_lut[static_cast<size_t>(b) * 12 + a * 3 + rem];
        };
        int64_t max_w_i64 = 0;
        for (int b = 0; b < N_base; ++b) {
            int dcp1 = d7_of[b] + 1;
            for (int a = 0; a < 4; ++a) {
                int bn = nxt_base[a][b];
                int dnp1 = d7_of[bn] + 1;
                double bw = alpha30 * c30_tab[a][b] + alpha90 * c90_tab[a][b];
                for (int rem = 0; rem < 3; ++rem) {
                    double w = bw + alpha7 * c7_lut[dnp1][dcp1][rem];
                    int64_t wi = static_cast<int64_t>(std::ceil(w * scale_d));
                    w_lut[static_cast<size_t>(b) * 12 + a * 3 + rem] = wi;
                    if (wi > max_w_i64) max_w_i64 = wi;
                }
            }
        }

        // Alias buf1 (already holding Phi_inf!), buf2, buf3, buf4 as int64_t arrays
        // Save R_int into buf2 (after initializing from buf1=Phi_inf!), compute vt_int in buf0.
        int64_t* vt_i = reinterpret_cast<int64_t*>(buf0.data());
        int64_t* R_cur = reinterpret_cast<int64_t*>(buf2.data());
        int64_t* R_nxt = reinterpret_cast<int64_t*>(buf3.data());
        const double* phi_warm = buf1.data();

        // Warm-start R_cur from ceil(phi_warm * scale_d) FIRST before touching buf1
        pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
            for (int b = b_start; b < b_end; ++b) {
                size_t off = static_cast<size_t>(b) * H_STATES;
                for (int h = 0; h < H_STATES; ++h) {
                    R_cur[off + h] = static_cast<int64_t>(std::ceil(phi_warm[off + h] * scale_d));
                }
            }
        });

        // Compute exact topological integer V_tail in vt_i using rounded-up w_lut(b, 0/3, rem)
        int64_t vt_diag_i[H_STATES];
        std::fill(vt_diag_i, vt_diag_i + H_STATES, 0);
        int64_t wi_diag0[3] = {w_at(0, 0, 0), w_at(0, 0, 1), w_at(0, 0, 2)};
        for (int iter = 0; iter < 8; ++iter) {
            int64_t nxt_d[H_STATES];
            for (int h = 0; h < H_STATES; ++h) {
                nxt_d[h] = wi_diag0[h % 3] + vt_diag_i[243 + (h / 3)];
            }
            std::copy(nxt_d, nxt_d + H_STATES, vt_diag_i);
        }
        for (int r = 0; r < S; ++r) {
            int b = r * S + r;
            int64_t* vp = vt_i + static_cast<size_t>(b) * H_STATES;
            for (int h = 0; h < H_STATES; ++h) vp[h] = vt_diag_i[h];
        }
        for (int lv = 1; lv <= W_max; ++lv) {
            for (int b = 0; b < N_base; ++b) {
                if (is_diag_base[b] || level_of[b] != lv) continue;
                int bn0 = nxt_base[0][b], bn3 = nxt_base[3][b];
                int dcp1 = d7_of[b] + 1;
                const int64_t* p0 = vt_i + static_cast<size_t>(bn0) * H_STATES;
                const int64_t* p3 = vt_i + static_cast<size_t>(bn3) * H_STATES;
                int64_t* pout = vt_i + static_cast<size_t>(b) * H_STATES;
                int64_t w0_r[3] = {w_at(b, 0, 0), w_at(b, 0, 1), w_at(b, 0, 2)};
                int64_t w3_r[3] = {w_at(b, 3, 0), w_at(b, 3, 1), w_at(b, 3, 2)};
                for (int qh = 0; qh < 243; ++qh) {
                    int nh = dcp1 * 243 + qh;
                    int hb = 3 * qh;
                    for (int rem = 0; rem < 3; ++rem) {
                        int64_t v0 = w0_r[rem] + p0[nh];
                        int64_t v3 = w3_r[rem] + p3[nh];
                        pout[hb + rem] = std::max(v0, v3);
                    }
                }
            }
        }

        // Enforce R_cur >= vt_i
        pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
            for (int b = b_start; b < b_end; ++b) {
                size_t off = static_cast<size_t>(b) * H_STATES;
                for (int h = 0; h < H_STATES; ++h) {
                    if (R_cur[off + h] < vt_i[off + h]) R_cur[off + h] = vt_i[off + h];
                }
            }
        });

        const int64_t lam_i = static_cast<int64_t>(std::ceil(lam_cert * scale_d)) + 1000LL;
        ic.lam_int = lam_i;
        ic.lam_cert_exact = static_cast<double>(lam_i) / scale_d;

        int it_r = 0;
        for (; it_r < 2000; ++it_r) {
            std::atomic<int> changed{0};
            pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
                int lchg = 0;
                for (int b = b_start; b < b_end; ++b) {
                    int dcp1 = d7_of[b] + 1;
                    const int64_t* r0 = R_cur + static_cast<size_t>(nxt_base[0][b]) * H_STATES;
                    const int64_t* r1 = R_cur + static_cast<size_t>(nxt_base[1][b]) * H_STATES;
                    const int64_t* r2 = R_cur + static_cast<size_t>(nxt_base[2][b]) * H_STATES;
                    const int64_t* r3 = R_cur + static_cast<size_t>(nxt_base[3][b]) * H_STATES;
                    const int64_t* rself = R_cur + static_cast<size_t>(b) * H_STATES;
                    int64_t* rout = R_nxt + static_cast<size_t>(b) * H_STATES;
                    const int64_t* wl = &w_lut[static_cast<size_t>(b) * 12];
                    for (int qh = 0; qh < 243; ++qh) {
                        int nh = dcp1 * 243 + qh;
                        int64_t b0 = r0[nh] - lam_i, b1 = r1[nh] - lam_i, b2 = r2[nh] - lam_i, b3 = r3[nh] - lam_i;
                        int hb = 3 * qh;
                        for (int rem = 0; rem < 3; ++rem) {
                            int64_t best_v = rself[hb + rem];
                            int64_t c0 = wl[0 + rem] + b0;
                            int64_t c1 = wl[3 + rem] + b1;
                            int64_t c2 = wl[6 + rem] + b2;
                            int64_t c3 = wl[9 + rem] + b3;
                            if (c0 > best_v) best_v = c0;
                            if (c1 > best_v) best_v = c1;
                            if (c2 > best_v) best_v = c2;
                            if (c3 > best_v) best_v = c3;
                            rout[hb + rem] = best_v;
                            if (best_v > rself[hb + rem]) lchg = 1;
                        }
                    }
                }
                if (lchg) changed.store(1, std::memory_order_relaxed);
            });
            std::swap(R_cur, R_nxt);
            if (!changed.load(std::memory_order_relaxed)) {
                ++it_r;
                break;
            }
        }
        ic.relax_iters_int = it_r;

        // Check min_term_diff_int & max_edge_res_int & max_abs_i64 over ALL N states
        std::vector<int64_t> t_min_td(pool.num_threads(), std::numeric_limits<int64_t>::max());
        std::vector<int64_t> t_max_er(pool.num_threads(), std::numeric_limits<int64_t>::min());
        std::vector<int64_t> t_max_abs(pool.num_threads(), 0);
        pool.parallel_for_base(N_base, [&](int b_start, int b_end, int tid) {
            int64_t lmtd = std::numeric_limits<int64_t>::max();
            int64_t lmer = std::numeric_limits<int64_t>::min();
            int64_t lma = 0;
            for (int b = b_start; b < b_end; ++b) {
                int dcp1 = d7_of[b] + 1;
                const int64_t* r0 = R_cur + static_cast<size_t>(nxt_base[0][b]) * H_STATES;
                const int64_t* r1 = R_cur + static_cast<size_t>(nxt_base[1][b]) * H_STATES;
                const int64_t* r2 = R_cur + static_cast<size_t>(nxt_base[2][b]) * H_STATES;
                const int64_t* r3 = R_cur + static_cast<size_t>(nxt_base[3][b]) * H_STATES;
                const int64_t* rs = R_cur + static_cast<size_t>(b) * H_STATES;
                const int64_t* vts = vt_i + static_cast<size_t>(b) * H_STATES;
                const int64_t* wl = &w_lut[static_cast<size_t>(b) * 12];
                for (int qh = 0; qh < 243; ++qh) {
                    int nh = dcp1 * 243 + qh;
                    int hb = 3 * qh;
                    for (int rem = 0; rem < 3; ++rem) {
                        int uh = hb + rem;
                        int64_t ru = rs[uh];
                        lmtd = std::min(lmtd, ru - vts[uh]);
                        lma = std::max(lma, std::abs(ru));
                        lmer = std::max(lmer, wl[0 + rem] - lam_i - ru + r0[nh]);
                        lmer = std::max(lmer, wl[3 + rem] - lam_i - ru + r1[nh]);
                        lmer = std::max(lmer, wl[6 + rem] - lam_i - ru + r2[nh]);
                        lmer = std::max(lmer, wl[9 + rem] - lam_i - ru + r3[nh]);
                    }
                }
            }
            t_min_td[tid] = lmtd;
            t_max_er[tid] = lmer;
            t_max_abs[tid] = lma;
        });
        ic.min_term_diff_int = *std::min_element(t_min_td.begin(), t_min_td.end());
        ic.max_edge_res_int = *std::max_element(t_max_er.begin(), t_max_er.end());
        int64_t max_r_abs = *std::max_element(t_max_abs.begin(), t_max_abs.end());
        ic.max_abs_i64 = max_r_abs + static_cast<int64_t>(h_knot + 2) * (max_w_i64 + lam_i);

        ic.B_all_int = std::numeric_limits<int64_t>::min();
        for (int r = 0; r < S; ++r) {
            int u = (r * S + r) * H_STATES + HIST_ZERO;
            ic.B_all_int = std::max(ic.B_all_int, R_cur[u]);
        }

        // Exact int64_t h_knot-step finite DP from vt_i (buf4 / buf5) AND K_{h_knot} from R_cur (buf1 / R_nxt)
        int64_t* J_cur = reinterpret_cast<int64_t*>(buf4.data());
        int64_t* J_nxt = reinterpret_cast<int64_t*>(buf5.data());
        int64_t* K_cur = reinterpret_cast<int64_t*>(buf1.data());
        int64_t* K_nxt = R_nxt;
        pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
            size_t lo = static_cast<size_t>(b_start) * H_STATES;
            size_t hi = static_cast<size_t>(b_end) * H_STATES;
            std::copy(vt_i + lo, vt_i + hi, J_cur + lo);
            std::copy(R_cur + lo, R_cur + hi, K_cur + lo);
        });

        std::vector<int64_t> opt_i(h_knot, 0);
        for (int step = 0; step < h_knot; ++step) {
            pool.parallel_for_base(N_base, [&](int b_start, int b_end, int) {
                for (int b = b_start; b < b_end; ++b) {
                    int dcp1 = d7_of[b] + 1;
                    const int64_t* j0 = J_cur + static_cast<size_t>(nxt_base[0][b]) * H_STATES;
                    const int64_t* j1 = J_cur + static_cast<size_t>(nxt_base[1][b]) * H_STATES;
                    const int64_t* j2 = J_cur + static_cast<size_t>(nxt_base[2][b]) * H_STATES;
                    const int64_t* j3 = J_cur + static_cast<size_t>(nxt_base[3][b]) * H_STATES;
                    const int64_t* k0 = K_cur + static_cast<size_t>(nxt_base[0][b]) * H_STATES;
                    const int64_t* k1 = K_cur + static_cast<size_t>(nxt_base[1][b]) * H_STATES;
                    const int64_t* k2 = K_cur + static_cast<size_t>(nxt_base[2][b]) * H_STATES;
                    const int64_t* k3 = K_cur + static_cast<size_t>(nxt_base[3][b]) * H_STATES;
                    int64_t* jout = J_nxt + static_cast<size_t>(b) * H_STATES;
                    int64_t* kout = K_nxt + static_cast<size_t>(b) * H_STATES;
                    const int64_t* wl = &w_lut[static_cast<size_t>(b) * 12];
                    for (int qh = 0; qh < 243; ++qh) {
                        int nh = dcp1 * 243 + qh;
                        int hb = 3 * qh;
                        for (int rem = 0; rem < 3; ++rem) {
                            int uh = hb + rem;
                            int64_t jbest = std::max(
                                std::max(wl[0 + rem] + j0[nh], wl[3 + rem] + j1[nh]),
                                std::max(wl[6 + rem] + j2[nh], wl[9 + rem] + j3[nh])
                            );
                            int64_t kbest = std::max(
                                std::max(wl[0 + rem] - lam_i + k0[nh], wl[3 + rem] - lam_i + k1[nh]),
                                std::max(wl[6 + rem] - lam_i + k2[nh], wl[9 + rem] - lam_i + k3[nh])
                            );
                            jout[uh] = jbest;
                            kout[uh] = kbest;
                        }
                    }
                }
            });
            std::swap(J_cur, J_nxt);
            std::swap(K_cur, K_nxt);
            int64_t bdiag = std::numeric_limits<int64_t>::min();
            for (int r = 0; r < S; ++r) {
                int u = (r * S + r) * H_STATES + HIST_ZERO;
                bdiag = std::max(bdiag, J_cur[u]);
            }
            opt_i[step] = bdiag;
        }
        ic.B_tail_int = std::numeric_limits<int64_t>::min();
        for (int r = 0; r < S; ++r) {
            int u = (r * S + r) * H_STATES + HIST_ZERO;
            ic.B_tail_int = std::max(ic.B_tail_int, K_cur[u]);
        }
        ic.B_tail_exact = static_cast<double>(ic.B_tail_int) / scale_d;

        int viol = 0;
        if (ic.min_term_diff_int < 0) ++viol;
        if (ic.max_edge_res_int > 0) ++viol;
        int64_t max_margin = std::numeric_limits<int64_t>::min();
        for (int h = 0; h < h_knot; ++h) {
            int64_t rho_f = static_cast<int64_t>(std::floor(rho_prefix[h] * scale_d));
            int64_t d = opt_i[h] - rho_f;
            if (d > 0) ++viol;
            if (d > max_margin) max_margin = d;
        }
        int64_t rho_last_f = static_cast<int64_t>(std::floor(rho_prefix[h_knot - 1] * scale_d));
        int64_t knot_diff = (ic.B_tail_int + static_cast<int64_t>(h_knot) * lam_i) - rho_last_f;
        int64_t beta_f = static_cast<int64_t>(std::floor(beta_tail * scale_d));
        int64_t slope_diff = lam_i - beta_f;
        if (knot_diff > 0) ++viol;
        if (slope_diff > 0) ++viol;
        max_margin = std::max(max_margin, std::max(knot_diff, slope_diff));

        ic.max_curve_margin_int = max_margin;
        ic.violations = viol;
        auto t1 = std::chrono::steady_clock::now();
        ic.runtime_int_s = std::chrono::duration<double>(t1 - t0).count();
        return ic;
    }
};

static void print_json_eval(const SolverWorkspace& ws, const SolverWorkspace::EvalResult& er, double tot_s) {
    std::ostringstream oss;
    oss << std::setprecision(17);
    oss << "{";
    oss << "\"n_states_total\":" << ws.N << ",";
    oss << "\"n_states_reachable\":" << ws.n_reachable << ",";
    oss << "\"lam_star\":" << er.lam_star << ",";
    oss << "\"lam_cert\":" << er.lam_cert << ",";
    oss << "\"B_tail\":" << er.B_tail << ",";
    oss << "\"howard_iters\":" << er.howard_iters << ",";
    oss << "\"phi_iters\":" << er.phi_iters << ",";
    oss << "\"vt_max_res\":" << er.vt_max_res << ",";
    oss << "\"phi_edge_viol\":" << er.phi_edge_viol << ",";
    oss << "\"runtime_dp_s\":" << er.runtime_dp_s << ",";
    oss << "\"runtime_howard_s\":" << er.runtime_howard_s << ",";
    oss << "\"runtime_phi_s\":" << er.runtime_phi_s << ",";
    oss << "\"runtime_total_s\":" << tot_s << ",";
    oss << "\"peak_rss_mb\":" << get_peak_rss_mb() << ",";
    oss << "\"cyc_feat\":[" << er.cyc_feat[0] << "," << er.cyc_feat[1] << "," << er.cyc_feat[2] << "],";
    oss << "\"opt\":[";
    for (size_t i = 0; i < er.opt.size(); ++i) {
        if (i) oss << ",";
        oss << er.opt[i];
    }
    oss << "],\"feat_by_h\":[";
    for (size_t i = 0; i < er.opt.size(); ++i) {
        if (i) oss << ",";
        oss << "[" << er.feat_by_h[i * 3 + 0] << "," << er.feat_by_h[i * 3 + 1] << "," << er.feat_by_h[i * 3 + 2] << "]";
    }
    oss << "]}\n";
    std::cout << oss.str() << std::flush;
}

static void print_json_certify(
    const SolverWorkspace& ws,
    const SolverWorkspace::EvalResult& er,
    const SolverWorkspace::IntCertResult& ic,
    double tot_s
) {
    std::ostringstream oss;
    oss << std::setprecision(17);
    oss << "{";
    oss << "\"n_states_total\":" << ws.N << ",";
    oss << "\"n_states_reachable\":" << ws.n_reachable << ",";
    oss << "\"n_threads\":" << ws.pool.num_threads() << ",";
    oss << "\"lam_star\":" << er.lam_star << ",";
    oss << "\"lam_cert\":" << er.lam_cert << ",";
    oss << "\"B_tail\":" << er.B_tail << ",";
    oss << "\"howard_iters\":" << er.howard_iters << ",";
    oss << "\"phi_iters\":" << er.phi_iters << ",";
    oss << "\"vt_max_res\":" << er.vt_max_res << ",";
    oss << "\"phi_edge_viol\":" << er.phi_edge_viol << ",";
    oss << "\"runtime_dp_s\":" << er.runtime_dp_s << ",";
    oss << "\"runtime_howard_s\":" << er.runtime_howard_s << ",";
    oss << "\"runtime_phi_s\":" << er.runtime_phi_s << ",";
    oss << "\"runtime_int_cert_s\":" << ic.runtime_int_s << ",";
    oss << "\"runtime_total_s\":" << tot_s << ",";
    oss << "\"peak_rss_mb\":" << get_peak_rss_mb() << ",";
    oss << "\"cyc_feat\":[" << er.cyc_feat[0] << "," << er.cyc_feat[1] << "," << er.cyc_feat[2] << "],";
    oss << "\"opt\":[";
    for (size_t i = 0; i < er.opt.size(); ++i) {
        if (i) oss << ",";
        oss << er.opt[i];
    }
    oss << "],";
    oss << "\"integer_cert\":{";
    oss << "\"int_scale\":" << ic.int_scale << ",";
    oss << "\"lam_int\":" << ic.lam_int << ",";
    oss << "\"lam_cert_exact\":" << ic.lam_cert_exact << ",";
    oss << "\"B_all_int\":" << ic.B_all_int << ",";
    oss << "\"B_tail_int\":" << ic.B_tail_int << ",";
    oss << "\"B_tail_exact\":" << ic.B_tail_exact << ",";
    oss << "\"min_term_diff_int\":" << ic.min_term_diff_int << ",";
    oss << "\"max_edge_res_int\":" << ic.max_edge_res_int << ",";
    oss << "\"max_abs_i64\":" << ic.max_abs_i64 << ",";
    oss << "\"max_curve_margin_int\":" << ic.max_curve_margin_int << ",";
    oss << "\"relax_iters_int\":" << ic.relax_iters_int << ",";
    oss << "\"violations\":" << ic.violations;
    oss << "}}\n";
    std::cout << oss.str() << std::flush;
}

int main(int argc, char** argv) {
    int n_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (n_threads <= 0) n_threads = 8;
    if (n_threads > 16) n_threads = 16;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--threads") {
            n_threads = std::max(1, std::atoi(argv[i + 1]));
        }
    }

    SolverWorkspace ws(n_threads);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "QUIT") {
            break;
        } else if (cmd == "EVAL") {
            int w_max, h_knot;
            double a1, a7, g30, g90, al7, al30, al90;
            iss >> w_max >> a1 >> a7 >> g30 >> g90 >> al7 >> al30 >> al90 >> h_knot;
            auto t0 = std::chrono::steady_clock::now();
            ws.init_geometry(w_max);
            ws.setup_edge_tables(a1, a7, g30, g90);
            auto er = ws.run_eval(h_knot, al7, al30, al90, false);
            double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            print_json_eval(ws, er, tot_s);
        } else if (cmd == "CERTIFY") {
            int w_max, h_knot;
            double a1, a7, g30, g90, al7, al30, al90, beta_tail;
            std::string rho_path;
            iss >> w_max >> a1 >> a7 >> g30 >> g90 >> al7 >> al30 >> al90 >> h_knot >> beta_tail >> rho_path;
            std::ifstream rf(rho_path);
            if (!rf) {
                std::cerr << "Failed to open rho file: " << rho_path << "\n";
                return 2;
            }
            std::vector<double> rho_prefix(h_knot);
            for (int i = 0; i < h_knot; ++i) rf >> rho_prefix[i];
            auto t0 = std::chrono::steady_clock::now();
            ws.init_geometry(w_max);
            ws.setup_edge_tables(a1, a7, g30, g90);
            auto er = ws.run_eval(h_knot, al7, al30, al90, true);
            auto ic = ws.run_integer_certify(h_knot, al7, al30, al90, er.lam_cert, beta_tail, rho_prefix);
            double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            print_json_certify(ws, er, ic, tot_s);
        } else {
            std::cerr << "Unknown command: " << cmd << "\n";
            return 1;
        }
    }
    return 0;
}
