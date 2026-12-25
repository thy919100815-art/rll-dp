r"""
End-to-End Real WildChat-4.8M Benchmark
Structured Perpetual Multi-Horizon User-Time Differential Privacy

Strictly adheres to the benchmark protocol:
1. Fails closed if real WildChat-4.8M (local cache or pinned git object fallback)
   cannot be loaded or fails SHA-256 verification. Zero synthetic fallback.
2. Uses the exact canonical 420-day window (2023-11-20 Monday to 2025-01-12 Sunday,
   420 days = 60 full weeks) PLUS the authentic 91-day pre-window history
   (2023-08-21 Monday to 2023-11-19 Sunday) for stateful warmup (511 days total).
3. Zero-OOM O(events) sparse event-driven engines for all 895k+ users (lazy
   leaky bucket, sweep-line distinct services, event-driven swap-budgeted Top-k
   with per-category epoch cap l_{u,a} <= 2), verified bit-for-bit against dense
   reference simulators before running on the full dataset.
4. Fixed additive baselines: Tree-U (GLS) vs true Tree-2l (GLS, \sigma_l^2 \propto 2^l),
   Banded-MF (b=8 a=0.25, b=8 a=0.50, b=30 a=0.50), SDG-MH Daily-Gaussian (C=50, 100),
   and 25-point Leaky-Bucket real-sparsity sweep comparing LB-Daily vs LB-BLT.
5. 3-way Joint Convex Optimization across {Conversations, Distinct Services (m=5),
   Top-k Categories (|A|=20, k=3)}, full infinite-horizon verification (H=455, 995),
   and empirical adversarial state-machine stress audit (0 violations).
6. Dual evaluation regimes:
   - Regime A: Full-scale K=1 (all ~895,148 users, 20 CRN trials)
   - Regime B: Stratified K=8 disjoint cohorts (rank % 8, 5 CRN trials/cohort,
               paired 95% CIs, Holm-Bonferroni adjusted p-values).
"""

from __future__ import annotations

import ctypes
import sys
if sys.platform == "win32":
    import ctypes.wintypes
else:
    import resource
from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter

OUT_DIR = Path(__file__).resolve().parents[1]
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from deps.prepare_wildchat_public_manifest import (  # noqa: E402
    EXPECTED_LEGACY_4COLS_FILE_SHA256,
    load_or_fetch_4cols_parquet,
)

REPO_ROOT = OUT_DIR

# Calendar constants strictly aligned to run_wildchat_real_validation_v5.py
DATASET_ORIGIN = date(2023, 4, 9)
WIN_START_DATE = date(2023, 11, 20)
WIN_END_DATE = date(2025, 1, 12)
WIN_START_IDX = (WIN_START_DATE - DATASET_ORIGIN).days  # 225
WIN_END_IDX = (WIN_END_DATE - DATASET_ORIGIN).days      # 644
EVAL_DAYS = WIN_END_IDX - WIN_START_IDX + 1             # 420 (60 full weeks)
WARMUP_DAYS = 91                                        # 13 full weeks pre-window
EXT_START_IDX = WIN_START_IDX - WARMUP_DAYS             # 134 (2023-08-21 Monday)
TOTAL_DAYS = WARMUP_DAYS + EVAL_DAYS                    # 511
EVAL_SLICE = slice(WARMUP_DAYS, TOTAL_DAYS)             # [91..510] = 420 days
STEADY_SLICE = slice(WARMUP_DAYS + 90, TOTAL_DAYS)      # [181..510] = 330 days

M_SERVICES = 5
N_CATS = 20
TOPK_K = 3
K_COHORTS = 8

N_CRN_A = 20
N_CRN_B = 5
MASTER_SEED = 20261120


# =============================================================================
# 0. Memory & Statistical Helpers
# =============================================================================

def get_process_rss_bytes() -> Tuple[int, int]:
    """Read current process (WorkingSetSize, PeakWorkingSetSize) cross-platform."""
    if sys.platform != "win32":
        ru = resource.getrusage(resource.RUSAGE_SELF)
        rss = int(ru.ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        return rss, rss
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.wintypes.DWORD),
            ("PageFaultCount", ctypes.wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        ctypes.wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    handle = k32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
    if not ok:
        return 0, 0
    return int(pmc.WorkingSetSize), int(pmc.PeakWorkingSetSize)


def holm_bonferroni(raw_pvals: List[float]) -> List[float]:
    m_tests = len(raw_pvals)
    order = np.argsort(raw_pvals)
    holm_p = np.zeros(m_tests, dtype=np.float64)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        adj = min(1.0, raw_pvals[orig_idx] * (m_tests - rank_idx))
        running_max = max(running_max, adj)
        holm_p[orig_idx] = running_max
    return [float(x) for x in holm_p]


def paired_ci_and_pval(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float, float]:
    """Paired delta = a - b across K=8 cohorts (df=7): (mean_diff, ci_lo, ci_hi, raw_p)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_lo = mean_d - t_crit * se_d
    ci_hi = mean_d + t_crit * se_d
    if se_d <= 1e-15:
        p_val = 0.0 if abs(mean_d) > 1e-12 else 1.0
    else:
        _, p_val = stats.ttest_rel(a, b)
        p_val = float(p_val)
    return mean_d, ci_lo, ci_hi, p_val


# =============================================================================
# 1. Privacy Budget Curve \bar{\rho}(h)
# =============================================================================

DELTA_TARGET = 1e-6
KNOT_H = np.array([1, 7, 30, 90, 365], dtype=float)
KNOT_EPS = np.array([1.00, 1.20, 1.50, 2.25, 4.40], dtype=float)


def eps_to_zcdp(eps: float | np.ndarray, delta: float = DELTA_TARGET) -> float | np.ndarray:
    r"""Exact (\varepsilon, \delta)-DP to \rho-zCDP conversion (Canonne-Kamath-Steinke)."""
    log_inv_d = math.log(1.0 / delta)
    return (np.sqrt(np.asarray(eps) + log_inv_d) - math.sqrt(log_inv_d)) ** 2


KNOT_RHO = eps_to_zcdp(KNOT_EPS, DELTA_TARGET)
BETA_TAIL = float((KNOT_RHO[-1] - KNOT_RHO[-2]) / (KNOT_H[-1] - KNOT_H[-2]))


def rho_bar(h: int | np.ndarray) -> float | np.ndarray:
    """Piecewise-linear target curve on [1, 365] and affine extension h >= 365."""
    h_arr = np.asarray(h, dtype=float)
    out = np.empty_like(h_arr, dtype=float)
    le_mask = h_arr <= 365.0
    if np.any(le_mask):
        out[le_mask] = np.interp(h_arr[le_mask], KNOT_H, KNOT_RHO)
    if np.any(~le_mask):
        out[~le_mask] = KNOT_RHO[-1] + BETA_TAIL * (h_arr[~le_mask] - 365.0)
    return float(out) if np.ndim(h) == 0 else out


# =============================================================================
# 2. Exact Additive Theory: Theorem 3 BLT, Banded-MF, and Tree-U / Tree-2l GLS
# =============================================================================

@dataclass
class LeakyBucketSpec:
    L0: float
    R0: float
    C0: float

    def B(self, h: np.ndarray) -> np.ndarray:
        return np.minimum(h * self.C0, self.L0 + (h - 1.0) * self.R0)


def autocorr_monotone(f: np.ndarray) -> np.ndarray:
    b = len(f)
    a = np.zeros(b + 1, dtype=float)
    for d in range(b):
        a[d] = float(np.dot(f[: b - d], f[d:]))
    return a


def theorem3_unit_privacy(
    f: np.ndarray,
    spec: LeakyBucketSpec,
    H_grid: np.ndarray,
    adjacency: str = "Rep",
) -> Tuple[np.ndarray, float]:
    r"""Exact Theorem 3 Abel sensitivity S_unit(h) = ||C_enc(y'-y)||_2^2 at \sigma_0 = 1."""
    assert np.all(f >= -1e-12) and np.all(np.diff(f) <= 1e-12), "f must be nonnegative non-increasing"
    b = len(f)
    a = autocorr_monotone(f)
    da = np.maximum(0.0, a[:-1] - a[1:])
    m = np.arange(b, dtype=float)

    B_h = spec.B(H_grid)
    base_cap = np.minimum((2.0 * m + 1.0) * spec.C0, spec.L0 + 2.0 * m * spec.R0)
    U_h = np.minimum(B_h[:, None], base_cap[None, :])
    M_h = U_h @ da

    rip_budget = max(0.0, spec.L0 - spec.R0)
    U_rip = np.minimum((2.0 * m + 1.0) * spec.C0, rip_budget)
    M_rip = float(U_rip @ da)
    M_inf = float(base_cap @ da)

    if adjacency == "AR":
        S_h = B_h * M_h + rip_budget * M_rip
        slope = spec.R0 * M_inf
    elif adjacency == "Rep":
        factor = np.where(H_grid == 1, 1.0, 2.0)
        S_h = factor * B_h * M_h + rip_budget * M_rip
        slope = 2.0 * spec.R0 * M_inf
    else:
        raise ValueError(f"Unknown adjacency: {adjacency}")
    return S_h, slope


def banded_mf_filter(b: int, alpha: float) -> np.ndarray:
    """Generating filter (1 - z)^(-alpha) matching BandedToeplitzBaseline in baselines.py."""
    f = np.zeros(b, dtype=float)
    f[0] = 1.0
    for k in range(1, b):
        f[k] = f[k - 1] * (alpha + float(k) - 1.0) / float(k)
    return f


def sqrt_banded_filter(b: int) -> np.ndarray:
    return banded_mf_filter(b, 0.5)


def unbucketed_banded_mf_unit_privacy(
    f: np.ndarray, C0: float, H_grid: np.ndarray
) -> Tuple[np.ndarray, float]:
    r"""Exact perpetual Replacement sensitivity for un-bucketed Banded-MF with daily clip C0."""
    b = len(f)
    f_sum = float(np.sum(f))
    slope = (C0 ** 2) * (f_sum ** 2)
    f_cs = np.cumsum(f)
    S_all = np.zeros(len(H_grid), dtype=float)
    for idx_h, h in enumerate(H_grid.astype(int)):
        if h >= b:
            rise_sq = float(np.sum(f_cs[:-1] ** 2))
            fall_sq = float(np.sum((f_sum - f_cs[:-1]) ** 2))
            plat_sq = (h - b + 1) * (f_sum ** 2)
            S_all[idx_h] = (C0 ** 2) * (rise_sq + plat_sq + fall_sq)
        else:
            vec = np.convolve(f, np.ones(h, dtype=float))
            S_all[idx_h] = (C0 ** 2) * float(np.dot(vec, vec))
    return S_all, slope


@dataclass
class PeriodicTreeGLSModel:
    variant: str
    W_tree: int
    C0: float
    A: np.ndarray
    levels: np.ndarray
    w_levels: np.ndarray
    sqrt_w: np.ndarray
    G_gls: np.ndarray
    cov_base: np.ndarray
    S_unit: np.ndarray
    slope_unit: float


def build_periodic_tree_gls_model(
    W_tree: int, variant: str, C0: float, H_grid: np.ndarray
) -> PeriodicTreeGLSModel:
    """
    Exact periodic dyadic Tree-U vs Tree-2l GLS model aligned to TreeBaseline (baselines.py):
      - Levels l = 0..log2(W_tree), block width 2^l
      - Node observation variance sigma_node^2(l) = beta^2 * w_levels[l]
        where w_levels = 1.0 for Tree-U and 2^l for Tree-2l.
      - Fisher information M_base = A^T diag(1/w_levels) A, GLS cov_base = M_base^{-1},
        GLS decoder G_gls = cov_base @ A^T diag(1/w_levels).
      - Exact perpetual worst-phase Replacement unit sensitivity over t0 in 0..W_tree-1.
    """
    L_lvls = int(round(math.log2(W_tree)))
    assert (1 << L_lvls) == W_tree, "W_tree must be power of 2"
    rows, level_indices, intervals = [], [], []
    for ell in range(L_lvls + 1):
        blk = 1 << ell
        for s in range(0, W_tree, blk):
            row = np.zeros(W_tree, dtype=float)
            row[s : s + blk] = 1.0
            rows.append(row)
            level_indices.append(ell)
            intervals.append((s, s + blk - 1, ell))
    A = np.vstack(rows)
    levels = np.array(level_indices, dtype=np.int32)
    if variant == "Tree-U":
        w_levels = np.ones(len(levels), dtype=float)
    elif variant == "Tree-2l":
        w_levels = (2.0 ** levels).astype(float)
    else:
        raise ValueError(f"Unknown tree variant: {variant}")

    sqrt_w = np.sqrt(w_levels)
    Aw = A.T * (1.0 / w_levels)
    M_base = Aw @ A
    cov_base = np.linalg.inv(M_base)
    G_gls = cov_base @ Aw
    assert np.allclose(G_gls @ A, np.eye(W_tree), atol=1e-9)
    assert np.allclose((G_gls * w_levels) @ G_gls.T, cov_base, atol=1e-9)

    # Full block unit sensitivity = 1^T M_base 1 * C0^2
    epoch_full_sq = (C0 ** 2) * float(np.sum(M_base))
    slope = epoch_full_sq / float(W_tree)

    # Prefix sum of M_base for O(1) slice sums inside boundary epochs
    P = np.zeros((W_tree + 1, W_tree + 1), dtype=float)
    P[1:, 1:] = np.cumsum(np.cumsum(M_base, axis=0), axis=1)

    def block_quad(a: int, b: int) -> float:
        if a > b:
            return 0.0
        return float(P[b + 1, b + 1] - P[a, b + 1] - P[b + 1, a] + P[a, a])

    S_unit = np.zeros(len(H_grid), dtype=float)
    c0_sq = C0 ** 2
    for idx_h, h in enumerate(H_grid.astype(int)):
        best = 0.0
        for t0 in range(W_tree):
            end = t0 + h - 1
            k_first = t0 // W_tree
            k_last = end // W_tree
            if k_first == k_last:
                tot = c0_sq * block_quad(t0, end)
            else:
                middle = max(0, k_last - k_first - 1) * epoch_full_sq
                head = c0_sq * block_quad(t0, W_tree - 1)
                tail = c0_sq * block_quad(0, end - k_last * W_tree)
                tot = head + middle + tail
            if tot > best:
                best = tot
        S_unit[idx_h] = best
    return PeriodicTreeGLSModel(
        variant=variant, W_tree=W_tree, C0=C0, A=A, levels=levels,
        w_levels=w_levels, sqrt_w=sqrt_w, G_gls=G_gls, cov_base=cov_base,
        S_unit=S_unit, slope_unit=slope,
    )


def causal_blt_inverse(f: np.ndarray, n_steps: int) -> np.ndarray:
    e0 = np.zeros(n_steps, dtype=float)
    e0[0] = 1.0
    return lfilter([1.0], f, e0)


def unit_rolling_mse_calendar(
    g: np.ndarray,
    windows: Tuple[int, ...] = (1, 7, 30, 90),
    alpha_wknd: float = 1.0,
) -> Dict[int, float]:
    """Exact steady-state average rolling variance (unit sigma_0 = 1) over 7-day cycle."""
    gamma_cycle = np.array([1.0, 1.0, 1.0, 1.0, 1.0, alpha_wknd, alpha_wknd], dtype=float)
    L = len(g)
    mses: Dict[int, float] = {}
    for w in windows:
        phase_vars = []
        lags = np.arange(w)
        for phi in range(7):
            weights = gamma_cycle[(phi - lags) % 7]
            conv = np.convolve(g, weights)[:L]
            phase_vars.append(float(np.dot(conv, conv)))
        mses[w] = float(np.mean(phase_vars))
    return mses


def calibrate_sigma_for_filter(
    f: np.ndarray,
    spec: LeakyBucketSpec,
    H_grid: np.ndarray,
    rho_budget_grid: np.ndarray,
    beta_budget: float,
    adjacency: str = "Rep",
) -> Tuple[float, np.ndarray, float]:
    S_h, slope = theorem3_unit_privacy(f, spec, H_grid, adjacency=adjacency)
    req_var_finite = float(np.max(S_h / (2.0 * rho_budget_grid)))
    req_var_tail = float(slope / (2.0 * beta_budget))
    sigma_0 = math.sqrt(max(req_var_finite, req_var_tail)) * (1.0 + 1e-12)
    return sigma_0, S_h / (2.0 * sigma_0 * sigma_0), slope / (2.0 * sigma_0 * sigma_0)


def calibrate_sigma_from_unit_curve(
    S_unit: np.ndarray,
    slope_unit: float,
    rho_budget_grid: np.ndarray,
    beta_budget: float,
) -> Tuple[float, np.ndarray, float]:
    req_var_finite = float(np.max(S_unit / (2.0 * rho_budget_grid)))
    req_var_tail = float(slope_unit / (2.0 * beta_budget))
    sig = math.sqrt(max(req_var_finite, req_var_tail)) * (1.0 + 1e-12)
    return sig, S_unit / (2.0 * sig * sig), slope_unit / (2.0 * sig * sig)


def optimize_monotone_blt(
    spec: LeakyBucketSpec,
    b: int,
    rho_budget_grid: np.ndarray,
    beta_budget: float,
    H_grid: np.ndarray,
    alpha_wknd: float = 1.0,
    windows: Tuple[int, ...] = (1, 7, 30, 90),
    T_eval: int = 365,
    adjacency: str = "Rep",
    horizon_weights: Tuple[float, ...] = (0.15, 0.25, 0.30, 0.30),
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """Optimizes monotone non-increasing FIR filter f with multi-start normalized MSE loss."""
    f_delta = np.zeros(b, dtype=float)
    f_delta[0] = 1.0
    sig_d, _, _ = calibrate_sigma_for_filter(f_delta, spec, H_grid, rho_budget_grid, beta_budget, adjacency)
    g_d = causal_blt_inverse(f_delta, T_eval)
    base_mses = unit_rolling_mse_calendar(g_d, windows=windows, alpha_wknd=alpha_wknd)
    norm_weights = {w: hw / ((sig_d ** 2) * base_mses[w]) for w, hw in zip(windows, horizon_weights)}

    def eval_loss(f: np.ndarray) -> float:
        sigma_0, _, _ = calibrate_sigma_for_filter(f, spec, H_grid, rho_budget_grid, beta_budget, adjacency)
        g = causal_blt_inverse(f, T_eval)
        if np.max(np.abs(g)) > 8.0:
            return 1e9
        unit_mses = unit_rolling_mse_calendar(g, windows=windows, alpha_wknd=alpha_wknd)
        return float(sum(norm_weights[w] * (sigma_0 ** 2) * unit_mses[w] for w in windows))

    def unpack_f(x: np.ndarray) -> np.ndarray:
        logits = np.concatenate([[0.0], np.clip(x, -22.0, 22.0)])
        logits -= np.max(logits)
        e = np.exp(logits)
        p = e / np.sum(e)
        return np.cumsum(p[::-1])[::-1]

    def pack_f(f_cand: np.ndarray) -> np.ndarray:
        p = np.empty(b, dtype=float)
        p[:-1] = np.maximum(1e-7, f_cand[:-1] - f_cand[1:])
        p[-1] = max(1e-7, f_cand[-1])
        p /= np.sum(p)
        return np.log(p[1:] / p[0])

    k = np.arange(b, dtype=float)
    candidates = [
        np.where(k == 0, 1.0, 1e-6),
        np.exp(-k / 2.5) * np.maximum(0.0, 1.0 - k / b),
        ((1.0 + k / 3.0) ** -0.55) * 0.5 * (1.0 + np.cos(math.pi * k / b)),
        np.exp(-k / 10.0) * np.maximum(0.0, 1.0 - k / b),
    ]

    best_f = f_delta.copy()
    best_loss = eval_loss(best_f)

    for f0 in candidates:
        f0_norm = f0 / f0[0]
        res = minimize(
            lambda x: eval_loss(unpack_f(x)),
            pack_f(f0_norm),
            method="L-BFGS-B",
            options={"maxiter": 140, "ftol": 1e-10, "gtol": 1e-7},
        )
        f_cand = unpack_f(res.x)
        loss_cand = eval_loss(f_cand)
        if loss_cand < best_loss:
            best_loss = loss_cand
            best_f = f_cand

    sigma_0, rho_h, tail_slope = calibrate_sigma_for_filter(
        best_f, spec, H_grid, rho_budget_grid, beta_budget, adjacency=adjacency
    )
    return best_f, sigma_0, rho_h, tail_slope


# =============================================================================
# 3. Theorem 4(4) & Theorem 5 (l_{u,a} <= 2) Segment Encoders & 3-Way Convex Opt
# =============================================================================

def build_sqrt_encoder(n: int) -> Tuple[np.ndarray, np.ndarray]:
    col = sqrt_banded_filter(n)
    C = np.zeros((n, n), dtype=float)
    for j in range(n):
        C[j:, j] = col[: n - j]
    return C, C.copy()


def build_dyadic_tree_encoder(n: int, causal_honaker: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    if n <= 0:
        return np.zeros((0, 0)), np.zeros((0, 0))
    L = max(1, math.ceil(math.log2(max(n, 2))))
    rows, starts, ends = [], [], []
    for ell in range(L):
        blk = 1 << ell
        for start in range(0, n, blk):
            end = min(n - 1, start + blk - 1)
            row = np.zeros(n, dtype=float)
            row[start : end + 1] = 1.0
            rows.append(row)
            starts.append(start)
            ends.append(end)
    C = np.vstack(rows)
    ends_arr = np.array(ends, dtype=int)

    L_mat = np.zeros((n, C.shape[0]), dtype=float)
    T = np.tril(np.ones((n, n), dtype=float))
    for r in range(n):
        avail = ends_arr <= r
        C_sub = C[avail, : r + 1]
        gram = C_sub.T @ C_sub
        w_sub = np.linalg.solve(gram, np.ones(r + 1, dtype=float))
        L_mat[r, avail] = C_sub @ w_sub
    assert np.allclose(L_mat @ C, T, atol=1e-9)
    return C, L_mat


def enumerate_segment_sensitivity_exact(W: int, C_seg: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Exact Theorem 4(4) enumeration: (AR_empty, AR_mono, SameInit, Rep, SignedPair)."""
    n = C_seg.shape[1]
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    traces, diffs = [], []
    for p in range(n + 1):
        d = np.zeros(n, dtype=np.uint8)
        d[p:] = 1
        u = np.zeros(n, dtype=float)
        if p < n:
            u[p] = 1.0
        traces.append((0, d))
        diffs.append(u)
    for q in range(n + 1):
        for p in range(q, n + 1):
            d = np.ones(n, dtype=np.uint8)
            d[q:p] = 0
            u = np.zeros(n, dtype=float)
            if q < p:
                if q < n:
                    u[q] = -1.0
                if p < n:
                    u[p] = 1.0
            traces.append((1, d))
            diffs.append(u)

    V_trace = np.vstack(diffs)
    CV_tr = V_trace @ C_seg.T
    sq_tr = np.sum(CV_tr * CV_tr, axis=1)

    vecs_s = [np.zeros(n, dtype=float)]
    for p in range(n):
        v = np.zeros(n, dtype=float)
        v[p] = 1.0
        vecs_s.append(v)
        vecs_s.append(-v)
    for q in range(n):
        for p in range(q + 1, n):
            v = np.zeros(n, dtype=float)
            v[q] = -1.0
            v[p] = 1.0
            vecs_s.append(v)
    V_s = np.vstack(vecs_s)
    CV_s = V_s @ C_seg.T
    sq_s = np.sum(CV_s * CV_s, axis=1)
    delta_ar_empty_sq = float(np.max(sq_s))

    M_tr = len(traces)
    d_prev = np.array([tr[0] for tr in traces], dtype=np.uint8)
    lo = np.zeros(M_tr, dtype=np.uint64)
    hi = np.zeros(M_tr, dtype=np.uint64)
    for i, (_, d) in enumerate(traces):
        lo_val, hi_val = np.uint64(0), np.uint64(0)
        for bit in range(min(64, n)):
            if d[bit]:
                lo_val |= (np.uint64(1) << np.uint64(bit))
        for bit in range(64, n):
            if d[bit]:
                hi_val |= (np.uint64(1) << np.uint64(bit - 64))
        lo[i], hi[i] = lo_val, hi_val

    delta_ar_mono_sq = 0.0
    delta_same_init_sq = 0.0
    blk = 512
    for i0 in range(0, M_tr, blk):
        i1 = min(M_tr, i0 + blk)
        dp_i = d_prev[i0:i1, None]
        lo_i = lo[i0:i1, None]
        hi_i = hi[i0:i1, None]
        dot_blk = CV_tr[i0:i1] @ CV_tr.T
        diff_sq = sq_tr[i0:i1, None] + sq_tr[None, :] - 2.0 * dot_blk
        mono_mask = (d_prev[None, :] >= dp_i) & ((lo[None, :] & lo_i) == lo_i) & ((hi[None, :] & hi_i) == hi_i)
        same_mask = d_prev[None, :] == dp_i
        val_m = float(np.max(diff_sq[mono_mask]))
        val_s = float(np.max(diff_sq[same_mask]))
        if val_m > delta_ar_mono_sq:
            delta_ar_mono_sq = val_m
        if val_s > delta_same_init_sq:
            delta_same_init_sq = val_s

    dot_mat = CV_s @ CV_s.T
    delta_rep_sq = float(np.max(sq_s[:, None] + sq_s[None, :] - 2.0 * dot_mat))

    CV_signed = np.vstack([CV_s, -CV_s])
    sq_sg = np.sum(CV_signed * CV_signed, axis=1)
    dot_sg = CV_signed @ CV_signed.T
    delta_signed_pair_sq = float(np.max(sq_sg[:, None] + sq_sg[None, :] - 2.0 * dot_sg))
    return delta_ar_empty_sq, delta_ar_mono_sq, delta_same_init_sq, delta_rep_sq, delta_signed_pair_sq


def compute_epoch_touch_counts(
    W: int,
    max_H: int,
    ar_empty_sq: float = 1.0,
    same_init_sq: float = 1.0,
    rep_sq: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h_vals = np.arange(1, max_H + 1)
    K_anc = np.zeros(max_H, dtype=float)
    S_seg_total = np.zeros(max_H, dtype=float)
    for t0 in range(W):
        e_anc_min = t0 // W
        e_anc_max = (t0 + h_vals - 1) // W
        K_anc = np.maximum(K_anc, (e_anc_max - e_anc_min + 1).astype(float))
        if W > 1:
            t_end = t0 + h_vals - 1
            e_last_I = t_end // W
            init_term = same_init_sq if t0 <= W - 2 else 0.0
            total_t0 = init_term + e_last_I * rep_sq + ar_empty_sq
            n_seg_h1 = 2.0 if t0 <= W - 2 else 1.0
            total_t0 = np.where(h_vals == 1, n_seg_h1 * ar_empty_sq, total_t0)
            S_seg_total = np.maximum(S_seg_total, total_t0)
    K_daily = h_vals + W - 1.0
    return K_anc, S_seg_total, K_daily


def compute_periodic_touch_counts(W: int, S: int, max_H: int) -> np.ndarray:
    h_vals = np.arange(1, max_H + 1)
    return np.ceil((h_vals + W - 1.0) / float(S))


def compute_swap_budgeted_topk_sensitivity_sq(
    W: int,
    C_seg: np.ndarray,
    B_cat: int,
    delta_ar_empty_sq: float,
    delta_signed_pair_sq: float,
    per_cat_cap: int = 2,
) -> float:
    """Exact Theorem 5 / RT-6 Replacement sensitivity bound enforcing l_{u,a} <= 2."""
    n = C_seg.shape[1]
    if n == 0:
        return 0.0
    col_norm = math.sqrt(float(np.max(np.sum(C_seg * C_seg, axis=0))))
    delta_ar = math.sqrt(delta_ar_empty_sq)

    def max_norm_single_cat(b1: int, b2: int) -> float:
        assert 0 <= b1 <= per_cat_cap and 0 <= b2 <= per_cat_cap
        if b1 == 0 and b2 == 0:
            return 0.0
        if b1 <= 1 and b2 <= 1:
            return (b1 + b2) * col_norm
        if (b1 == 2 and b2 == 0) or (b1 == 0 and b2 == 2):
            return delta_ar
        if b1 + b2 == 3:
            return min(math.sqrt(delta_signed_pair_sq), delta_ar + col_norm)
        return math.sqrt(delta_signed_pair_sq)

    dp = np.zeros((B_cat + 1, B_cat + 1), dtype=float)
    for u1 in range(B_cat + 1):
        for u2 in range(B_cat + 1):
            best = 0.0
            for b1 in range(min(per_cat_cap, u1) + 1):
                for b2 in range(min(per_cat_cap, u2) + 1):
                    if b1 == 0 and b2 == 0:
                        continue
                    val = dp[u1 - b1, u2 - b2] + max_norm_single_cat(b1, b2) ** 2
                    if val > best:
                        best = val
            dp[u1, u2] = best
    return float(dp[B_cat, B_cat])


@dataclass
class ChannelUnitModel:
    name: str
    K_h: np.ndarray
    slope_coeff: float
    var_coeff: float


def _solve_preconditioned_convex(
    K_mat: np.ndarray,
    s_vec: np.ndarray,
    obj_weights: np.ndarray,
    b_ub: np.ndarray,
) -> Tuple[np.ndarray, float]:
    m = len(s_vec)
    A_ub = np.vstack([K_mat, s_vec[None, :]])
    A_rel = A_ub / b_ub[:, None]
    col_scales = np.max(A_rel, axis=0)
    A_norm = A_rel / col_scales[None, :]
    b_norm = np.ones(A_norm.shape[0], dtype=float)
    c_y = 0.5 * obj_weights * col_scales

    starts = []
    y_eq = np.full(m, 1.0 / m)
    y_eq /= float(np.max(A_norm @ y_eq))
    starts.append(y_eq * 0.98)

    y_cs_s = np.sqrt(c_y) / np.maximum(1e-12, np.sqrt(A_norm[-1, :] + 1e-9))
    y_cs_s /= float(np.max(A_norm @ y_cs_s))
    starts.append(y_cs_s * 0.98)

    y_cs_h1 = np.sqrt(c_y) / np.maximum(1e-12, np.sqrt(A_norm[0, :] + 1e-9))
    y_cs_h1 /= float(np.max(A_norm @ y_cs_h1))
    starts.append(y_cs_h1 * 0.98)

    best_y = starts[0]
    best_obj = min(float(np.sum(c_y / ys)) for ys in starts)
    for ys in starts:
        if float(np.sum(c_y / ys)) <= best_obj + 1e-15:
            best_y = ys
    obj_scale = best_obj

    def obj_grad(y: np.ndarray) -> Tuple[float, np.ndarray]:
        y_s = np.maximum(y, 1e-9)
        return float(np.sum(c_y / y_s)) / obj_scale, (-c_y / (y_s * y_s)) / obj_scale

    cons = {"type": "ineq", "fun": lambda y: b_norm - A_norm @ y, "jac": lambda y: -A_norm}
    bounds = [(1e-5, 2.0)] * m

    for y0 in starts:
        res = minimize(
            obj_grad, y0, jac=True, method="SLSQP", bounds=bounds, constraints=cons,
            options={"maxiter": 600, "ftol": 1e-12},
        )
        y_cand = np.maximum(res.x, 1e-9)
        max_lhs = float(np.max(A_norm @ y_cand))
        if max_lhs > 0:
            y_cand /= (max_lhs * (1.0 + 1e-11))
        obj_c = float(np.sum(c_y / y_cand))
        if obj_c < best_obj:
            best_obj = obj_c
            best_y = y_cand

    x_opt = best_y / col_scales
    max_ratio = float(np.max((A_ub @ x_opt) / b_ub))
    assert 0.98 <= max_ratio <= 1.0 + 1e-9, f"Unexpected max_ratio={max_ratio}"
    return x_opt, max_ratio


def calibrate_channels_convex(
    channels: List[ChannelUnitModel],
    H_grid: np.ndarray,
    rho_budget_grid: np.ndarray,
    beta_budget: float,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    K_mat = np.column_stack([ch.K_h for ch in channels])
    s_vec = np.array([ch.slope_coeff for ch in channels])
    v_vec = np.array([ch.var_coeff for ch in channels])
    b_ub = np.concatenate([rho_budget_grid, [beta_budget]])
    x_opt, max_ratio = _solve_preconditioned_convex(K_mat, s_vec, v_vec, b_ub)
    sigmas = 1.0 / np.sqrt(2.0 * x_opt)
    return sigmas, K_mat @ x_opt, float(np.dot(s_vec, x_opt)), max_ratio


def solve_3way_joint_budget_split(
    conv_ch: ChannelUnitModel,
    dist_chs: List[ChannelUnitModel],
    topk_chs: List[ChannelUnitModel],
    rho_total: np.ndarray,
    beta_total: float,
) -> Dict[str, Any]:
    """
    3-Way Joint Convex Optimization across {Conversations, Distinct Services, Top-k Categories}
    normalizing each family's objective by its 1/3 standalone reference MSE so
    MaxUtil -> 100% with zero bottleneck slack wasted.
    """
    b_third = np.concatenate([rho_total / 3.0, [beta_total / 3.0]])
    x_c3, _ = _solve_preconditioned_convex(
        conv_ch.K_h[:, None], np.array([conv_ch.slope_coeff]), np.array([conv_ch.var_coeff]), b_third
    )
    K_d = np.column_stack([c.K_h for c in dist_chs])
    s_d = np.array([c.slope_coeff for c in dist_chs])
    v_d = np.array([c.var_coeff for c in dist_chs])
    x_d3, _ = _solve_preconditioned_convex(K_d, s_d, v_d, b_third)

    K_t = np.column_stack([c.K_h for c in topk_chs])
    s_t = np.array([c.slope_coeff for c in topk_chs])
    v_t = np.array([c.var_coeff for c in topk_chs])
    x_t3, _ = _solve_preconditioned_convex(K_t, s_t, v_t, b_third)

    ref_mse_c = float(conv_ch.var_coeff / (2.0 * x_c3[0]))
    ref_mse_d = float(np.sum(v_d / (2.0 * x_d3)))
    ref_mse_t = float(np.sum(v_t / (2.0 * x_t3)))

    all_chs = [conv_ch] + dist_chs + topk_chs
    K_all = np.column_stack([c.K_h for c in all_chs])
    s_all = np.array([c.slope_coeff for c in all_chs])
    w_all = np.concatenate([
        [conv_ch.var_coeff / ref_mse_c],
        v_d / ref_mse_d,
        v_t / ref_mse_t,
    ])
    b_full = np.concatenate([rho_total, [beta_total]])
    x_opt, max_ratio = _solve_preconditioned_convex(K_all, s_all, w_all, b_full)

    nd = len(dist_chs)
    xc = x_opt[0]
    xd = x_opt[1 : 1 + nd]
    xt = x_opt[1 + nd :]

    rho_c = conv_ch.K_h * xc
    rho_d = K_d @ xd
    rho_t = K_t @ xt
    sl_c = float(conv_ch.slope_coeff * xc)
    sl_d = float(np.dot(s_d, xd))
    sl_t = float(np.dot(s_t, xt))

    res_rho = np.maximum(0.0, rho_total - (rho_c + rho_d + rho_t))
    res_sl = max(0.0, beta_total - (sl_c + sl_d + sl_t))

    return {
        "Add": (rho_c + res_rho / 3.0, sl_c + res_sl / 3.0, rho_c, sl_c),
        "Dist": (rho_d + res_rho / 3.0, sl_d + res_sl / 3.0, rho_d, sl_d),
        "Topk": (rho_t + res_rho / 3.0, sl_t + res_sl / 3.0, rho_t, sl_t),
        "max_joint_ratio": max_ratio,
    }


# =============================================================================
# 4. Zero-OOM Sparse Event-Driven Engines & Dense Reference Validators
# =============================================================================

def simulate_sparse_leaky_bucket_cohorts(
    day_offsets: np.ndarray,
    ev_u: np.ndarray,
    ev_cnt: np.ndarray,
    cohort_of_u: np.ndarray,
    n_users: int,
    spec: LeakyBucketSpec,
    gamma_t: np.ndarray,
    T_total: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact O(active_user_days) lazy leaky bucket across n_users (~900k+ users) and K_COHORTS.
    Wait-free for idle ticks: decays bucket by R0 * (t - last_day[u]) lazily on active days.
    Returns (y_norm_cohort [8, T], y_phys_cohort [8, T], raw_cohort [8, T]).
    """
    bucket = np.zeros(n_users, dtype=np.float64)
    last_day = np.full(n_users, -1, dtype=np.int32)
    y_norm_coh = np.zeros((K_COHORTS, T_total), dtype=np.float64)
    y_phys_coh = np.zeros((K_COHORTS, T_total), dtype=np.float64)
    raw_coh = np.zeros((K_COHORTS, T_total), dtype=np.float64)

    C0, L0, R0 = spec.C0, spec.L0, spec.R0
    for t in range(T_total):
        s_idx = int(day_offsets[t])
        e_idx = int(day_offsets[t + 1])
        if s_idx == e_idx:
            continue
        u_t = ev_u[s_idx:e_idx]
        c_t = ev_cnt[s_idx:e_idx].astype(np.float64)
        k_t = cohort_of_u[u_t]
        g = float(gamma_t[t])

        ld = last_day[u_t]
        dt = np.where(ld < 0, 0, t - ld)
        b_pre = np.maximum(0.0, bucket[u_t] - R0 * dt)
        y_norm = np.minimum(c_t / g, np.minimum(C0, L0 - b_pre))
        bucket[u_t] = b_pre + y_norm
        last_day[u_t] = t

        raw_coh[:, t] = np.bincount(k_t, weights=c_t, minlength=K_COHORTS)
        yn_sums = np.bincount(k_t, weights=y_norm, minlength=K_COHORTS)
        y_norm_coh[:, t] = yn_sums
        y_phys_coh[:, t] = g * yn_sums

    return y_norm_coh, y_phys_coh, raw_coh


def compute_sparse_sweep_distinct_cohorts(
    pair_u: np.ndarray,
    pair_item: np.ndarray,
    pair_day: np.ndarray,
    cohort_of_u: np.ndarray,
    n_items: int,
    windows: Tuple[int, ...],
    T_total: int,
) -> Dict[int, np.ndarray]:
    """
    Exact sweep-line interval difference array for distinct (user, item) rolling counts.
    Input MUST be deduplicated and sorted by (pair_u, pair_item, pair_day).
    Returns dict W -> shape (K_COHORTS, T_total, n_items).
    """
    n_rows = len(pair_u)
    same_next = np.empty(n_rows, dtype=bool)
    if n_rows > 1:
        same_next[:-1] = (pair_u[:-1] == pair_u[1:]) & (pair_item[:-1] == pair_item[1:])
        same_next[-1] = False
    elif n_rows == 1:
        same_next[0] = False

    next_d = np.empty(n_rows, dtype=np.int32)
    if n_rows > 1:
        next_d[:-1] = pair_day[1:] - 1
    if n_rows >= 1:
        next_d[-1] = T_total - 1

    k_arr = cohort_of_u[pair_u]
    out: Dict[int, np.ndarray] = {}
    for W in windows:
        diff = np.zeros((K_COHORTS, T_total + 1, n_items), dtype=np.int64)
        if n_rows > 0:
            end_d = np.minimum(T_total - 1, pair_day + (W - 1))
            end_d = np.where(same_next, np.minimum(end_d, next_d), end_d)
            valid = end_d >= pair_day
            np.add.at(diff, (k_arr[valid], pair_day[valid], pair_item[valid]), 1)
            np.add.at(diff, (k_arr[valid], end_d[valid] + 1, pair_item[valid]), -1)
        out[W] = np.cumsum(diff, axis=1)[:, :T_total, :].astype(np.float64)
    return out


def compute_sparse_topk_cohorts(
    cat_u: np.ndarray,
    cat_day: np.ndarray,
    cat_id: np.ndarray,
    cat_cnt: np.ndarray,
    cohort_of_u: np.ndarray,
    n_users: int,
    windows: Tuple[int, ...] = (7, 30, 90),
    B_list: Tuple[int, ...] = (2, 4, 6),
    per_cat_cap: int = 2,
    T_total: int = TOTAL_DAYS,
    n_cats: int = N_CATS,
) -> Tuple[Dict[int, np.ndarray], Dict[Tuple[int, int], np.ndarray], Dict[str, Any]]:
    """
    Exact bit-for-bit sparse event-driven Top-k & Swap-Budgeted (l_{u,a} <= 2) engine:
      1. Separates 1-category lifetime users (mathematically guaranteed <= 2 flips per epoch,
         hence zero cap deviation for all B >= 2 and l_{u,a} <= 2) and handles them via O(N) sweep-line.
      2. Processes multi-category users (>= 2 distinct categories across 511d) per user in
         O(events_per_user) critical days (entry d, expiry d+W, and first intermediate anchor
         before next active timestamp), exactly matching simulate_swap_budgeted_topk_stream.
    """
    n_rows = len(cat_u)
    user_has_cat_bits = np.zeros(n_users, dtype=np.uint32)
    np.bitwise_or.at(user_has_cat_bits, cat_u, (np.uint32(1) << cat_id.astype(np.uint32)))
    # Multi-category mask: (x & (x - 1)) != 0 iff popcount(x) >= 2
    is_multi_user = (user_has_cat_bits & (np.maximum(np.uint32(1), user_has_cat_bits) - np.uint32(1))) != 0
    is_row_multi = is_multi_user[cat_u]

    # 1. Single-category users via exact sweep-line (must be sorted by (u, cat_id, day))
    s_mask = ~is_row_multi
    su, sc, sd = cat_u[s_mask], cat_id[s_mask], cat_day[s_mask]
    s_order = np.lexsort((sd, sc, su))
    single_wins = compute_sparse_sweep_distinct_cohorts(
        su[s_order], sc[s_order], sd[s_order], cohort_of_u, n_cats, windows, T_total
    )

    # 2. Multi-category users sorted by (u, day, cat_id)
    mu = cat_u[is_row_multi]
    md = cat_day[is_row_multi]
    mc = cat_id[is_row_multi]
    mv = cat_cnt[is_row_multi]
    m_order = np.lexsort((mc, md, mu))
    mu_s = mu[m_order]
    md_s = md[m_order]
    mc_s = mc[m_order]
    mv_s = mv[m_order]

    # Find contiguous user slices
    if len(mu_s) > 0:
        u_breaks = np.flatnonzero(np.diff(mu_s) != 0) + 1
        u_starts = np.concatenate([[0], u_breaks])
        u_ends = np.concatenate([u_breaks, [len(mu_s)]])
        unique_mu = mu_s[u_starts]
    else:
        u_starts = np.zeros(0, dtype=np.int64)
        u_ends = np.zeros(0, dtype=np.int64)
        unique_mu = np.zeros(0, dtype=np.int64)

    # Convert sorted multi-cat records to native Python lists once for inner-loop speed
    md_l = md_s.tolist()
    mc_l = mc_s.tolist()
    mv_l = mv_s.tolist()
    coh_l = cohort_of_u.tolist()
    u_starts_l = u_starts.tolist()
    u_ends_l = u_ends.tolist()
    unique_mu_l = unique_mu.tolist()

    topk_true: Dict[int, np.ndarray] = {}
    topk_cap: Dict[Tuple[int, int], np.ndarray] = {}
    cap_stats: Dict[int, Dict[int, int]] = {}
    n_B = len(B_list)
    rng_B = range(n_B)
    B_tup = tuple(B_list)
    rng_A = range(n_cats)

    for W in windows:
        diff_true = np.zeros((K_COHORTS, T_total + 1, n_cats), dtype=np.int32)
        diff_caps = [np.zeros((K_COHORTS, T_total + 1, n_cats), dtype=np.int32) for _ in B_list]
        dt_l = diff_true.tolist() if False else None  # keep numpy views for slice assignment

        for u_idx in range(len(unique_mu_l)):
            uid = unique_mu_l[u_idx]
            k_coh = coh_l[uid]
            s_pos = u_starts_l[u_idx]
            e_pos = u_ends_l[u_idx]

            # Build event map keyed by day: additions at d, subtractions at d + W
            # Track only u_cats (categories touched by user u across 511d; mathematically identical)
            changes: Dict[int, List[Tuple[int, int]]] = {}
            u_cats_set = set()
            for p in range(s_pos, e_pos):
                d_val = md_l[p]
                c_val = mc_l[p]
                v_val = mv_l[p]
                u_cats_set.add(c_val)
                changes.setdefault(d_val, []).append((c_val, v_val))
                exp_d = d_val + W
                if exp_d < T_total:
                    changes.setdefault(exp_d, []).append((c_val, -v_val))

            u_cats = sorted(u_cats_set)
            crit_days = sorted(changes.keys())
            win_cnt = [0] * n_cats
            tgt = [False] * n_cats
            prev_tgt = [False] * n_cats
            cur_list = [[False] * n_cats for _ in rng_B]
            prev_cur_list = [[False] * n_cats for _ in rng_B]
            rem_list = [B for B in B_tup]
            flips_list = [[0] * n_cats for _ in rng_B]

            # Process epoch anchors and critical change days cleanly
            prev_t = -1
            for t_ev in crit_days:
                # Handle any intermediate anchor days (t_anc in (prev_t, t_ev) with t_anc % W == W - 1)
                if prev_t >= 0:
                    first_anc = prev_t + ((W - 1 - (prev_t % W)) % W)
                    if first_anc == prev_t:
                        first_anc += W
                    if first_anc < t_ev:
                        for bi in rng_B:
                            cur = cur_list[bi]
                            pcur = prev_cur_list[bi]
                            dc = diff_caps[bi]
                            for a in u_cats:
                                nv = tgt[a]
                                ov = pcur[a]
                                if nv != ov:
                                    dc[k_coh, first_anc, a] += (1 if nv else -1)
                                    cur[a] = nv
                                    pcur[a] = nv
                            rem_list[bi] = B_tup[bi]
                            cf = flips_list[bi]
                            for a in u_cats:
                                cf[a] = 0

                # Update window counts with day t_ev arrivals/expiries
                for c_val, delta_v in changes[t_ev]:
                    win_cnt[c_val] += delta_v

                # Compute exact top-k tgt: (-win_cnt[a], a)[:3] for win_cnt[a] > 0
                active_c = [(-win_cnt[a], a) for a in u_cats if win_cnt[a] > 0]
                active_c.sort()
                tgt = [False] * n_cats
                tgt_sz = min(TOPK_K, len(active_c))
                for idx_k in range(tgt_sz):
                    tgt[active_c[idx_k][1]] = True

                for a in u_cats:
                    nv = tgt[a]
                    ov = prev_tgt[a]
                    if nv != ov:
                        diff_true[k_coh, t_ev, a] += (1 if nv else -1)
                        prev_tgt[a] = nv

                is_anchor = (t_ev % W) == (W - 1)
                for bi in rng_B:
                    cur = cur_list[bi]
                    pcur = prev_cur_list[bi]
                    dc = diff_caps[bi]
                    if is_anchor:
                        for a in u_cats:
                            nv = tgt[a]
                            cur[a] = nv
                            if nv != pcur[a]:
                                dc[k_coh, t_ev, a] += (1 if nv else -1)
                                pcur[a] = nv
                        rem_list[bi] = B_tup[bi]
                        cf = flips_list[bi]
                        for a in u_cats:
                            cf[a] = 0
                    else:
                        rem = rem_list[bi]
                        cf = flips_list[bi]
                        cur_sz = 0
                        for a in u_cats:
                            if cur[a]:
                                cur_sz += 1

                        # Pass 1: free-slot additions
                        while cur_sz < tgt_sz and rem >= 1:
                            best_a = -1
                            best_sc = -1e18
                            for a in u_cats:
                                if tgt[a] and (not cur[a]) and cf[a] < per_cat_cap:
                                    sc = win_cnt[a] - a * 1e-5
                                    if sc > best_sc:
                                        best_sc = sc
                                        best_a = a
                            if best_a < 0:
                                break
                            cur[best_a] = True
                            cf[best_a] += 1
                            rem -= 1
                            cur_sz += 1

                        # Pass 2: excess-slot removals
                        while cur_sz > tgt_sz and rem >= 1:
                            bad_a = -1
                            bad_sc = 1e18
                            for a in u_cats:
                                if cur[a] and (not tgt[a]) and cf[a] < per_cat_cap:
                                    sc = win_cnt[a] + a * 1e-5
                                    if sc < bad_sc:
                                        bad_sc = sc
                                        bad_a = a
                            if bad_a < 0:
                                break
                            cur[bad_a] = False
                            cf[bad_a] += 1
                            rem -= 1
                            cur_sz -= 1

                        # Pass 3: 1-for-1 category swaps
                        for _ in range(TOPK_K):
                            if rem < 2:
                                break
                            best_a = -1
                            best_sc = -1e18
                            bad_a = -1
                            bad_sc = 1e18
                            for a in u_cats:
                                if tgt[a] and (not cur[a]) and cf[a] < per_cat_cap:
                                    sc = win_cnt[a] - a * 1e-5
                                    if sc > best_sc:
                                        best_sc = sc
                                        best_a = a
                                elif cur[a] and (not tgt[a]) and cf[a] < per_cat_cap:
                                    sc = win_cnt[a] + a * 1e-5
                                    if sc < bad_sc:
                                        bad_sc = sc
                                        bad_a = a
                            if best_a < 0 or bad_a < 0:
                                break
                            cur[bad_a] = False
                            cur[best_a] = True
                            cf[bad_a] += 1
                            cf[best_a] += 1
                            rem -= 2

                        rem_list[bi] = rem
                        for a in u_cats:
                            nv = cur[a]
                            if nv != pcur[a]:
                                dc[k_coh, t_ev, a] += (1 if nv else -1)
                                pcur[a] = nv
                prev_t = t_ev

            # After final critical event of user u, handle trailing anchor if prev_t < T_total - 1
            if prev_t >= 0:
                first_anc = prev_t + ((W - 1 - (prev_t % W)) % W)
                if first_anc == prev_t:
                    first_anc += W
                if first_anc < T_total:
                    for bi in rng_B:
                        pcur = prev_cur_list[bi]
                        dc = diff_caps[bi]
                        for a in u_cats:
                            nv = tgt[a]
                            if nv != pcur[a]:
                                dc[k_coh, first_anc, a] += (1 if nv else -1)
                                pcur[a] = nv

        H_multi_true = np.cumsum(diff_true, axis=1)[:, :T_total, :].astype(np.float64)
        topk_true[W] = single_wins[W] + H_multi_true
        cap_stats[W] = {}
        for bi, B_val in enumerate(B_list):
            H_mcap = np.cumsum(diff_caps[bi], axis=1)[:, :T_total, :].astype(np.float64)
            H_full_cap = single_wins[W] + H_mcap
            topk_cap[(W, B_val)] = H_full_cap

    return topk_true, topk_cap, {
        "n_total_active_users": int(np.sum(user_has_cat_bits > 0)),
        "n_multi_cat_users": int(len(unique_mu_l)),
        "n_single_cat_users": int(np.sum(user_has_cat_bits > 0) - len(unique_mu_l)),
    }


def dense_calendar_leaky_bucket(x_mat: np.ndarray, spec: LeakyBucketSpec, alpha_wknd: float) -> np.ndarray:
    T, N = x_mat.shape
    gamma = np.array([alpha_wknd if (t % 7 >= 5) else 1.0 for t in range(T)], dtype=float)
    bucket = np.zeros(N, dtype=float)
    y_norm_sum = np.zeros(T, dtype=float)
    for t in range(T):
        b_pre = np.maximum(0.0, bucket - spec.R0)
        y_norm = np.minimum(x_mat[t] / gamma[t], np.minimum(spec.C0, spec.L0 - b_pre))
        bucket = b_pre + y_norm
        y_norm_sum[t] = float(np.sum(y_norm))
    return y_norm_sum


def dense_swap_budgeted_topk_reference(
    cat_mat: np.ndarray, W: int, B_cat: int, per_cat_cap: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Stage 2.5 dense reference implementation for unit self-testing."""
    T, N, A = cat_mat.shape
    cs = np.zeros((T + 1, N, A), dtype=np.int32)
    np.cumsum(cat_mat, axis=0, out=cs[1:])
    H_true = np.zeros((T, A), dtype=float)
    user_ind = np.zeros((T, N, A), dtype=bool)
    user_win = np.zeros((T, N, A), dtype=np.int32)

    row_arange = np.arange(N)[:, None]
    tie_vec = np.arange(A, dtype=float)[None, :] * 1e-6
    for t in range(T):
        lo = max(0, t + 1 - W)
        win = cs[t + 1] - cs[lo]
        user_win[t] = win
        score = win.astype(float) - tie_vec
        top_idx = np.argpartition(-score, TOPK_K - 1, axis=1)[:, :TOPK_K]
        mask = np.zeros((N, A), dtype=bool)
        mask[row_arange, top_idx] = True
        mask &= (win > 0)
        user_ind[t] = mask
        H_true[t] = np.sum(mask, axis=0, dtype=float)

    H_capped = np.zeros((T, A), dtype=float)
    cur = np.zeros((N, A), dtype=bool)
    rem = np.full(N, B_cat, dtype=np.int32)
    cat_flips = np.zeros((N, A), dtype=np.int8)
    tie_vec2 = np.arange(A, dtype=float)[None, :] * 1e-5
    for t in range(T):
        r = t % W
        if r == W - 1:
            cur = user_ind[t].copy()
            H_capped[t] = np.sum(cur, axis=0, dtype=float)
            rem[:] = B_cat
            cat_flips[:] = 0
            continue
        tgt = user_ind[t]
        w_t = user_win[t]
        for _ in range(TOPK_K):
            need_add = tgt & (~cur) & (cat_flips < per_cat_cap)
            elig = (np.sum(cur, axis=1) < np.sum(tgt, axis=1)) & (rem >= 1) & np.any(need_add, axis=1)
            if not np.any(elig):
                break
            idxs = np.flatnonzero(elig)
            best_a = np.argmax(np.where(need_add[idxs], w_t[idxs].astype(float) - tie_vec2 + 1e6, -1e9), axis=1)
            cur[idxs, best_a] = True
            cat_flips[idxs, best_a] += 1
            rem[idxs] -= 1
        for _ in range(TOPK_K):
            need_rem = cur & (~tgt) & (cat_flips < per_cat_cap)
            elig = (np.sum(cur, axis=1) > np.sum(tgt, axis=1)) & (rem >= 1) & np.any(need_rem, axis=1)
            if not np.any(elig):
                break
            idxs = np.flatnonzero(elig)
            bad_a = np.argmin(np.where(need_rem[idxs], w_t[idxs].astype(float) + tie_vec2, 1e9), axis=1)
            cur[idxs, bad_a] = False
            cat_flips[idxs, bad_a] += 1
            rem[idxs] -= 1
        for _ in range(TOPK_K):
            need_add = tgt & (~cur) & (cat_flips < per_cat_cap)
            need_rem = cur & (~tgt) & (cat_flips < per_cat_cap)
            elig = (rem >= 2) & np.any(need_add, axis=1) & np.any(need_rem, axis=1)
            if not np.any(elig):
                break
            idxs = np.flatnonzero(elig)
            best_a = np.argmax(np.where(need_add[idxs], w_t[idxs].astype(float) - tie_vec2 + 1e6, -1e9), axis=1)
            bad_a = np.argmin(np.where(need_rem[idxs], w_t[idxs].astype(float) + tie_vec2, 1e9), axis=1)
            cur[idxs, bad_a] = False
            cur[idxs, best_a] = True
            cat_flips[idxs, bad_a] += 1
            cat_flips[idxs, best_a] += 1
            rem[idxs] -= 2
        H_capped[t] = np.sum(cur, axis=0, dtype=float)
    return H_true, H_capped


# =============================================================================
# 5. CRN Execution Engines & Adversarial Stress Audit
# =============================================================================

def apply_blt_crn_trials(
    y_norm_sum: np.ndarray,
    gamma: np.ndarray,
    f: np.ndarray,
    sigma_0: float,
    z_crn: np.ndarray,
) -> np.ndarray:
    T = len(y_norm_sum)
    enc = np.convolve(y_norm_sum, f)[:T]
    z_norm = enc[None, :] + sigma_0 * z_crn
    y_hat_norm = lfilter([1.0], f, z_norm, axis=1)
    return y_hat_norm * gamma[None, :]


def apply_tree_gls_crn_trials(
    rc_series: np.ndarray,
    model: PeriodicTreeGLSModel,
    beta_tree: float,
    z_tree_crn: np.ndarray,  # (n_trials, n_blocks, M_nodes) N(0, 1)
) -> np.ndarray:
    """Exact periodic Tree-U / Tree-2l GLS reconstruction across n_trials CRN draws."""
    T = len(rc_series)
    W_tree = model.W_tree
    n_trials = z_tree_crn.shape[0]
    n_blocks = math.ceil(T / W_tree)
    hat_series = np.zeros((n_trials, T), dtype=np.float64)
    scale_nodes = beta_tree * model.sqrt_w  # (M_nodes,)

    for b_idx in range(n_blocks):
        s = b_idx * W_tree
        e = min(T, s + W_tree)
        blk_len = e - s
        x_blk = np.zeros(W_tree, dtype=np.float64)
        x_blk[:blk_len] = rc_series[s:e]
        enc_blk = model.A @ x_blk  # (M_nodes,)
        y_blk = enc_blk[None, :] + z_tree_crn[:, b_idx, :] * scale_nodes[None, :]
        x_hat_blk = y_blk @ model.G_gls.T  # (n_trials, W_tree)
        hat_series[:, s:e] = x_hat_blk[:, :blk_len]
    return hat_series


def rolling_window_sums_batch(series_batch: np.ndarray, windows: Tuple[int, ...] = (1, 7, 30, 90)) -> Dict[int, np.ndarray]:
    T = series_batch.shape[-1]
    pad_shape = series_batch.shape[:-1] + (1,)
    cs = np.concatenate([np.zeros(pad_shape, dtype=np.float64), np.cumsum(series_batch, axis=-1)], axis=-1)
    idx_hi = np.arange(1, T + 1)
    return {w: cs[..., idx_hi] - cs[..., np.maximum(0, idx_hi - w)] for w in windows}


def run_aee_crn_trials(
    true_mat: np.ndarray,
    W: int,
    C_seg: np.ndarray,
    L_seg: np.ndarray,
    sigma_anc: float,
    sigma_seg: float,
    z_anc_crn: np.ndarray,
    z_seg_crn: np.ndarray,
) -> np.ndarray:
    T, K = true_mat.shape
    n_trials = z_anc_crn.shape[0]
    n_seg = W - 1
    out = np.zeros((n_trials, T, K), dtype=np.float64)
    last_anchor_noisy = true_mat[0][None, :] + sigma_anc * z_anc_crn[:, 0, :]
    out[:, 0, :] = last_anchor_noisy

    for e_idx, e_start in enumerate(range(0, T, W)):
        t_anc = e_start + W - 1
        if n_seg > 0 and e_start > 0:
            diffs = np.zeros((n_seg, K), dtype=np.float64)
            valid_len = min(n_seg, T - e_start)
            diffs[0] = true_mat[e_start] - true_mat[e_start - 1]
            if valid_len > 1:
                diffs[1:valid_len] = true_mat[e_start + 1 : e_start + valid_len] - true_mat[e_start : e_start + valid_len - 1]
            z_seg = (C_seg @ diffs)[None, :, :] + sigma_seg * z_seg_crn[:, e_idx, :, :]
            prefix_hat = np.einsum("rn,tnk->trk", L_seg, z_seg)
            out[:, e_start : e_start + valid_len, :] = last_anchor_noisy[:, None, :] + prefix_hat[:, :valid_len, :]
        elif e_start == 0:
            limit = min(W - 1, T)
            out[:, 1:limit, :] = true_mat[1:limit][None, :, :] + sigma_anc * z_anc_crn[:, 1:limit, :]

        if t_anc < T:
            anchor_noisy = true_mat[t_anc][None, :] + sigma_anc * z_anc_crn[:, t_anc, :]
            out[:, t_anc, :] = anchor_noisy
            last_anchor_noisy = anchor_noisy
    return out


def run_periodic_snapshot_crn_trials(
    true_mat: np.ndarray,
    S: int,
    sigma: float,
    z_crn: np.ndarray,
    phase: int,
) -> np.ndarray:
    T, K = true_mat.shape
    n_trials = z_crn.shape[0]
    out = np.zeros((n_trials, T, K), dtype=np.float64)
    cur = true_mat[0][None, :] + sigma * z_crn[:, 0, :]
    for t in range(T):
        if (t % S) == (phase % S):
            cur = true_mat[t][None, :] + sigma * z_crn[:, t, :]
        out[:, t, :] = cur
    return out


def run_adversarial_state_machine_audit(
    add_spec: LeakyBucketSpec,
    f_blt: np.ndarray,
    sigma_blt: float,
    alpha_wknd: float,
    aee_params: Dict[int, Tuple[np.ndarray, float, float]],
    topk_params: Dict[int, Tuple[np.ndarray, float, float, int]],
    rho_add_limit: np.ndarray,
    rho_dist_limit: np.ndarray,
    rho_topk_limit: np.ndarray,
) -> Dict[str, float]:
    T_sim = 525
    test_hs = [1, 2, 7, 14, 30, 60, 90, 180, 365]
    max_add_ratio, max_dist_ratio, max_topk_ratio = 0.0, 0.0, 0.0
    violations = 0
    gamma = np.array([alpha_wknd if (t % 7 >= 5) else 1.0 for t in range(T_sim)], dtype=float)

    for h in test_hs:
        for t0 in [91, 95, 96]:
            for pre_fill in [0.0, add_spec.L0 * gamma[t0 - 1]]:
                X0 = np.zeros((T_sim, 1), dtype=float)
                X1 = np.zeros((T_sim, 1), dtype=float)
                if pre_fill > 0:
                    X0[t0 - 1, 0] = pre_fill
                    X1[t0 - 1, 0] = pre_fill
                X0[t0 + h : t0 + h + 15, 0] = 2.0 * add_spec.C0 * gamma[t0 + h : t0 + h + 15]
                X1[t0 + h : t0 + h + 15, 0] = 2.0 * add_spec.C0 * gamma[t0 + h : t0 + h + 15]
                X0[t0 : t0 + h, 0] = 2.0 * add_spec.C0 * gamma[t0 : t0 + h]
                X1[t0 + h - 1, 0] = 2.0 * add_spec.C0 * gamma[t0 + h - 1]
                empty_mask = (np.arange(T_sim)[:, None] >= t0) & (np.arange(T_sim)[:, None] < t0 + h)
                X_emp = np.where(empty_mask, 0.0, X0)
                for pA, pB in [(X0, X1), (X0, X_emp)]:
                    y0 = dense_calendar_leaky_bucket(pA, add_spec, alpha_wknd)
                    y1 = dense_calendar_leaky_bucket(pB, add_spec, alpha_wknd)
                    diff_enc = np.convolve(y0 - y1, f_blt)
                    rho_emp = float(np.sum(diff_enc ** 2) / (2.0 * sigma_blt ** 2))
                    ratio = rho_emp / float(rho_add_limit[h - 1])
                    max_add_ratio = max(max_add_ratio, ratio)
                    if ratio > 1.0 + 1e-12:
                        violations += 1

    for h in test_hs:
        rho_dist_emp_sum = 0.0
        for W, (C_seg, s_anc, s_seg) in aee_params.items():
            best_w = 0.0
            for t0 in [91, 91 + W - 2, 91 + W - 1]:
                A0 = np.zeros((T_sim, 1), dtype=int)
                A1 = np.zeros((T_sim, 1), dtype=int)
                for a_ref in (A0, A1):
                    a_ref[max(0, t0 - 1), 0] = 1
                    if t0 + h < T_sim:
                        a_ref[t0 + h, 0] = 1
                A1[t0 : t0 + h : 2, 0] = 1
                cs0 = np.concatenate([[0], np.cumsum(A0[:, 0])])
                cs1 = np.concatenate([[0], np.cumsum(A1[:, 0])])
                idx_hi = np.arange(1, T_sim + 1)
                idx_lo = np.maximum(0, idx_hi - W)
                g0 = (cs0[idx_hi] - cs0[idx_lo] > 0).astype(float)
                g1 = (cs1[idx_hi] - cs1[idx_lo] > 0).astype(float)
                rho_1svc = 0.0
                for e_start in range(0, T_sim, W):
                    t_anc = e_start + W - 1
                    if t_anc < T_sim:
                        rho_1svc += ((g1[t_anc] - g0[t_anc]) ** 2) / (2.0 * s_anc ** 2)
                    if e_start > 0 and W > 1:
                        vlen = min(W - 1, T_sim - e_start)
                        d0, d1 = np.zeros(W - 1), np.zeros(W - 1)
                        d0[0] = g0[e_start] - g0[e_start - 1]
                        d1[0] = g1[e_start] - g1[e_start - 1]
                        if vlen > 1:
                            d0[1:vlen] = g0[e_start + 1 : e_start + vlen] - g0[e_start : e_start + vlen - 1]
                            d1[1:vlen] = g1[e_start + 1 : e_start + vlen] - g1[e_start : e_start + vlen - 1]
                        rho_1svc += float(np.sum((C_seg @ (d1 - d0)) ** 2) / (2.0 * s_seg ** 2))
                best_w = max(best_w, M_SERVICES * rho_1svc)
            rho_dist_emp_sum += best_w
        ratio_d = rho_dist_emp_sum / float(rho_dist_limit[h - 1])
        max_dist_ratio = max(max_dist_ratio, ratio_d)
        if ratio_d > 1.0 + 1e-12:
            violations += 1

    for h in test_hs:
        rho_topk_emp_sum = 0.0
        for W, (C_seg, s_anc, s_seg, B_cat) in topk_params.items():
            best_w = 0.0
            for t0 in [91, 91 + W - 1]:
                cm0 = np.zeros((T_sim, 1, N_CATS), dtype=np.int16)
                cm1 = np.zeros((T_sim, 1, N_CATS), dtype=np.int16)
                # Inject daily adversarial bursts switching categories in [t0, t0 + h)
                cm0[max(0, t0 - 1), 0, :3] = 50
                cm1[max(0, t0 - 1), 0, :3] = 50
                if t0 + h < T_sim:
                    cm0[t0 + h, 0, :3] = 50
                    cm1[t0 + h, 0, :3] = 50
                cm0[t0 : t0 + h, 0, :3] = 50
                for t in range(t0, min(T_sim, t0 + h)):
                    base_c = 3 + (((t - t0) * 3) % 12)
                    cm1[t, 0, base_c : base_c + 3] = 1000
                _, h0 = dense_swap_budgeted_topk_reference(cm0, W, B_cat, per_cat_cap=2)
                _, h1 = dense_swap_budgeted_topk_reference(cm1, W, B_cat, per_cat_cap=2)
                rho_w = 0.0
                for e_start in range(0, T_sim, W):
                    t_anc = e_start + W - 1
                    if t_anc < T_sim:
                        rho_w += float(np.sum((h1[t_anc] - h0[t_anc]) ** 2) / (2.0 * s_anc ** 2))
                    if e_start > 0 and W > 1:
                        vlen = min(W - 1, T_sim - e_start)
                        d0, d1 = np.zeros((W - 1, N_CATS)), np.zeros((W - 1, N_CATS))
                        d0[0] = h0[e_start] - h0[e_start - 1]
                        d1[0] = h1[e_start] - h1[e_start - 1]
                        if vlen > 1:
                            d0[1:vlen] = h0[e_start + 1 : e_start + vlen] - h0[e_start : e_start + vlen - 1]
                            d1[1:vlen] = h1[e_start + 1 : e_start + vlen] - h1[e_start : e_start + vlen - 1]
                        rho_w += float(np.sum((C_seg @ (d1 - d0)) ** 2) / (2.0 * s_seg ** 2))
                best_w = max(best_w, rho_w)
            rho_topk_emp_sum += best_w
        ratio_t = rho_topk_emp_sum / float(rho_topk_limit[h - 1])
        max_topk_ratio = max(max_topk_ratio, ratio_t)
        if ratio_t > 1.0 + 1e-12:
            violations += 1

    return {
        "max_emp_to_budget_ratio_add": max_add_ratio,
        "max_emp_to_budget_ratio_dist": max_dist_ratio,
        "max_emp_to_budget_ratio_topk": max_topk_ratio,
        "empirical_violations": float(violations),
    }


# =============================================================================
# 6. Metrics
# =============================================================================

def eval_additive_metrics(
    est_daily: np.ndarray,      # (n_trials, T)
    clip_daily: np.ndarray,     # (T,)
    raw_daily: np.ndarray,      # (T,)
    eval_slice: slice,
    windows: Tuple[int, ...] = (1, 7, 30, 90),
) -> Dict[int, Tuple[float, float, float]]:
    """Returns w -> (total_rmse, noise_rmse, clip_bias_pct)."""
    raw_wins = rolling_window_sums_batch(raw_daily[None, :], windows)
    clip_wins = rolling_window_sums_batch(clip_daily[None, :], windows)
    est_wins = rolling_window_sums_batch(est_daily, windows)
    out = {}
    for w in windows:
        tr = raw_wins[w][0, eval_slice]
        cl = clip_wins[w][0, eval_slice]
        es = est_wins[w][:, eval_slice]
        tot_rmse = float(np.sqrt(np.mean((es - tr[None, :]) ** 2)))
        noise_rmse = float(np.sqrt(np.mean((es - cl[None, :]) ** 2)))
        bias_pct = float((np.sum(tr) - np.sum(cl)) / max(1e-12, np.sum(tr)) * 100.0)
        out[w] = (tot_rmse, noise_rmse, bias_pct)
    return out


def eval_distinct_metrics(
    pred: np.ndarray,         # (n_trials, T, M)
    truth: np.ndarray,        # (T, M)
    eval_slice: slice,
    sunday_rel_mask: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Returns (all_rmse, all_active_mape, sun_rmse, sun_active_mape) on eval_slice."""
    p_ev = pred[:, eval_slice, :]
    y_ev = truth[eval_slice, :]
    all_rmse = float(np.sqrt(np.mean((p_ev - y_ev[None, :, :]) ** 2)))
    act_mask = y_ev >= 10.0
    if np.any(act_mask):
        all_act_mape = float(np.mean(np.abs(p_ev[:, act_mask] - y_ev[act_mask][None, :]) / y_ev[act_mask][None, :]) * 100.0)
    else:
        all_act_mape = 0.0

    p_sun = p_ev[:, sunday_rel_mask, :]
    y_sun = y_ev[sunday_rel_mask, :]
    sun_rmse = float(np.sqrt(np.mean((p_sun - y_sun[None, :, :]) ** 2)))
    sun_act_mask = y_sun >= 10.0
    if np.any(sun_act_mask):
        sun_act_mape = float(np.mean(np.abs(p_sun[:, sun_act_mask] - y_sun[sun_act_mask][None, :]) / y_sun[sun_act_mask][None, :]) * 100.0)
    else:
        sun_act_mape = 0.0
    return all_rmse, all_act_mape, sun_rmse, sun_act_mape


def eval_topk_metrics(
    pred: np.ndarray,        # (n_trials, T, A)
    truth: np.ndarray,       # (T, A)
    cap_truth: np.ndarray,   # (T, A)
    eval_slice: slice,
) -> Tuple[float, float, float, float, float]:
    """Returns (tot_rmse, noise_rmse, wmape_pct, active_mape_pct, recall_pct)."""
    p_ev = pred[:, eval_slice, :]
    y_ev = truth[eval_slice, :]
    c_ev = cap_truth[eval_slice, :]

    tot_rmse = float(np.sqrt(np.mean((p_ev - y_ev[None, :, :]) ** 2)))
    noise_rmse = float(np.sqrt(np.mean((p_ev - c_ev[None, :, :]) ** 2)))
    denom = np.maximum(1.0, np.sum(y_ev, axis=-1))[None, :]
    l1_err = np.sum(np.abs(p_ev - y_ev[None, :, :]), axis=-1)
    wmape = float(np.mean(l1_err / denom) * 100.0)

    act_mask = y_ev >= 10.0
    if np.any(act_mask):
        act_mape = float(np.mean(np.abs(p_ev[:, act_mask] - y_ev[act_mask][None, :]) / y_ev[act_mask][None, :]) * 100.0)
    else:
        act_mape = 0.0

    # Break ties in truth by smaller category index cleanly, matching TOPK_K selection
    tie = np.arange(N_CATS, dtype=float) * 1e-6
    true_top = np.argsort(-(y_ev - tie[None, :]), axis=-1)[:, :TOPK_K]
    pred_top = np.argsort(-(p_ev - tie[None, None, :]), axis=-1)[:, :, :TOPK_K]
    matches = np.any(pred_top[:, :, :, None] == true_top[None, :, None, :], axis=-1)
    recall = float(np.mean(np.sum(matches, axis=-1) / float(TOPK_K)) * 100.0)
    return tot_rmse, noise_rmse, wmape, act_mape, recall


# =============================================================================
# 7. Main End-to-End Real WildChat-4.8M Execution
# =============================================================================

def main() -> None:
    t0_all = time.perf_counter()
    tracemalloc.start()
    rss_start = get_process_rss_bytes()

    print("=" * 112)
    print("REAL WILDCHAT-4.8M END-TO-END BENCHMARK (511d = 91d Real Warmup + 420d Canonical Eval)")
    print("=" * 112)

    # -------------------------------------------------------------------------
    # Step 1: Fail-Closed Real Data Load & Pre-Window Ingestion
    # -------------------------------------------------------------------------
    t_load0 = time.perf_counter()
    raw_bytes, source_mode = load_or_fetch_4cols_parquet(
        REPO_ROOT / ".cache" / "wildchat_all_shards_4cols.parquet",
        download_from_hf=False,
        allow_git_fallback=True,
    )
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    assert len(raw_bytes) > 0, "Empty WildChat parquet bytes"
    assert file_sha256 == EXPECTED_LEGACY_4COLS_FILE_SHA256, f"SHA-256 mismatch: {file_sha256}"

    df = pd.read_parquet(io.BytesIO(raw_bytes))
    del raw_bytes
    assert len(df) == 3199860, f"Unexpected full row count: {len(df)}"

    ts = pd.to_datetime(df["timestamp"], utc=True)
    cal_idx = (ts.dt.date - DATASET_ORIGIN).apply(lambda td: td.days).to_numpy(dtype=np.int32)
    keep_mask = (cal_idx >= EXT_START_IDX) & (cal_idx <= WIN_END_IDX)

    df_ext = pd.DataFrame({
        "hashed_ip": df.loc[keep_mask, "hashed_ip"].astype(str).to_numpy(),
        "rel_ext": (cal_idx[keep_mask] - EXT_START_IDX).astype(np.int32),
        "utc_quad": (ts.loc[keep_mask].dt.hour // 6).to_numpy(dtype=np.int8),
        "model": df.loc[keep_mask, "model"].astype(str),
    })
    del df, ts, cal_idx, keep_mask

    m_lower = df_ext["model"].str.lower()
    svc_idx = np.select(
        [
            m_lower.str.contains("4o-mini", regex=False),
            m_lower.str.contains("4o", regex=False),
            m_lower.str.contains("3.5", regex=False),
            m_lower.str.contains("gpt-4", regex=False),
        ],
        [1, 0, 2, 3],
        default=4,
    ).astype(np.int8)
    cat_idx = (svc_idx * 4 + df_ext["utc_quad"].to_numpy(dtype=np.int8)).astype(np.int8)
    df_ext["svc_idx"] = svc_idx
    df_ext["cat_idx"] = cat_idx
    df_ext = df_ext.drop(columns=["model", "utc_quad"])

    ext_load_s = time.perf_counter() - t_load0
    assert date(2023, 8, 21).weekday() == 0 and WIN_START_DATE.weekday() == 0

    # Assign deterministic uid & exact K=8 rank % 8 cohorts sorted by 420d count descending
    ev_mask = df_ext["rel_ext"].to_numpy() >= WARMUP_DAYS
    ev_users, ev_user_counts = np.unique(df_ext.loc[ev_mask, "hashed_ip"].to_numpy(), return_counts=True)
    ev_order = np.lexsort((ev_users, -ev_user_counts))
    ev_users_sorted = ev_users[ev_order]
    ev_counts_sorted = ev_user_counts[ev_order]

    wu_users_all, wu_counts_all = np.unique(df_ext.loc[~ev_mask, "hashed_ip"].to_numpy(), return_counts=True)
    wu_only_mask = ~np.isin(wu_users_all, ev_users_sorted)
    wu_only_users = wu_users_all[wu_only_mask]
    wu_only_counts = wu_counts_all[wu_only_mask]
    wu_order = np.lexsort((wu_only_users, -wu_only_counts))
    wu_only_sorted = wu_only_users[wu_order]

    all_users_arr = np.concatenate([ev_users_sorted, wu_only_sorted])
    n_users_total = len(all_users_arr)
    n_users_eval = len(ev_users_sorted)
    uid_lookup = pd.Series(np.arange(n_users_total, dtype=np.int32), index=all_users_arr)
    u_arr = uid_lookup.loc[df_ext["hashed_ip"]].to_numpy(dtype=np.int32)
    del uid_lookup, all_users_arr

    cohort_of_u = np.empty(n_users_total, dtype=np.int8)
    cohort_of_u[:n_users_eval] = np.arange(n_users_eval, dtype=np.int8) % K_COHORTS
    cohort_of_u[n_users_eval:] = np.arange(n_users_total - n_users_eval, dtype=np.int8) % K_COHORTS

    rel_ext_arr = df_ext["rel_ext"].to_numpy(dtype=np.int32)
    svc_arr = df_ext["svc_idx"].to_numpy(dtype=np.int8)
    cat_arr = df_ext["cat_idx"].to_numpy(dtype=np.int8)
    n_convs_eval = int(np.sum(ev_mask))
    n_convs_warmup = int(np.sum(~ev_mask))
    del df_ext

    # Group sparse (rel_ext, uid) daily counts
    day_u_df = pd.DataFrame({"d": rel_ext_arr, "u": u_arr})
    day_u_grp = day_u_df.groupby(["d", "u"], sort=True).size().reset_index(name="cnt")
    ev_day_arr = day_u_grp["d"].to_numpy(dtype=np.int32)
    ev_u_arr = day_u_grp["u"].to_numpy(dtype=np.int32)
    ev_cnt_arr = day_u_grp["cnt"].to_numpy(dtype=np.int32)
    day_offsets = np.searchsorted(ev_day_arr, np.arange(TOTAL_DAYS + 1, dtype=np.int32))
    del day_u_df, day_u_grp

    # Real WildChat Data Profile (strictly 420d window + warmup verification)
    is_wknd_ev_row = (ev_day_arr >= WARMUP_DAYS) & ((ev_day_arr % 7) >= 5)
    is_wkdy_ev_row = (ev_day_arr >= WARMUP_DAYS) & ((ev_day_arr % 7) < 5)
    daily_totals = np.bincount(ev_day_arr, weights=ev_cnt_arr, minlength=TOTAL_DAYS)
    daily_eval_totals = daily_totals[EVAL_SLICE]
    wkdy_days = np.array([(d % 7) < 5 for d in range(WARMUP_DAYS, TOTAL_DAYS)])
    agg_wkdy_mean = float(np.mean(daily_eval_totals[wkdy_days]))
    agg_wknd_mean = float(np.mean(daily_eval_totals[~wkdy_days]))
    agg_wknd_ratio = agg_wknd_mean / agg_wkdy_mean

    u_day_wkdy_mean = float(np.mean(ev_cnt_arr[is_wkdy_ev_row]))
    u_day_wknd_mean = float(np.mean(ev_cnt_arr[is_wknd_ev_row]))
    u_day_wknd_ratio = u_day_wknd_mean / u_day_wkdy_mean
    ALPHA_WKND_REAL = min(1.0, round(u_day_wknd_ratio, 4)) if u_day_wknd_ratio < 0.995 else 1.0

    # Unique categories per eval-window user
    eval_cat_df = pd.DataFrame({"u": u_arr[ev_mask], "c": cat_arr[ev_mask]}).drop_duplicates()
    cats_per_u = eval_cat_df.groupby("u").size().to_numpy()
    pct_1cat = float(np.mean(cats_per_u == 1) * 100.0)
    pct_ge2cat = float(np.mean(cats_per_u >= 2) * 100.0)
    pct_gt3cat = float(np.mean(cats_per_u > 3) * 100.0)
    del eval_cat_df, cats_per_u

    q_vals = np.quantile(ev_counts_sorted, [0.50, 0.90, 0.99])
    outage_d59 = int(daily_eval_totals[59])  # 2024-01-18
    outage_d60 = int(daily_eval_totals[60])  # 2024-01-19
    gpt4o_mask_ev = ev_mask & (svc_arr == 0)
    gpt4o_first_day = int(np.min(rel_ext_arr[gpt4o_mask_ev]) - WARMUP_DAYS) if np.any(gpt4o_mask_ev) else -1

    print(f"\n[Step 1: Real WildChat-4.8M Profile] Loaded in {ext_load_s:.2f}s | Source={source_mode}")
    print(f"  File SHA-256         : {file_sha256}")
    print(f"  420d Canonical Window: 2023-11-20 (Mon) .. 2025-01-12 (Sun) | Convs={n_convs_eval:,} | Unique hashed_ip={n_users_eval:,}")
    print(f"  91d Pre-Window Warmup: 2023-08-21 (Mon) .. 2023-11-19 (Sun) | Convs={n_convs_warmup:,} | Warmup-only users={len(wu_only_sorted):,}")
    print(f"  420d Convs/User      : p50={q_vals[0]:.0f}, p90={q_vals[1]:.0f}, p99={q_vals[2]:.0f}, max={ev_counts_sorted[0]:,} | "
          f"==1 conv: {np.mean(ev_counts_sorted == 1)*100:.2f}%, >=2 convs: {np.mean(ev_counts_sorted >= 2)*100:.2f}%")
    print(f"  420d Cats/User (|A|=20): ==1 cat: {pct_1cat:.2f}% | >=2 cats: {pct_ge2cat:.2f}% | >3 cats: {pct_gt3cat:.2f}%")
    print(f"  Weekday vs Weekend   : Agg Daily Ratio = {agg_wknd_ratio:.4f} ({agg_wknd_mean:,.1f} / {agg_wkdy_mean:,.1f}) | "
          f"Active Per-User Daily Intensity Ratio = {u_day_wknd_ratio:.4f} ({u_day_wknd_mean:.3f} / {u_day_wkdy_mean:.3f}) -> alpha_wknd={ALPHA_WKND_REAL:.4f}")
    print(f"  Real Events Verified : 2024-01-18..19 outage counts = ({outage_d59:,}, {outage_d60:,}) | "
          f"gpt-4o first rel_day = {gpt4o_first_day} ({WIN_START_DATE + timedelta(days=gpt4o_first_day)}, {np.sum(gpt4o_mask_ev):,} convs)")

    # -------------------------------------------------------------------------
    # Step 2: Bit-for-Bit Unit Self-Test on 200 Real Multi+Single Cat Users
    # -------------------------------------------------------------------------
    cat_day_df = pd.DataFrame({"u": u_arr, "d": rel_ext_arr, "c": cat_arr})
    cat_day_grp = cat_day_df.groupby(["u", "d", "c"], sort=True).size().reset_index(name="cnt")
    cu_all = cat_day_grp["u"].to_numpy(dtype=np.int32)
    cd_all = cat_day_grp["d"].to_numpy(dtype=np.int32)
    cc_all = cat_day_grp["c"].to_numpy(dtype=np.int32)
    cv_all = cat_day_grp["cnt"].to_numpy(dtype=np.int32)
    del cat_day_df, cat_day_grp

    # Test top 150 heaviest eval users + 50 single-cat users bit-for-bit against dense simulator
    u_cat_counts = np.bincount(cu_all, minlength=n_users_total)
    test_uids = np.concatenate([
        np.arange(0, 150, dtype=np.int32),
        np.arange(max(150, n_users_eval - 50), n_users_eval, dtype=np.int32),
    ])
    t_row_mask = np.isin(cu_all, test_uids)
    t_uid_map = np.full(n_users_total, -1, dtype=np.int32)
    t_uid_map[test_uids] = np.arange(len(test_uids), dtype=np.int32)

    test_cat_dense = np.zeros((TOTAL_DAYS, len(test_uids), N_CATS), dtype=np.int32)
    np.add.at(test_cat_dense, (cd_all[t_row_mask], t_uid_map[cu_all[t_row_mask]], cc_all[t_row_mask]), cv_all[t_row_mask])
    test_req_dense = np.sum(test_cat_dense, axis=2, dtype=np.float64)

    t_spec_lb = LeakyBucketSpec(L0=100.0, R0=4.0, C0=50.0)
    t_gamma = np.array([0.85 if (t % 7 >= 5) else 1.0 for t in range(TOTAL_DAYS)], dtype=float)
    dense_lb = dense_calendar_leaky_bucket(test_req_dense, t_spec_lb, 0.85)
    t_ev_mask = np.isin(ev_u_arr, test_uids)
    t_du, t_dc = t_uid_map[ev_u_arr[t_ev_mask]], ev_cnt_arr[t_ev_mask]
    t_dd = ev_day_arr[t_ev_mask]
    t_offs = np.searchsorted(t_dd, np.arange(TOTAL_DAYS + 1, dtype=np.int32))
    sparse_lb_c, _, _ = simulate_sparse_leaky_bucket_cohorts(
        t_offs, t_du, t_dc, np.zeros(len(test_uids), dtype=np.int8), len(test_uids), t_spec_lb, t_gamma, TOTAL_DAYS
    )
    lb_diff = float(np.max(np.abs(dense_lb - np.sum(sparse_lb_c, axis=0))))
    assert lb_diff < 1e-12, f"Sparse Leaky Bucket mismatch: {lb_diff}"

    sp_tk_t, sp_tk_c, _ = compute_sparse_topk_cohorts(
        t_uid_map[cu_all[t_row_mask]], cd_all[t_row_mask], cc_all[t_row_mask], cv_all[t_row_mask],
        np.zeros(len(test_uids), dtype=np.int8), len(test_uids), (7, 30, 90), (2, 4, 6), 2, TOTAL_DAYS
    )
    for W_t in (7, 30, 90):
        for B_t in (2, 4, 6):
            d_ht, d_hc = dense_swap_budgeted_topk_reference(test_cat_dense, W_t, B_t, per_cat_cap=2)
            assert np.array_equal(d_ht, np.sum(sp_tk_t[W_t], axis=0)), f"Topk true mismatch W={W_t}"
            assert np.array_equal(d_hc, np.sum(sp_tk_c[(W_t, B_t)], axis=0)), f"Topk cap mismatch W={W_t}, B={B_t}"
    print(f"\n[Step 2: Self-Test PASS] Sparse vs Dense on {len(test_uids)} heavy+single users: LB diff={lb_diff:.2e}, Topk True/Cap(B=2,4,6, l<=2) exact 0.0 diff across W in {{7,30,90}}.")
    del test_cat_dense, test_req_dense, t_uid_map

    # -------------------------------------------------------------------------
    # Step 2B: Full 895k Sparse Distinct & Top-k Aggregation + Timing/Memory
    # -------------------------------------------------------------------------
    t_svc0 = time.perf_counter()
    svc_df = pd.DataFrame({"u": u_arr, "s": svc_arr, "d": rel_ext_arr}).drop_duplicates().sort_values(["u", "s", "d"])
    svc_cohorts = compute_sparse_sweep_distinct_cohorts(
        svc_df["u"].to_numpy(dtype=np.int32),
        svc_df["s"].to_numpy(dtype=np.int32),
        svc_df["d"].to_numpy(dtype=np.int32),
        cohort_of_u,
        M_SERVICES,
        (7, 30, 90),
        TOTAL_DAYS,
    )
    t_svc_s = time.perf_counter() - t_svc0
    del svc_df

    t_tk0 = time.perf_counter()
    topk_true_coh, topk_cap_coh, tk_meta = compute_sparse_topk_cohorts(
        cu_all, cd_all, cc_all, cv_all, cohort_of_u, n_users_total, (7, 30, 90), (2, 4, 6), 2, TOTAL_DAYS
    )
    t_tk_s = time.perf_counter() - t_tk0
    del cu_all, cd_all, cc_all, cv_all, u_arr, svc_arr, cat_arr, rel_ext_arr, ev_mask

    svc_K1 = {W: np.sum(svc_cohorts[W], axis=0) for W in (7, 30, 90)}
    topk_true_K1 = {W: np.sum(topk_true_coh[W], axis=0) for W in (7, 30, 90)}
    topk_cap_K1 = {(W, B): np.sum(topk_cap_coh[(W, B)], axis=0) for W in (7, 30, 90) for B in (2, 4, 6)}

    # Also measure single-pass leaky bucket streaming overhead on 895k users
    gamma_real = np.array([ALPHA_WKND_REAL if (t % 7 >= 5) else 1.0 for t in range(TOTAL_DAYS)], dtype=float)
    t_lb0 = time.perf_counter()
    raw_K8_tmp, clip_K8_50 = np.zeros((K_COHORTS, TOTAL_DAYS)), np.zeros((K_COHORTS, TOTAL_DAYS))
    clip_K8_100 = np.zeros((K_COHORTS, TOTAL_DAYS))
    for t in range(TOTAL_DAYS):
        s_i, e_i = int(day_offsets[t]), int(day_offsets[t + 1])
        if s_i == e_i:
            continue
        k_t = cohort_of_u[ev_u_arr[s_i:e_i]]
        c_t = ev_cnt_arr[s_i:e_i].astype(np.float64)
        raw_K8_tmp[:, t] = np.bincount(k_t, weights=c_t, minlength=K_COHORTS)
        clip_K8_50[:, t] = np.bincount(k_t, weights=np.minimum(c_t, 50.0), minlength=K_COHORTS)
        clip_K8_100[:, t] = np.bincount(k_t, weights=np.minimum(c_t, 100.0), minlength=K_COHORTS)
    raw_K1 = np.sum(raw_K8_tmp, axis=0)
    clip_K1_50 = np.sum(clip_K8_50, axis=0)
    clip_K1_100 = np.sum(clip_K8_100, axis=0)
    t_lb_bench0 = time.perf_counter()
    _, _, _ = simulate_sparse_leaky_bucket_cohorts(
        day_offsets, ev_u_arr, ev_cnt_arr, cohort_of_u, n_users_total,
        LeakyBucketSpec(L0=100.0, R0=4.0, C0=100.0), gamma_real, TOTAL_DAYS,
    )
    t_lb_s = time.perf_counter() - t_lb_bench0

    _, tm_peak = tracemalloc.get_traced_memory()
    rss_ing, peak_rss_ing = get_process_rss_bytes()
    print(f"  Sparse Engine Timing ({n_users_total:,} total users | {tk_meta['n_multi_cat_users']:,} multi-cat users):")
    print(f"    LeakyBucket 511d pass={t_lb_s:.3f}s | SweepLine Distinct(7/30/90)={t_svc_s:.3f}s | "
          f"Swap-AEE-Topk(B=2,4,6, W=7/30/90)={t_tk_s:.2f}s | PyPeak={tm_peak/1e6:.1f} MB | RSS={rss_ing/1e6:.1f} MB (PeakRSS={peak_rss_ing/1e6:.1f} MB)")

    # Report truncation bias of Swap-Budgeted l_{u,a} <= 2 on real WildChat!
    print("\n  [Real WildChat Top-k Swap-Budget Truncation Bias (vs Uncapped k=3 Truth, eval 420d K=1)]:")
    for W in (7, 30, 90):
        tr_w = topk_true_K1[W][EVAL_SLICE]
        line = []
        for B in (2, 4, 6):
            cp_w = topk_cap_K1[(W, B)][EVAL_SLICE]
            rel_bias = float(np.sqrt(np.mean((cp_w - tr_w) ** 2)))
            pct_bias = float((np.sum(tr_w) - np.sum(cp_w)) / np.sum(tr_w) * 100.0)
            line.append(f"B={B}: RMSE={rel_bias:.2f} (mass {pct_bias:+.2f}%)")
        print(f"    W={W:2d}d | " + " | ".join(line))

    # -------------------------------------------------------------------------
    # Step 3: Exact Privacy Calibration, Fixed Baselines, Sparsity Sweep & 3-Way Opt
    # -------------------------------------------------------------------------
    H_FULL = 995
    H_HYBRID = 455
    H_grid_full = np.arange(1, H_FULL + 1, dtype=float)
    H_grid_hyb = np.arange(1, H_HYBRID + 1, dtype=float)
    rho_total_full = rho_bar(H_grid_full)
    rho_total_hyb = rho_bar(H_grid_hyb)

    seg_info: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, float, float, float, float, float, float]] = {}
    for W in (7, 30, 90):
        n = W - 1
        C_sq, L_sq = build_sqrt_encoder(n)
        ar_e_sq, ar_m_sq, si_sq, rep_sq, sp_sq = enumerate_segment_sensitivity_exact(W, C_sq)
        dec_sq = float(np.mean(np.sum(L_sq * L_sq, axis=1)) * n / W)
        seg_info[("Sqrt", W)] = (C_sq, L_sq, ar_e_sq, ar_m_sq, si_sq, rep_sq, sp_sq, dec_sq)

        C_tr, L_tr = build_dyadic_tree_encoder(n, causal_honaker=True)
        ar_e_tr, ar_m_tr, si_tr, rep_tr, sp_tr = enumerate_segment_sensitivity_exact(W, C_tr)
        dec_tr = float(np.mean(np.sum(L_tr * L_tr, axis=1)) * n / W)
        seg_info[("Tree", W)] = (C_tr, L_tr, ar_e_tr, ar_m_tr, si_tr, rep_tr, sp_tr, dec_tr)

    # Standalone equal 1/3 additive sub-envelope (strictly fair comparison across all additive methods & sweeps)
    rho_add_eq = rho_total_full / 3.0
    beta_add_eq = BETA_TAIL / 3.0

    print("\n" + "=" * 112)
    print("[Step 3A] Fixed Un-bucketed Additive Baselines on Equal 1/3 Privacy Budget (Tree-U vs Tree-2l, Banded-MF, SDG-MH)")
    print("=" * 112)
    sunday_rel_mask = np.array([(t % 7) == 6 for t in range(WARMUP_DAYS, TOTAL_DAYS)], dtype=bool)

    rng_A = np.random.default_rng(MASTER_SEED)
    z_add_A = rng_A.normal(0.0, 1.0, size=(N_CRN_A, TOTAL_DAYS))
    z_tree_A = rng_A.normal(0.0, 1.0, size=(N_CRN_A, 4, 255))

    def eval_unbucketed_daily_crn(clip_s: np.ndarray, sig: float) -> np.ndarray:
        return clip_s[None, :] + sig * z_add_A

    # 1. SDG-MH (C=50 and C=100)
    S_daily50, sl_daily50 = unbucketed_banded_mf_unit_privacy(np.array([1.0]), 50.0, H_grid_full)
    sig_daily50, _, _ = calibrate_sigma_from_unit_curve(S_daily50, sl_daily50, rho_add_eq, beta_add_eq)
    S_daily100, sl_daily100 = unbucketed_banded_mf_unit_privacy(np.array([1.0]), 100.0, H_grid_full)
    sig_daily100, _, _ = calibrate_sigma_from_unit_curve(S_daily100, sl_daily100, rho_add_eq, beta_add_eq)

    # 2. Tree-U (GLS) & True Tree-2l (GLS) on W_tree = 128
    W_TREE = 128
    tree_U_m = build_periodic_tree_gls_model(W_TREE, "Tree-U", 50.0, H_grid_full)
    beta_tree_U, _, _ = calibrate_sigma_from_unit_curve(tree_U_m.S_unit, tree_U_m.slope_unit, rho_add_eq, beta_add_eq)
    tree_2l_m = build_periodic_tree_gls_model(W_TREE, "Tree-2l", 50.0, H_grid_full)
    beta_tree_2l, _, _ = calibrate_sigma_from_unit_curve(tree_2l_m.S_unit, tree_2l_m.slope_unit, rho_add_eq, beta_add_eq)

    # Check exact 1d theoretical noise ratio relative to Daily-Gaussian(C=50)
    tree_U_1d_std = beta_tree_U * math.sqrt(float(np.mean(np.diag(tree_U_m.cov_base))))
    tree_2l_1d_std = beta_tree_2l * math.sqrt(float(np.mean(np.diag(tree_2l_m.cov_base))))
    print(f"  Tree Bug Fix Verification (C=50, 1/3 budget, sigma_Daily50={sig_daily50:.2f}):")
    print(f"    Tree-U  (GLS, w=1  ): beta={beta_tree_U:8.2f}, 1d_noise_std={tree_U_1d_std:7.2f} ({tree_U_1d_std/sig_daily50:.2f}x Daily)")
    print(f"    Tree-2l (GLS, w=2^l): beta={beta_tree_2l:8.2f}, 1d_noise_std={tree_2l_1d_std:7.2f} ({tree_2l_1d_std/sig_daily50:.2f}x Daily)  [Expected ~1.8x-2.5x!]")
    assert 1.6 <= (tree_2l_1d_std / sig_daily50) <= 2.7, f"Unexpected Tree-2l 1d ratio: {tree_2l_1d_std / sig_daily50}"

    # 3. Banded-MF variants (C=50)
    mf_configs = [
        ("Banded-MF (b=8, a=0.25)", 8, 0.25, 50.0),
        ("Banded-MF (b=8, a=0.50)", 8, 0.50, 50.0),
        ("Banded-MF (b=30, a=0.50)", 30, 0.50, 50.0),
    ]
    mf_models = {}
    for m_name, b_mf, a_mf, c_mf in mf_configs:
        f_mf = banded_mf_filter(b_mf, a_mf)
        S_mf, sl_mf = unbucketed_banded_mf_unit_privacy(f_mf, c_mf, H_grid_full)
        sig_mf, _, _ = calibrate_sigma_from_unit_curve(S_mf, sl_mf, rho_add_eq, beta_add_eq)
        mf_models[m_name] = (f_mf, sig_mf)

    # Evaluate baselines on Regime A (K=1, 20 CRN)
    baseline_add_A: Dict[str, Dict[int, Tuple[float, float, float]]] = {}
    baseline_add_A["SDG-MH (C=50)"] = eval_additive_metrics(eval_unbucketed_daily_crn(clip_K1_50, sig_daily50), clip_K1_50, raw_K1, EVAL_SLICE)
    baseline_add_A["SDG-MH (C=100)"] = eval_additive_metrics(eval_unbucketed_daily_crn(clip_K1_100, sig_daily100), clip_K1_100, raw_K1, EVAL_SLICE)
    hat_trU_A = apply_tree_gls_crn_trials(clip_K1_50, tree_U_m, beta_tree_U, z_tree_A)
    hat_tr2l_A = apply_tree_gls_crn_trials(clip_K1_50, tree_2l_m, beta_tree_2l, z_tree_A)
    baseline_add_A["Tree-U (GLS, C=50)"] = eval_additive_metrics(hat_trU_A, clip_K1_50, raw_K1, EVAL_SLICE)
    baseline_add_A["Tree-2l (GLS, C=50)"] = eval_additive_metrics(hat_tr2l_A, clip_K1_50, raw_K1, EVAL_SLICE)
    for m_name, (f_mf, sig_mf) in mf_models.items():
        enc_mf = np.convolve(clip_K1_50, f_mf)[:TOTAL_DAYS]
        z_mf = enc_mf[None, :] + sig_mf * z_add_A
        hat_mf = lfilter([1.0], f_mf, z_mf, axis=1)
        baseline_add_A[m_name] = eval_additive_metrics(hat_mf, clip_K1_50, raw_K1, EVAL_SLICE)

    # -------------------------------------------------------------------------
    # Step 3B: Systematic Real-Sparsity Leaky Bucket Sweep (LB-Daily vs LB-BLT)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print(f"[Step 3B] Leaky-Bucket Real-Sparsity Pareto Sweep (Equal 1/3 Budget, alpha_wknd={ALPHA_WKND_REAL:.4f}, b_BLT=32, K=1 20 CRN)")
    print("=" * 112)
    FILTER_TAPS = 32
    f_delta = np.zeros(FILTER_TAPS, dtype=float)
    f_delta[0] = 1.0

    sweep_pairs = [(50.0, 50.0), (50.0, 100.0), (50.0, 150.0), (100.0, 100.0), (100.0, 150.0)]
    sweep_R0 = [1.0, 2.0, 4.0, 8.0, 16.0]
    sweep_results = []

    sdg50_tot90 = baseline_add_A["SDG-MH (C=50)"][90][0]
    print(f"  {'(C0, L0, R0)':16s} | {'Bias%':6s} | {'LB-Daily (1d / 7d / 30d / 90d) Tot(Noise)':42s} | "
          f"{'LB-BLT (1d / 7d / 30d / 90d) Tot(Noise)':42s} | {'BLT/Daily50@90d':15s}")

    best_score = 1e18
    best_cfg = None
    for C0_s, L0_s in sweep_pairs:
        for R0_s in sweep_R0:
            spec_s = LeakyBucketSpec(L0=L0_s, R0=R0_s, C0=C0_s)
            yn_c8, yp_c8, _ = simulate_sparse_leaky_bucket_cohorts(
                day_offsets, ev_u_arr, ev_cnt_arr, cohort_of_u, n_users_total, spec_s, gamma_real, TOTAL_DAYS
            )
            yn_k1 = np.sum(yn_c8, axis=0)
            yp_k1 = np.sum(yp_c8, axis=0)

            sig_d_s, _, _ = calibrate_sigma_for_filter(f_delta, spec_s, H_grid_full, rho_add_eq, beta_add_eq)
            hat_d_s = apply_blt_crn_trials(yn_k1, gamma_real, f_delta, sig_d_s, z_add_A)
            met_d_s = eval_additive_metrics(hat_d_s, yp_k1, raw_K1, EVAL_SLICE)

            f_blt_s, sig_blt_s, _, _ = optimize_monotone_blt(
                spec_s, FILTER_TAPS, rho_add_eq, beta_add_eq, H_grid_full, alpha_wknd=ALPHA_WKND_REAL
            )
            hat_b_s = apply_blt_crn_trials(yn_k1, gamma_real, f_blt_s, sig_blt_s, z_add_A)
            met_b_s = eval_additive_metrics(hat_b_s, yp_k1, raw_K1, EVAL_SLICE)

            # Balanced geometric-mean normalized Total RMSE across {1, 7, 30, 90} relative to SDG-MH(C=50)
            norm_score = 1.0
            for w in (1, 7, 30, 90):
                norm_score *= (met_b_s[w][0] / baseline_add_A["SDG-MH (C=50)"][w][0]) ** 0.25

            d_str = " / ".join(f"{met_d_s[w][0]:,.0f}({met_d_s[w][1]:,.0f})" for w in (1, 7, 30, 90))
            b_str = " / ".join(f"{met_b_s[w][0]:,.0f}({met_b_s[w][1]:,.0f})" for w in (1, 7, 30, 90))
            ratio_90 = met_b_s[90][0] / sdg50_tot90
            print(f"  ({C0_s:3.0f},{L0_s:3.0f},{R0_s:4.0f})  | {met_b_s[90][2]:5.2f}% | {d_str:42s} | {b_str:42s} | {ratio_90:6.3f}x (-{(1-ratio_90)*100:4.1f}%)")

            rec = {
                "C0": C0_s, "L0": L0_s, "R0": R0_s, "spec": spec_s,
                "yn_c8": yn_c8, "yp_c8": yp_c8, "yn_k1": yn_k1, "yp_k1": yp_k1,
                "sig_d": sig_d_s, "met_d": met_d_s,
                "f_blt": f_blt_s, "sig_blt": sig_blt_s, "met_b": met_b_s,
                "score": norm_score,
            }
            sweep_results.append(rec)
            if norm_score < best_score:
                best_score = norm_score
                best_cfg = rec

    spec_best = best_cfg["spec"]
    print(f"\n  >>> Pareto-Optimal (GeoMean 1/7/30/90d): C0={spec_best.C0:.0f}, L0={spec_best.L0:.0f}, R0={spec_best.R0:.0f} "
          f"(Score={best_score:.3f}x of SDG-MH C=50 | 90d RMSE={best_cfg['met_b'][90][0]:,.1f} vs SDG50={sdg50_tot90:,.1f})")

    # Check if b=64 or alpha=1.0 improves or matches best_cfg
    f_blt_64, sig_blt_64, _, _ = optimize_monotone_blt(
        spec_best, 64, rho_add_eq, beta_add_eq, H_grid_full, alpha_wknd=ALPHA_WKND_REAL
    )
    hat_b_64 = apply_blt_crn_trials(best_cfg["yn_k1"], gamma_real, f_blt_64, sig_blt_64, z_add_A)
    met_b_64 = eval_additive_metrics(hat_b_64, best_cfg["yp_k1"], raw_K1, EVAL_SLICE)
    print(f"  >>> Filter Tap Check at (C0={spec_best.C0:.0f}, L0={spec_best.L0:.0f}, R0={spec_best.R0:.0f}): "
          f"b=32 90d={best_cfg['met_b'][90][0]:,.1f} vs b=64 90d={met_b_64[90][0]:,.1f}")

    # Also evaluate best LB-Daily & LB-BLT cleanly against alpha=1.00 ablation
    gamma_one = np.ones(TOTAL_DAYS, dtype=float)
    yn_a1_c8, yp_a1_c8, _ = simulate_sparse_leaky_bucket_cohorts(
        day_offsets, ev_u_arr, ev_cnt_arr, cohort_of_u, n_users_total, spec_best, gamma_one, TOTAL_DAYS
    )
    f_blt_a1, sig_blt_a1, _, _ = optimize_monotone_blt(
        spec_best, FILTER_TAPS, rho_add_eq, beta_add_eq, H_grid_full, alpha_wknd=1.0
    )
    hat_b_a1 = apply_blt_crn_trials(np.sum(yn_a1_c8, axis=0), gamma_one, f_blt_a1, sig_blt_a1, z_add_A)
    met_b_a1 = eval_additive_metrics(hat_b_a1, np.sum(yp_a1_c8, axis=0), raw_K1, EVAL_SLICE)
    print(f"  >>> alpha_wknd Ablation at Optimal Spec: alpha={ALPHA_WKND_REAL:.4f} (30d={best_cfg['met_b'][30][0]:,.1f}, 90d={best_cfg['met_b'][90][0]:,.1f}) "
          f"vs alpha=1.00 (30d={met_b_a1[30][0]:,.1f}, 90d={met_b_a1[90][0]:,.1f})")

    # -------------------------------------------------------------------------
    # Step 3C: 3-Way Joint Convex Optimization & Infinite-Horizon + State-Machine Audit
    # -------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print("[Step 3C] 3-Way Joint Convex Optimization {Add, Distinct m=5, Top-k |A|=20} & Perpetual Privacy Audit")
    print("=" * 112)

    S_add_ref, sl_add_ref = theorem3_unit_privacy(best_cfg["f_blt"], spec_best, H_grid_full, adjacency="Rep")
    ch_add_ref = ChannelUnitModel("Joint-Add", S_add_ref, sl_add_ref, 1.0)

    dist_ref_chs = []
    for W in (7, 30, 90):
        _, _, ar_e_sq, _, si_sq, rep_sq, _, dec_sq = seg_info[("Sqrt", W)]
        K_anc, S_seg_tot, _ = compute_epoch_touch_counts(W, H_FULL, ar_e_sq, si_sq, rep_sq)
        dist_ref_chs.append(ChannelUnitModel(f"J-Anc-{W}", M_SERVICES * K_anc, float(M_SERVICES) / W, float(M_SERVICES)))
        dist_ref_chs.append(ChannelUnitModel(f"J-Seg-{W}", M_SERVICES * S_seg_tot, float(M_SERVICES) * rep_sq / W, float(M_SERVICES) * dec_sq))

    topk_ref_swap_chs = []
    topk_ref_daily_chs = [ChannelUnitModel(f"J-DailyTK-{W}", 2.0 * TOPK_K * (H_grid_full + W - 1.0), 2.0 * TOPK_K, float(N_CATS)) for W in (7, 30, 90)]
    for W in (7, 30, 90):
        C_sq, _, ar_e_sq, _, _, _, sp_sq, dec_sq = seg_info[("Sqrt", W)]
        cat_seg_sq = compute_swap_budgeted_topk_sensitivity_sq(W, C_sq, 4, ar_e_sq, sp_sq, per_cat_cap=2)
        K_anc, S_seg_cat, _ = compute_epoch_touch_counts(W, H_FULL, cat_seg_sq, cat_seg_sq, cat_seg_sq)
        topk_ref_swap_chs.append(ChannelUnitModel(f"J-TK-Anc-{W}", 2.0 * TOPK_K * K_anc, (2.0 * TOPK_K) / W, float(N_CATS)))
        topk_ref_swap_chs.append(ChannelUnitModel(f"J-TK-Seg-{W}", S_seg_cat, cat_seg_sq / W, float(N_CATS) * dec_sq))

    joint_swap = solve_3way_joint_budget_split(ch_add_ref, dist_ref_chs, topk_ref_swap_chs, rho_total_full, BETA_TAIL)
    joint_daily_tk = solve_3way_joint_budget_split(ch_add_ref, dist_ref_chs, topk_ref_daily_chs, rho_total_full, BETA_TAIL)

    rho_add_opt, beta_add_opt, _, _ = joint_swap["Add"]
    rho_dist_opt, beta_dist_opt, _, _ = joint_swap["Dist"]
    rho_topk_opt, beta_topk_opt, _, _ = joint_swap["Topk"]

    print(f"  Primary 3-Way Stack (LB-BLT* + Hybrid-AEE-Sqrt + Swap-Topk-B4) KKT_MaxUtil = {joint_swap['max_joint_ratio']*100:.3f}%:")
    print(f"    @h=1 share   : Add={rho_add_opt[0]/rho_total_full[0]*100:5.2f}% | Dist={rho_dist_opt[0]/rho_total_full[0]*100:5.2f}% | Topk={rho_topk_opt[0]/rho_total_full[0]*100:5.2f}%")
    print(f"    @tail share  : Add={beta_add_opt/BETA_TAIL*100:5.2f}% | Dist={beta_dist_opt/BETA_TAIL*100:5.2f}% | Topk={beta_topk_opt/BETA_TAIL*100:5.2f}%")
    print(f"  Alt 3-Way Stack (LB-BLT* + Hybrid-AEE-Sqrt + Daily-Topk)       KKT_MaxUtil = {joint_daily_tk['max_joint_ratio']*100:.3f}%:")
    print(f"    @h=1 share   : Add={joint_daily_tk['Add'][0][0]/rho_total_full[0]*100:5.2f}% | Dist={joint_daily_tk['Dist'][0][0]/rho_total_full[0]*100:5.2f}% | Topk={joint_daily_tk['Topk'][0][0]/rho_total_full[0]*100:5.2f}%")
    print(f"    @tail share  : Add={joint_daily_tk['Add'][1]/BETA_TAIL*100:5.2f}% | Dist={joint_daily_tk['Dist'][1]/BETA_TAIL*100:5.2f}% | Topk={joint_daily_tk['Topk'][1]/BETA_TAIL*100:5.2f}%")

    # Re-optimize LB-BLT on the 3-way Joint Add budget (unlocking complementary slack!)
    f_blt_joint, sig_blt_joint, rho_add_realized, sl_add_realized = optimize_monotone_blt(
        spec_best, FILTER_TAPS, rho_add_opt, beta_add_opt, H_grid_full, alpha_wknd=ALPHA_WKND_REAL
    )
    # Calibrate LB-Daily & Daily-Gaussian(C=50) on Joint Add budget too for clear attribution
    sig_lbd_joint, _, _ = calibrate_sigma_for_filter(f_delta, spec_best, H_grid_full, rho_add_opt, beta_add_opt)

    # Calibrate ALL Distinct Services Models on (rho_dist_opt, beta_dist_opt) + 1/3 Equal ref for SDG-MH-Periodic
    distinct_configs = {}
    ch_daily_d = [ChannelUnitModel(f"Daily-{W}", M_SERVICES * (H_grid_full + W - 1.0), float(M_SERVICES), float(M_SERVICES)) for W in (7, 30, 90)]
    distinct_configs["Daily-Snapshots (S=1)"] = calibrate_channels_convex(ch_daily_d, H_grid_full, rho_dist_opt, beta_dist_opt)

    ch_sdg_d = [ChannelUnitModel(f"SDG-{W}", M_SERVICES * compute_periodic_touch_counts(W, S, H_FULL), float(M_SERVICES) / S, float(M_SERVICES))
                for W, S in ((7, 7), (30, 7), (90, 30))]
    distinct_configs["SDG-MH-Periodic (7/7/30)"] = calibrate_channels_convex(ch_sdg_d, H_grid_full, rho_dist_opt, beta_dist_opt)
    distinct_configs["SDG-MH-Periodic [1/3 Eq]"] = calibrate_channels_convex(ch_sdg_d, H_grid_full, rho_total_full / 3.0, BETA_TAIL / 3.0)

    ch_hyb_d = [ChannelUnitModel("Hyb-D7", M_SERVICES * (H_grid_hyb + 6.0), float(M_SERVICES), float(M_SERVICES))]
    for W in (30, 90):
        _, _, ar_e_sq, _, si_sq, rep_sq, _, dec_sq = seg_info[("Sqrt", W)]
        K_anc, S_seg_tot, _ = compute_epoch_touch_counts(W, H_HYBRID, ar_e_sq, si_sq, rep_sq)
        ch_hyb_d.append(ChannelUnitModel(f"Hyb-Anc-{W}", M_SERVICES * K_anc, float(M_SERVICES) / W, float(M_SERVICES)))
        ch_hyb_d.append(ChannelUnitModel(f"Hyb-Seg-{W}", M_SERVICES * S_seg_tot, float(M_SERVICES) * rep_sq / W, float(M_SERVICES) * dec_sq))
    distinct_configs["Hybrid-AEE-Sqrt (H=455)"] = calibrate_channels_convex(ch_hyb_d, H_grid_hyb, rho_dist_opt[:H_HYBRID], beta_dist_opt)

    for enc_name in ("Tree", "Sqrt"):
        ch_aee_d = []
        for W in (7, 30, 90):
            _, _, ar_e_sq, _, si_sq, rep_sq, _, dec_sq = seg_info[(enc_name, W)]
            K_anc, S_seg_tot, _ = compute_epoch_touch_counts(W, H_FULL, ar_e_sq, si_sq, rep_sq)
            ch_aee_d.append(ChannelUnitModel(f"AEE-{enc_name}-Anc-{W}", M_SERVICES * K_anc, float(M_SERVICES) / W, float(M_SERVICES)))
            ch_aee_d.append(ChannelUnitModel(f"AEE-{enc_name}-Seg-{W}", M_SERVICES * S_seg_tot, float(M_SERVICES) * rep_sq / W, float(M_SERVICES) * dec_sq))
        distinct_configs[f"Full-AEE-{enc_name} (H=995)"] = calibrate_channels_convex(ch_aee_d, H_grid_full, rho_dist_opt, beta_dist_opt)

    print("\n  Calibrated Distinct Sigmas (on Joint-Dist Budget):")
    for dn, (sg_d, _, sl_d, mr_d) in distinct_configs.items():
        print(f"    {dn:28s}: sigmas={np.round(sg_d, 2)}, slope={sl_d:.4e}, KKT={mr_d*100:.2f}%")

    # Calibrate ALL Top-k Models on shared (rho_topk_opt, beta_topk_opt) + alt/equal refs
    topk_configs = {}
    ch_tk_daily = [ChannelUnitModel(f"DailyTK-{W}", 2.0 * TOPK_K * (H_grid_full + W - 1.0), 2.0 * TOPK_K, float(N_CATS)) for W in (7, 30, 90)]
    topk_configs["Daily-Topk (S=1)"] = calibrate_channels_convex(ch_tk_daily, H_grid_full, rho_topk_opt, beta_topk_opt)
    topk_configs["Daily-Topk [Alt Joint]"] = calibrate_channels_convex(ch_tk_daily, H_grid_full, joint_daily_tk["Topk"][0], joint_daily_tk["Topk"][1])

    ch_tk_sdg = [ChannelUnitModel(f"SDGTK-{W}", 2.0 * TOPK_K * compute_periodic_touch_counts(W, S, H_FULL), (2.0 * TOPK_K) / S, float(N_CATS))
                 for W, S in ((7, 7), (30, 7), (90, 30))]
    topk_configs["SDG-MH-Topk (7/7/30)"] = calibrate_channels_convex(ch_tk_sdg, H_grid_full, rho_topk_opt, beta_topk_opt)
    topk_configs["SDG-MH-Topk [1/3 Eq]"] = calibrate_channels_convex(ch_tk_sdg, H_grid_full, rho_total_full / 3.0, BETA_TAIL / 3.0)

    for B_cat in (2, 4, 6):
        ch_hyb_tk = [ChannelUnitModel("HybTK-D7", 2.0 * TOPK_K * (H_grid_hyb + 6.0), 2.0 * TOPK_K, float(N_CATS))]
        ch_full_tk = []
        for W in (7, 30, 90):
            C_sq, _, ar_e_sq, _, _, _, sp_sq, dec_sq = seg_info[("Sqrt", W)]
            cat_seg_sq = compute_swap_budgeted_topk_sensitivity_sq(W, C_sq, B_cat, ar_e_sq, sp_sq, per_cat_cap=2)
            K_anc_f, S_seg_f, _ = compute_epoch_touch_counts(W, H_FULL, cat_seg_sq, cat_seg_sq, cat_seg_sq)
            ch_full_tk.append(ChannelUnitModel(f"FullTK{B_cat}-Anc-{W}", 2.0 * TOPK_K * K_anc_f, (2.0 * TOPK_K) / W, float(N_CATS)))
            ch_full_tk.append(ChannelUnitModel(f"FullTK{B_cat}-Seg-{W}", S_seg_f, cat_seg_sq / W, float(N_CATS) * dec_sq))
            if W in (30, 90):
                K_anc_h, S_seg_h, _ = compute_epoch_touch_counts(W, H_HYBRID, cat_seg_sq, cat_seg_sq, cat_seg_sq)
                ch_hyb_tk.append(ChannelUnitModel(f"HybTK{B_cat}-Anc-{W}", 2.0 * TOPK_K * K_anc_h, (2.0 * TOPK_K) / W, float(N_CATS)))
                ch_hyb_tk.append(ChannelUnitModel(f"HybTK{B_cat}-Seg-{W}", S_seg_h, cat_seg_sq / W, float(N_CATS) * dec_sq))
        topk_configs[f"Hybrid-Topk-B{B_cat}"] = calibrate_channels_convex(ch_hyb_tk, H_grid_hyb, rho_topk_opt[:H_HYBRID], beta_topk_opt)
        topk_configs[f"AEE-Topk-B{B_cat}"] = calibrate_channels_convex(ch_full_tk, H_grid_full, rho_topk_opt, beta_topk_opt)

    print("\n  Calibrated Top-k Sigmas (on Joint-Topk Budget):")
    for tn, (sg_t, _, sl_t, mr_t) in topk_configs.items():
        print(f"    {tn:28s}: sigmas={np.round(sg_t, 2)}, slope={sl_t:.4e}, KKT={mr_t*100:.2f}%")

    # Infinite-Horizon Verification on [1, 455] and [1, 995] + Tail Slope
    print("\n  Infinite-Horizon Verification (Finite Grid + Asymptotic Tail Slope <= beta_tail):")
    for lbl, r_d_k, sl_d_k, r_t_k, sl_t_k, H_chk in [
        ("Joint-Hybrid (H=455: LB-BLT* + HybAEE-Sqrt + HybTK-B4)",
         distinct_configs["Hybrid-AEE-Sqrt (H=455)"][1], distinct_configs["Hybrid-AEE-Sqrt (H=455)"][2],
         topk_configs["Hybrid-Topk-B4"][1], topk_configs["Hybrid-Topk-B4"][2], H_HYBRID),
        ("Joint-Full   (H=995: LB-BLT* + FullAEE-Sqrt + AEETK-B4)",
         distinct_configs["Full-AEE-Sqrt (H=995)"][1], distinct_configs["Full-AEE-Sqrt (H=995)"][2],
         topk_configs["AEE-Topk-B4"][1], topk_configs["AEE-Topk-B4"][2], H_FULL),
    ]:
        joint_c = rho_add_realized[:H_chk] + r_d_k[:H_chk] + r_t_k[:H_chk]
        targ_c = rho_bar(np.arange(1, H_chk + 1, dtype=float))
        min_slk = float(np.min(targ_c - joint_c))
        max_ut = float(np.max(joint_c / targ_c) * 100.0)
        tot_slp = sl_add_realized + sl_d_k + sl_t_k
        assert min_slk >= -1e-12 and tot_slp <= BETA_TAIL + 1e-12
        print(f"    {lbl:58s} | MaxUtil={max_ut:6.2f}% | MinSlack={min_slk:.6f} | Slope={tot_slp:.5e} <= {BETA_TAIL:.5e} (PASS)")

    # Empirical Adversarial State-Machine Stress Audit
    sg_dfull = distinct_configs["Full-AEE-Sqrt (H=995)"][0]
    aee_aud = {W: (seg_info[("Sqrt", W)][0], float(sg_dfull[2 * i]), float(sg_dfull[2 * i + 1])) for i, W in enumerate((7, 30, 90))}
    sg_tkfull = topk_configs["AEE-Topk-B4"][0]
    topk_aud = {W: (seg_info[("Sqrt", W)][0], float(sg_tkfull[2 * i]), float(sg_tkfull[2 * i + 1]), 4) for i, W in enumerate((7, 30, 90))}
    audit_res = run_adversarial_state_machine_audit(
        spec_best, f_blt_joint, sig_blt_joint, ALPHA_WKND_REAL, aee_aud, topk_aud,
        rho_add_opt, rho_dist_opt, rho_topk_opt,
    )
    print(f"  Empirical Adversarial State-Machine Audit (Replacement Adjacency, l_{{u,a}}<=2):")
    print(f"    AddRatio={audit_res['max_emp_to_budget_ratio_add']:.4f} | "
          f"DistRatio={audit_res['max_emp_to_budget_ratio_dist']:.4f} | "
          f"TopkRatio={audit_res['max_emp_to_budget_ratio_topk']:.4f} | "
          f"Violations={int(audit_res['empirical_violations'])} (PASS)")
    assert audit_res["empirical_violations"] == 0.0

    # -------------------------------------------------------------------------
    # Step 4A: Complete Regime A (Full-Scale K=1, 20 CRN Trials) Evaluation
    # -------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print(f"[Step 4A] REGIME A: FULL-SCALE K=1 ({n_users_eval:,} eval users | 420d Window | {N_CRN_A} CRN Trials)")
    print("=" * 112)

    # Complete Additive Table (K=1)
    baseline_add_A["LB-Daily* [1/3 Eq]"] = best_cfg["met_d"]
    baseline_add_A["LB-BLT* [1/3 Eq]"] = best_cfg["met_b"]
    hat_lbd_joint_A = apply_blt_crn_trials(best_cfg["yn_k1"], gamma_real, f_delta, sig_lbd_joint, z_add_A)
    baseline_add_A["LB-Daily* [3-Way Joint]"] = eval_additive_metrics(hat_lbd_joint_A, best_cfg["yp_k1"], raw_K1, EVAL_SLICE)
    hat_blt_joint_A = apply_blt_crn_trials(best_cfg["yn_k1"], gamma_real, f_blt_joint, sig_blt_joint, z_add_A)
    baseline_add_A["LB-BLT* [3-Way Joint]"] = eval_additive_metrics(hat_blt_joint_A, best_cfg["yp_k1"], raw_K1, EVAL_SLICE)

    add_order_A = [
        "SDG-MH (C=50)",
        "SDG-MH (C=100)",
        "Tree-U (GLS, C=50)",
        "Tree-2l (GLS, C=50)",
        "Banded-MF (b=8, a=0.25)",
        "Banded-MF (b=8, a=0.50)",
        "Banded-MF (b=30, a=0.50)",
        "LB-Daily* [1/3 Eq]",
        "LB-BLT* [1/3 Eq]",
        "LB-Daily* [3-Way Joint]",
        "LB-BLT* [3-Way Joint]",
    ]
    print(f"\n  Table 1A: Additive Conversations (K=1 full scale, C0*={spec_best.C0:.0f}, L0*={spec_best.L0:.0f}, R0*={spec_best.R0:.0f}, alpha={ALPHA_WKND_REAL:.4f}):")
    print(f"  {'Method':27s} | {'Bias%':6s} | {'1d Tot(Noise)':18s} | {'7d Tot(Noise)':18s} | {'30d Tot(Noise)':18s} | {'90d Tot(Noise)':18s}")
    for name in add_order_A:
        m = baseline_add_A[name]
        b_pct = m[90][2]
        cols = [f"{m[w][0]:,.0f}({m[w][1]:,.0f})" for w in (1, 7, 30, 90)]
        print(f"  {name:27s} | {b_pct:5.2f}% | " + " | ".join(f"{c:>18s}" for c in cols))

    # Distinct Services CRN Evaluation (K=1)
    z_dist_A = rng_A.normal(0.0, 1.0, size=(N_CRN_A, TOTAL_DAYS, M_SERVICES))
    z_dist_seg_A = {
        ("Sqrt", W): rng_A.normal(0.0, 1.0, size=(N_CRN_A, math.ceil(TOTAL_DAYS / W), seg_info[("Sqrt", W)][0].shape[0], M_SERVICES))
        for W in (7, 30, 90)
    }
    z_dist_seg_A_tr = {
        ("Tree", W): rng_A.normal(0.0, 1.0, size=(N_CRN_A, math.ceil(TOTAL_DAYS / W), seg_info[("Tree", W)][0].shape[0], M_SERVICES))
        for W in (7, 30, 90)
    }

    def run_distinct_suite(
        svc_true: Dict[int, np.ndarray],
        z_anc: np.ndarray,
        z_seg_sq: Dict[Any, np.ndarray],
        z_seg_tr: Dict[Any, np.ndarray],
    ) -> Dict[Tuple[str, int], Tuple[float, float, float, float]]:
        res = {}
        for W, idx_w, per, ph in [(7, 0, 7, 6), (30, 1, 7, 6), (90, 2, 30, 90)]:
            tw = svc_true[W]
            sg_d = distinct_configs["Daily-Snapshots (S=1)"][0]
            p_d = tw[None, :, :] + float(sg_d[idx_w]) * z_anc
            res[("Daily-Snapshots (S=1)", W)] = eval_distinct_metrics(p_d, tw, EVAL_SLICE, sunday_rel_mask)

            for sdg_lbl in ("SDG-MH-Periodic (7/7/30)", "SDG-MH-Periodic [1/3 Eq]"):
                sg_s = distinct_configs[sdg_lbl][0]
                p_s = run_periodic_snapshot_crn_trials(tw, per, float(sg_s[idx_w]), z_anc, phase=ph)
                res[(sdg_lbl, W)] = eval_distinct_metrics(p_s, tw, EVAL_SLICE, sunday_rel_mask)

            sg_h = distinct_configs["Hybrid-AEE-Sqrt (H=455)"][0]
            if W == 7:
                p_h = tw[None, :, :] + float(sg_h[0]) * z_anc
            else:
                k_pos = 1 + 2 * (0 if W == 30 else 1)
                C_sq, L_sq = seg_info[("Sqrt", W)][:2]
                p_h = run_aee_crn_trials(tw, W, C_sq, L_sq, float(sg_h[k_pos]), float(sg_h[k_pos + 1]), z_anc, z_seg_sq[("Sqrt", W)])
            res[("Hybrid-AEE-Sqrt (H=455)", W)] = eval_distinct_metrics(p_h, tw, EVAL_SLICE, sunday_rel_mask)

            for enc_n, z_sd in [("Sqrt", z_seg_sq), ("Tree", z_seg_tr)]:
                lbl = f"Full-AEE-{enc_n} (H=995)"
                sg_a = distinct_configs[lbl][0]
                C_e, L_e = seg_info[(enc_n, W)][:2]
                p_a = run_aee_crn_trials(tw, W, C_e, L_e, float(sg_a[2 * idx_w]), float(sg_a[2 * idx_w + 1]), z_anc, z_sd[(enc_n, W)])
                res[(lbl, W)] = eval_distinct_metrics(p_a, tw, EVAL_SLICE, sunday_rel_mask)
        return res

    dist_res_A = run_distinct_suite(svc_K1, z_dist_A, z_dist_seg_A, z_dist_seg_A_tr)
    dist_methods_order = [
        "SDG-MH-Periodic [1/3 Eq]",
        "SDG-MH-Periodic (7/7/30)",
        "Daily-Snapshots (S=1)",
        "Hybrid-AEE-Sqrt (H=455)",
        "Full-AEE-Tree (H=995)",
        "Full-AEE-Sqrt (H=995)",
    ]
    print(f"\n  Table 2A: Distinct Services (m=5, K=1 full scale, {N_CRN_A} CRN Trials | 0-Lag All-Day vs Fixed UTC-Sunday):")
    print(f"  {'Method':26s} | {'W=7d All(MAPE) | Sun(MAPE)':28s} | {'W=30d All(MAPE) | Sun(MAPE)':28s} | {'W=90d All(MAPE) | Sun(MAPE)':28s}")
    for dn in dist_methods_order:
        row_c = []
        for W in (7, 30, 90):
            ar, am, sr, sm = dist_res_A[(dn, W)]
            row_c.append(f"{ar:6.1f}({am:4.2f}%) | {sr:6.1f}({sm:4.2f}%)")
        print(f"  {dn:26s} | " + " | ".join(row_c))

    # Top-k Categories CRN Evaluation (K=1)
    z_topk_A = rng_A.normal(0.0, 1.0, size=(N_CRN_A, TOTAL_DAYS, N_CATS))
    z_topk_seg_A = {
        W: rng_A.normal(0.0, 1.0, size=(N_CRN_A, math.ceil(TOTAL_DAYS / W), seg_info[("Sqrt", W)][0].shape[0], N_CATS))
        for W in (7, 30, 90)
    }

    def run_topk_suite(
        tk_true: Dict[int, np.ndarray],
        tk_cap: Dict[Tuple[int, int], np.ndarray],
        z_anc: np.ndarray,
        z_seg_sq: Dict[int, np.ndarray],
    ) -> Dict[Tuple[str, int], Tuple[float, float, float, float, float]]:
        res = {}
        for W, idx_w, per, ph in [(7, 0, 7, 6), (30, 1, 7, 6), (90, 2, 30, 90)]:
            tw = tk_true[W]
            C_sq, L_sq = seg_info[("Sqrt", W)][:2]
            for d_lbl in ("Daily-Topk (S=1)", "Daily-Topk [Alt Joint]"):
                sg = topk_configs[d_lbl][0]
                p = tw[None, :, :] + float(sg[idx_w]) * z_anc
                res[(d_lbl, W)] = eval_topk_metrics(p, tw, tw, EVAL_SLICE)

            for s_lbl in ("SDG-MH-Topk (7/7/30)", "SDG-MH-Topk [1/3 Eq]"):
                sg = topk_configs[s_lbl][0]
                p = run_periodic_snapshot_crn_trials(tw, per, float(sg[idx_w]), z_anc, phase=ph)
                res[(s_lbl, W)] = eval_topk_metrics(p, tw, tw, EVAL_SLICE)

            for B_cat in (2, 4, 6):
                cw = tk_cap[(W, B_cat)]
                sg_h = topk_configs[f"Hybrid-Topk-B{B_cat}"][0]
                if W == 7:
                    p_h = tw[None, :, :] + float(sg_h[0]) * z_anc
                    res[(f"Hybrid-Topk-B{B_cat}", W)] = eval_topk_metrics(p_h, tw, tw, EVAL_SLICE)
                else:
                    kp = 1 + 2 * (0 if W == 30 else 1)
                    p_h = run_aee_crn_trials(cw, W, C_sq, L_sq, float(sg_h[kp]), float(sg_h[kp + 1]), z_anc, z_seg_sq[W])
                    res[(f"Hybrid-Topk-B{B_cat}", W)] = eval_topk_metrics(p_h, tw, cw, EVAL_SLICE)

                sg_a = topk_configs[f"AEE-Topk-B{B_cat}"][0]
                p_a = run_aee_crn_trials(cw, W, C_sq, L_sq, float(sg_a[2 * idx_w]), float(sg_a[2 * idx_w + 1]), z_anc, z_seg_sq[W])
                res[(f"AEE-Topk-B{B_cat}", W)] = eval_topk_metrics(p_a, tw, cw, EVAL_SLICE)
        return res

    topk_res_A = run_topk_suite(topk_true_K1, topk_cap_K1, z_topk_A, z_topk_seg_A)
    topk_methods_order = [
        "SDG-MH-Topk [1/3 Eq]",
        "SDG-MH-Topk (7/7/30)",
        "Daily-Topk (S=1)",
        "Daily-Topk [Alt Joint]",
        "Hybrid-Topk-B2",
        "Hybrid-Topk-B4",
        "Hybrid-Topk-B6",
        "AEE-Topk-B2",
        "AEE-Topk-B4",
        "AEE-Topk-B6",
    ]
    print(f"\n  Table 3A: Top-k Categories (|A|=20, k=3, l_{{u,a}}<=2, K=1 full scale, {N_CRN_A} CRN Trials | 0-Lag All-Day):")
    print(f"  {'Method':24s} | {'W=7d Tot(Noi) WM% AM% Rec%':30s} | {'W=30d Tot(Noi) WM% AM% Rec%':30s} | {'W=90d Tot(Noi) WM% AM% Rec%':30s}")
    for tn in topk_methods_order:
        row_t = []
        for W in (7, 30, 90):
            tr, nr, wm, am, rc = topk_res_A[(tn, W)]
            row_t.append(f"{tr:5.1f}({nr:5.1f}) {wm:4.2f} {am:4.2f} {rc:5.1f}")
        print(f"  {tn:24s} | " + " | ".join(f"{c:>30s}" for c in row_t))

    # -------------------------------------------------------------------------
    # Step 4B: Regime B (K=8 Disjoint Stratified Cohorts, Paired CIs & Holm-Bonferroni)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print(f"[Step 4B] REGIME B: K=8 STRATIFIED COHORTS (rank % 8, ~{n_users_eval//K_COHORTS:,} users/cohort, {N_CRN_B} CRN Trials/cohort)")
    print("=" * 112)

    add_B: Dict[str, Dict[int, List[float]]] = {k: {w: [] for w in (1, 7, 30, 90)} for k in [
        "SDG-MH (C=50)", "Tree-2l (GLS, C=50)", "Banded-MF (b=8, a=0.25)", "Banded-MF (b=30, a=0.50)",
        "LB-Daily* [1/3 Eq]", "LB-BLT* [1/3 Eq]", "LB-BLT* [3-Way Joint]",
    ]}
    add_bias_B: Dict[str, List[float]] = {k: [] for k in add_B}
    dist_B: Dict[Tuple[str, int], List[Tuple[float, float, float, float]]] = {}
    topk_B: Dict[Tuple[str, int], List[Tuple[float, float, float, float, float]]] = {}

    for coh in range(K_COHORTS):
        rng_c = np.random.default_rng(MASTER_SEED + 10000 + coh)
        zc_add = rng_c.normal(0.0, 1.0, size=(N_CRN_B, TOTAL_DAYS))
        zc_tr = rng_c.normal(0.0, 1.0, size=(N_CRN_B, 4, 255))
        zc_dist = rng_c.normal(0.0, 1.0, size=(N_CRN_B, TOTAL_DAYS, M_SERVICES))
        zc_dist_seg_sq = {("Sqrt", W): rng_c.normal(0.0, 1.0, size=(N_CRN_B, math.ceil(TOTAL_DAYS / W), seg_info[("Sqrt", W)][0].shape[0], M_SERVICES)) for W in (7, 30, 90)}
        zc_dist_seg_tr = {("Tree", W): rng_c.normal(0.0, 1.0, size=(N_CRN_B, math.ceil(TOTAL_DAYS / W), seg_info[("Tree", W)][0].shape[0], M_SERVICES)) for W in (7, 30, 90)}
        zc_tk = rng_c.normal(0.0, 1.0, size=(N_CRN_B, TOTAL_DAYS, N_CATS))
        zc_tk_seg = {W: rng_c.normal(0.0, 1.0, size=(N_CRN_B, math.ceil(TOTAL_DAYS / W), seg_info[("Sqrt", W)][0].shape[0], N_CATS)) for W in (7, 30, 90)}

        r_c = raw_K8_tmp[coh]
        c50_c = clip_K8_50[coh]
        yn_c = best_cfg["yn_c8"][coh]
        yp_c = best_cfg["yp_c8"][coh]

        c_ests = {
            "SDG-MH (C=50)": (c50_c[None, :] + sig_daily50 * zc_add, c50_c),
            "Tree-2l (GLS, C=50)": (apply_tree_gls_crn_trials(c50_c, tree_2l_m, beta_tree_2l, zc_tr), c50_c),
            "Banded-MF (b=8, a=0.25)": (lfilter([1.0], mf_models["Banded-MF (b=8, a=0.25)"][0], np.convolve(c50_c, mf_models["Banded-MF (b=8, a=0.25)"][0])[:TOTAL_DAYS][None, :] + mf_models["Banded-MF (b=8, a=0.25)"][1] * zc_add, axis=1), c50_c),
            "Banded-MF (b=30, a=0.50)": (lfilter([1.0], mf_models["Banded-MF (b=30, a=0.50)"][0], np.convolve(c50_c, mf_models["Banded-MF (b=30, a=0.50)"][0])[:TOTAL_DAYS][None, :] + mf_models["Banded-MF (b=30, a=0.50)"][1] * zc_add, axis=1), c50_c),
            "LB-Daily* [1/3 Eq]": (apply_blt_crn_trials(yn_c, gamma_real, f_delta, best_cfg["sig_d"], zc_add), yp_c),
            "LB-BLT* [1/3 Eq]": (apply_blt_crn_trials(yn_c, gamma_real, best_cfg["f_blt"], best_cfg["sig_blt"], zc_add), yp_c),
            "LB-BLT* [3-Way Joint]": (apply_blt_crn_trials(yn_c, gamma_real, f_blt_joint, sig_blt_joint, zc_add), yp_c),
        }
        for mn, (hat_c, clp_c) in c_ests.items():
            mc_m = eval_additive_metrics(hat_c, clp_c, r_c, EVAL_SLICE)
            for w in (1, 7, 30, 90):
                add_B[mn][w].append(mc_m[w][0])
            add_bias_B[mn].append(mc_m[90][2])

        svc_coh = {W: svc_cohorts[W][coh] for W in (7, 30, 90)}
        d_c = run_distinct_suite(svc_coh, zc_dist, zc_dist_seg_sq, zc_dist_seg_tr)
        for key, val in d_c.items():
            dist_B.setdefault(key, []).append(val)

        tk_t_c = {W: topk_true_coh[W][coh] for W in (7, 30, 90)}
        tk_cp_c = {(W, B): topk_cap_coh[(W, B)][coh] for W in (7, 30, 90) for B in (2, 4, 6)}
        t_c = run_topk_suite(tk_t_c, tk_cp_c, zc_tk, zc_tk_seg)
        for key, val in t_c.items():
            topk_B.setdefault(key, []).append(val)

    print("\n  Table 1B: Additive Conversations (Regime B: K=8 Cohort Means):")
    print(f"  {'Method':27s} | {'Bias%':6s} | {'1d RMSE':9s} | {'7d RMSE':9s} | {'30d RMSE':9s} | {'90d RMSE':9s}")
    for mn in add_B:
        print(f"  {mn:27s} | {np.mean(add_bias_B[mn]):5.2f}% | "
              + " | ".join(f"{np.mean(add_B[mn][w]):9.1f}" for w in (1, 7, 30, 90)))

    print("\n  Table 2B: Distinct Services (Regime B: K=8 Cohort Means):")
    for dn in dist_methods_order:
        row_c = []
        for W in (7, 30, 90):
            arr = np.array(dist_B[(dn, W)])
            m_ar, m_am, m_sr, m_sm = np.mean(arr, axis=0)
            row_c.append(f"{m_ar:5.1f}({m_am:4.2f}%) | {m_sr:5.1f}({m_sm:4.2f}%)")
        print(f"  {dn:26s} | " + " | ".join(row_c))

    print("\n  Table 3B: Top-k Categories (Regime B: K=8 Cohort Means):")
    for tn in topk_methods_order:
        row_t = []
        for W in (7, 30, 90):
            arr = np.array(topk_B[(tn, W)])
            tr, nr, wm, am, rc = np.mean(arr, axis=0)
            row_t.append(f"{tr:5.1f}({nr:5.1f}) {wm:4.2f} {am:4.2f} {rc:5.1f}")
        print(f"  {tn:24s} | " + " | ".join(f"{c:>30s}" for c in row_t))

    # Paired 95% CIs & Holm-Bonferroni significance tests across K=8 cohorts
    print("\n  Paired Significance Tests across K=8 Disjoint Cohorts (df=7, Holm-Bonferroni):")
    tests = []
    # Additive comparisons
    for w in (30, 90):
        tests.append((f"Add {w}d RMSE: LB-BLT*[1/3] vs SDG-MH(C=50)", np.array(add_B["LB-BLT* [1/3 Eq]"][w]), np.array(add_B["SDG-MH (C=50)"][w])))
        tests.append((f"Add {w}d RMSE: LB-BLT*[1/3] vs LB-Daily*[1/3]", np.array(add_B["LB-BLT* [1/3 Eq]"][w]), np.array(add_B["LB-Daily* [1/3 Eq]"][w])))
        tests.append((f"Add {w}d RMSE: LB-BLT*[1/3] vs Banded-MF(b=8,a=0.25)", np.array(add_B["LB-BLT* [1/3 Eq]"][w]), np.array(add_B["Banded-MF (b=8, a=0.25)"][w])))
    # Distinct comparisons
    for W in (7, 30, 90):
        hyb_all_am = np.array([x[1] for x in dist_B[("Hybrid-AEE-Sqrt (H=455)", W)]])
        sdg_all_am = np.array([x[1] for x in dist_B[("SDG-MH-Periodic (7/7/30)", W)]])
        tests.append((f"Dist {W}d 0-Lag ActiveMAPE: HybAEE vs SDG-MH", hyb_all_am, sdg_all_am))
        if W in (30, 90):
            hyb_sun_am = np.array([x[3] for x in dist_B[("Hybrid-AEE-Sqrt (H=455)", W)]])
            sdg_sun_am = np.array([x[3] for x in dist_B[("SDG-MH-Periodic (7/7/30)", W)]])
            tests.append((f"Dist {W}d UTC-Sun ActiveMAPE: HybAEE vs SDG-MH", hyb_sun_am, sdg_sun_am))
            dai_all_am = np.array([x[1] for x in dist_B[("Daily-Snapshots (S=1)", W)]])
            tests.append((f"Dist {W}d 0-Lag ActiveMAPE: HybAEE vs DailySnap", hyb_all_am, dai_all_am))
    # Top-k comparisons
    for W in (30, 90):
        dtk_rm = np.array([x[0] for x in topk_B[("Daily-Topk (S=1)", W)]])
        sdg_rm = np.array([x[0] for x in topk_B[("SDG-MH-Topk (7/7/30)", W)]])
        htk_rm = np.array([x[0] for x in topk_B[("Hybrid-Topk-B4", W)]])
        tests.append((f"Topk {W}d RMSE: Daily-Topk vs SDG-MH-Topk", dtk_rm, sdg_rm))
        tests.append((f"Topk {W}d RMSE: Hybrid-Topk-B4 vs SDG-MH-Topk", htk_rm, sdg_rm))
        tests.append((f"Topk {W}d RMSE: Hybrid-Topk-B4 vs Daily-Topk", htk_rm, dtk_rm))

    raw_stats = [paired_ci_and_pval(a, b) for _, a, b in tests]
    holm_pvals = holm_bonferroni([s[3] for s in raw_stats])
    for (t_name, a, b), (md, lo, hi, rp), hp in zip(tests, raw_stats, holm_pvals):
        print(f"    {t_name:48s} | meanA={np.mean(a):7.2f} vs meanB={np.mean(b):7.2f} | "
              f"diff={md:+8.2f} 95%CI=[{lo:+7.2f},{hi:+7.2f}] | p_raw={rp:.3e}, p_Holm={hp:.3e}")

    # Steady-State [90..419] Check on Regime A Key Rows
    print("\n  [Steady-State [90..419] (330d Gap-Free Post-Outage) Key Check on Regime A (K=1)]:")
    m_sdg_ss = eval_additive_metrics(eval_unbucketed_daily_crn(clip_K1_50, sig_daily50), clip_K1_50, raw_K1, STEADY_SLICE)
    m_blt_ss = eval_additive_metrics(hat_blt_joint_A, best_cfg["yp_k1"], raw_K1, STEADY_SLICE)
    print(f"    Add 30d/90d: SDG-MH(C=50)={m_sdg_ss[30][0]:,.1f}/{m_sdg_ss[90][0]:,.1f} vs LB-BLT*(Joint)={m_blt_ss[30][0]:,.1f}/{m_blt_ss[90][0]:,.1f}")

    rss_final, peak_rss_final = get_process_rss_bytes()
    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_s = time.perf_counter() - t0_all
    print("\n" + "=" * 112)
    print(f"DONE in {total_s:.2f}s | PyPeak={peak_py/1e6:.1f} MB | Process RSS start={rss_start[0]/1e6:.1f} MB, final={rss_final/1e6:.1f} MB, PeakRSS={peak_rss_final/1e6:.1f} MB")
    print("=" * 112)


if __name__ == "__main__":
    main()
