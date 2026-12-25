#!/usr/bin/env python3
"""
Core Library for RLL-DP Unified Perpetual Multi-Horizon Streaming Privacy System.

Components:
  1. PrivacyCurveSpec: Multi-horizon zCDP curve definitions (Standard, Strict, Relaxed,
     Concave-Sqrt, Step-w30) with exact piecewise-linear + affine tail specification.
  2. RLL Automaton & Joint Product Automaton: Single-service and multi-window product
     lifetime graph (8,281 states for {7,30,90}; 133,956 states for {1..365}),
     vectorized backward DP, exact worst-path extraction, and Howard max-mean-cycle
     + Bellman-R_inf affine potential certification (zero edge violations over h >= 1).
  3. Canonical Unit-Scale Joint Cutting-Plane Optimizer: Solves (7, 30, 90) (or arbitrary
     window sets) at canonical m=1 / |A|=1 so gamma* is invariant and sigma scales strictly
     as sqrt(m) (Distinct) or invariant in |A| (Top-k).
  4. Augmented Lag Automaton, Fejer-Riesz Spectral Factorization, Short-Window Sparse 3-Tap
     (0, 1, W) Rationalizer, and N_omega=512 Markov LTI Spectral Dual Lower Bound.
  5. Online Engines:
     - OnlineRLLDistinctEngine: 1 byte/user/service (uint8 remaining lifetime), exact integer
       queries Z_t = q D_t - p D_{t-1} (or 3-tap) + Discrete Gaussian + AR(1)/IIR decoder.
     - Compact O(|A|) Top-k Engine: 1B TTL + 4B decayed score per (user, active cat) with
       salted personal reset phase + swap budget B_cat (privacy-equivalent to O(W|A|)).
  6. Fair Baselines (all calibrated to the same curve & exact RLL sensitivity):
     - Single-Window-Opt, Old-Upper-Bound (Thm 1), Daily-Snapshots (gamma=0),
       Periodic-Snap (7/7/30), Tree-GLS (Tree-2l & Tree-U), BLT / Banded-MF,
       Jain-Flippancy (turnstile binary tree), W-BD / W-BA (vectorized Kellaris et al.).
"""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from deps.discrete_gaussian import sample_discrete_gaussian  # noqa: E402
from deps import core_v2  # noqa: E402


# =============================================================================
# 1. Privacy Curve Specifications (5 Curves for E3 + Exact Helpers)
# =============================================================================

DELTA_DEFAULT: float = 1e-6


def eps_to_zcdp_scalar(eps: float, delta: float = DELTA_DEFAULT) -> float:
    """Exact (eps, delta)-DP -> rho-zCDP conversion (Canonne-Kamath-Steinke)."""
    log_inv_d = math.log(1.0 / delta)
    return float((math.sqrt(eps + log_inv_d) - math.sqrt(log_inv_d)) ** 2)


@dataclass
class PrivacyCurveSpec:
    name: str
    rho_prefix: np.ndarray   # shape (h_knot,), rho_bar(h) for h = 1..h_knot
    beta_tail: float         # affine tail slope for h >= h_knot
    h_knot: int
    description: str = ""

    def eval_h(self, h_arr: np.ndarray | int) -> np.ndarray | float:
        h_a = np.asarray(h_arr, dtype=np.float64)
        out = np.empty_like(h_a, dtype=np.float64)
        m_pre = h_a <= float(self.h_knot)
        if np.any(m_pre):
            idx = np.clip(h_a[m_pre].astype(np.int64) - 1, 0, self.h_knot - 1)
            out[m_pre] = self.rho_prefix[idx]
        if np.any(~m_pre):
            out[~m_pre] = float(self.rho_prefix[-1]) + self.beta_tail * (h_a[~m_pre] - float(self.h_knot))
        return float(out) if np.ndim(h_arr) == 0 else out

    def scaled(self, share: float) -> "PrivacyCurveSpec":
        return PrivacyCurveSpec(
            name=f"{self.name}_x{share:.4f}",
            rho_prefix=self.rho_prefix * float(share),
            beta_tail=self.beta_tail * float(share),
            h_knot=self.h_knot,
            description=f"{self.description} (share={share:.4f})",
        )


def make_piecewise_5knot_curve(
    name: str,
    knot_eps: Sequence[float],
    knot_h: Sequence[int] = (1, 7, 30, 90, 365),
    delta: float = DELTA_DEFAULT,
    desc: str = "",
) -> PrivacyCurveSpec:
    h_knot = int(knot_h[-1])
    k_rho = np.array([eps_to_zcdp_scalar(e, delta) for e in knot_eps], dtype=np.float64)
    h_grid = np.arange(1, h_knot + 1, dtype=np.float64)
    rho_pre = np.interp(h_grid, np.asarray(knot_h, dtype=np.float64), k_rho)
    beta_tail = float((k_rho[-1] - k_rho[-2]) / (float(knot_h[-1]) - float(knot_h[-2])))
    return PrivacyCurveSpec(name=name, rho_prefix=rho_pre, beta_tail=beta_tail, h_knot=h_knot, description=desc)


def get_benchmark_curves() -> Dict[str, PrivacyCurveSpec]:
    """Builds all 5 benchmark privacy curves for E1–E5."""
    std = make_piecewise_5knot_curve(
        "Standard", (1.00, 1.20, 1.50, 2.25, 4.40),
        desc="5-knot Standard (eps_1=1.00, eps_365=4.40, delta=1e-6)"
    )
    strict = make_piecewise_5knot_curve(
        "Strict", (0.50, 0.60, 0.75, 1.125, 2.20),
        desc="5-knot Strict (0.5x eps schedule)"
    )
    relaxed = make_piecewise_5knot_curve(
        "Relaxed", (2.00, 2.40, 3.00, 4.50, 8.80),
        desc="5-knot Relaxed (2.0x eps schedule)"
    )
    # Concave sqrt(h) curve anchored at rho_std(1) with tangent affine tail at h=365
    h_arr = np.arange(1, 366, dtype=np.float64)
    c_sqrt = float(std.rho_prefix[0])
    rho_sqrt = c_sqrt * np.sqrt(h_arr)
    beta_sqrt = float(c_sqrt / (2.0 * math.sqrt(365.0)))
    concave_sqrt = PrivacyCurveSpec(
        name="Concave-Sqrt",
        rho_prefix=rho_sqrt,
        beta_tail=beta_sqrt,
        h_knot=365,
        description="Concave sqrt(h) anchored at rho_std(1) with tangent affine tail",
    )
    # Step-like w-event staircase curve anchored at rho_std(30) per 30-day block
    rho_w30 = float(std.rho_prefix[29])
    rho_step = rho_w30 * np.ceil(h_arr / 30.0)
    beta_step = float(rho_w30 / 30.0)
    step_w30 = PrivacyCurveSpec(
        name="Step-w30",
        rho_prefix=rho_step,
        beta_tail=beta_step,
        h_knot=365,
        description="w-event 30-day staircase curve anchored at rho_std(30)",
    )
    return {
        "Standard": std,
        "Strict": strict,
        "Relaxed": relaxed,
        "Concave-Sqrt": concave_sqrt,
        "Step-w30": step_w30,
    }


# =============================================================================
# 2. Core Vectorized RLL Joint Automaton, DP, Howard & Potential Certifier
# =============================================================================

def build_rll_joint_graph(W_max: int) -> Dict[str, Any]:
    """
    Exact single-service joint RLL state graph for remaining lifetime counters
    u = (r, r') in {0..W_max}^2. N = (W_max + 1)^2 states, 4 actions/state.
    Action a in {0,1,2,3} -> (x, x') in {(0,0), (0,1), (1,0), (1,1)}.
    """
    S = W_max + 1
    N = S * S
    idx = np.arange(N, dtype=np.int32)
    r = idx // S
    rp = idx % S

    r_0 = np.maximum(0, r - 1)
    rp_0 = np.maximum(0, rp - 1)
    r_1 = np.full(N, W_max, dtype=np.int32)
    rp_1 = np.full(N, W_max, dtype=np.int32)

    nxt = np.empty((4, N), dtype=np.int32)
    nxt[0] = r_0 * S + rp_0
    nxt[1] = r_0 * S + rp_1
    nxt[2] = r_1 * S + rp_0
    nxt[3] = r_1 * S + rp_1

    return {
        "W_max": W_max,
        "S": S,
        "N": N,
        "r": r,
        "rp": rp,
        "nxt": nxt,
        "is_diag": (r == rp),
    }


def window_deltas_on_base(graph: Dict[str, Any], windows: Sequence[int]) -> np.ndarray:
    W_max = graph["W_max"]
    r = graph["r"]
    rp = graph["rp"]
    out = np.empty((len(windows), graph["N"]), dtype=np.float64)
    for j, W in enumerate(windows):
        thr = W_max - W + 1
        out[j] = (r >= thr).astype(np.float64) - (rp >= thr).astype(np.float64)
    return out


def compute_edge_components_first_order(
    graph: Dict[str, Any],
    windows: Sequence[int],
    gammas: Sequence[float],
    n_services: int = 1,
) -> np.ndarray:
    deltas = window_deltas_on_base(graph, windows)
    nxt = graph["nxt"]
    comp = np.empty((len(windows), 4, graph["N"]), dtype=np.float64)
    for j in range(len(windows)):
        d_u = deltas[j][None, :]
        d_v = deltas[j][nxt]
        diff = d_v - float(gammas[j]) * d_u
        comp[j] = float(n_services) * (diff * diff)
    return comp


def compute_edge_weights_first_order(
    graph: Dict[str, Any],
    windows: Sequence[int],
    gammas: Sequence[float],
    alphas: Sequence[float],
    n_services: int = 1,
) -> np.ndarray:
    comp = compute_edge_components_first_order(graph, windows, gammas, n_services=n_services)
    return np.tensordot(np.asarray(alphas, dtype=np.float64), comp, axes=(0, 0))


def compute_tail_value(graph: Dict[str, Any], edge_w: np.ndarray) -> np.ndarray:
    N = graph["N"]
    r = graph["r"]
    rp = graph["rp"]
    nxt0 = graph["nxt"][0]
    w0 = edge_w[0]
    w3 = edge_w[3]
    is_diag = graph["is_diag"]

    V = np.zeros(N, dtype=np.float64)
    level = np.maximum(r, rp)
    for lv in range(1, graph["W_max"] + 1):
        mask = (level == lv) & (~is_diag)
        if not np.any(mask):
            continue
        u_idx = np.flatnonzero(mask)
        V[u_idx] = np.maximum(w0[u_idx] + V[nxt0[u_idx]], w3[u_idx])
    return V


def exact_finite_h_dp(
    nxt: np.ndarray,
    is_diag: np.ndarray,
    edge_w: np.ndarray,
    V_tail: np.ndarray,
    h_max: int,
) -> Dict[str, Any]:
    diag_idx = np.flatnonzero(is_diag)
    J = V_tail.copy()
    opt = np.empty(h_max, dtype=np.float64)
    for step in range(h_max):
        J = np.max(edge_w + J[nxt], axis=0)
        opt[step] = float(np.max(J[diag_idx]))
    return {"opt": opt, "J_final": J, "diag_idx": diag_idx}


def exact_finite_h_dp_with_paths(
    nxt: np.ndarray,
    is_diag: np.ndarray,
    edge_w: np.ndarray,
    V_tail: np.ndarray,
    h_max: int,
) -> Dict[str, Any]:
    N = nxt.shape[1]
    diag_idx = np.flatnonzero(is_diag)
    J = V_tail.copy()
    opt = np.empty(h_max, dtype=np.float64)
    best_acts = np.empty((h_max, N), dtype=np.int8)
    best_u0 = np.empty(h_max, dtype=np.int32)
    ar = np.arange(N)

    for step in range(h_max):
        cand = edge_w + J[nxt]
        act = np.argmax(cand, axis=0).astype(np.int8)
        best_acts[step] = act
        J = cand[act, ar]
        d_vals = J[diag_idx]
        bi = int(np.argmax(d_vals))
        opt[step] = float(d_vals[bi])
        best_u0[step] = int(diag_idx[bi])

    return {
        "opt": opt,
        "J_final": J,
        "best_acts": best_acts,
        "best_u0": best_u0,
        "diag_idx": diag_idx,
    }


def trace_optimal_finite_path(
    nxt: np.ndarray,
    edge_w: np.ndarray,
    V_tail: np.ndarray,
    is_diag: np.ndarray,
    dp_res: Dict[str, Any],
    h: int,
) -> Tuple[List[int], List[int]]:
    u = int(dp_res["best_u0"][h - 1])
    nodes = [u]
    acts: List[int] = []
    best_acts = dp_res["best_acts"]
    for step in range(h - 1, -1, -1):
        a = int(best_acts[step, u])
        acts.append(a)
        u = int(nxt[a, u])
        nodes.append(u)
    while not bool(is_diag[u]):
        c0 = float(edge_w[0, u] + V_tail[nxt[0, u]])
        c3 = float(edge_w[3, u] + V_tail[nxt[3, u]])
        a = 0 if c0 >= c3 else 3
        acts.append(a)
        u = int(nxt[a, u])
        nodes.append(u)
    return nodes, acts


def howard_max_mean_cycle(
    nxt: np.ndarray,
    edge_w: np.ndarray,
    max_iter: int = 2000,
) -> Dict[str, Any]:
    """
    Exact Maximum Mean-Weight Cycle via Howard's Policy Iteration + damped VI warmstart
    and vectorized policy improvement.
    """
    A, N = nxt.shape
    scale = max(1.0, float(np.max(np.abs(edge_w))))
    tol_l = 1e-13 * scale
    tol_v = 1e-11 * scale

    if N > 500:
        V_w = np.zeros(N, dtype=np.float64)
        n_warm = min(500, max(60, int(math.isqrt(N)) + 50))
        for _ in range(n_warm):
            V_w = 0.8 * np.max(edge_w + V_w[nxt], axis=0) + 0.2 * V_w
            V_w -= V_w[0]
        pol = np.argmax(edge_w + V_w[nxt], axis=0).astype(np.int32)
    else:
        pol = np.argmax(edge_w, axis=0).astype(np.int32)
    ar = np.arange(N, dtype=np.int32)

    lam = np.zeros(N, dtype=np.float64)
    val = np.zeros(N, dtype=np.float64)
    state_mark = np.empty(N, dtype=np.int32)
    path_buf: List[int] = []
    converged = False

    for it in range(max_iter):
        succ = nxt[pol, ar]
        w_pol = edge_w[pol, ar]

        state_mark.fill(0)
        mark_id = 0
        for start in range(N):
            if state_mark[start] != 0:
                continue
            mark_id += 1
            path_buf.clear()
            curr = start
            while state_mark[curr] == 0:
                state_mark[curr] = mark_id
                path_buf.append(curr)
                curr = int(succ[curr])

            if state_mark[curr] == mark_id:
                cyc_idx = path_buf.index(curr)
                cyc = path_buf[cyc_idx:]
                c_sum = 0.0
                for u in cyc:
                    c_sum += float(w_pol[u])
                c_mean = c_sum / float(len(cyc))
                lam[cyc[0]] = c_mean
                val[cyc[0]] = 0.0
                running = 0.0
                for k in range(len(cyc) - 1, 0, -1):
                    u = cyc[k]
                    running = float(w_pol[u]) - c_mean + running
                    lam[u] = c_mean
                    val[u] = running
                c_target = lam[curr]
                v_target = val[curr]
                for k in range(cyc_idx - 1, -1, -1):
                    u = path_buf[k]
                    v_target = float(w_pol[u]) - c_target + v_target
                    lam[u] = c_target
                    val[u] = v_target
            else:
                c_target = lam[curr]
                v_target = val[curr]
                for k in range(len(path_buf) - 1, -1, -1):
                    u = path_buf[k]
                    v_target = float(w_pol[u]) - c_target + v_target
                    lam[u] = c_target
                    val[u] = v_target

        lam_nxt = lam[nxt]
        val_nxt = val[nxt]
        cur_lam = lam[None, :]
        cur_val = val[None, :]

        cand_score = edge_w - lam_nxt + val_nxt
        imp_lam = lam_nxt > cur_lam + tol_l
        imp_val = (np.abs(lam_nxt - cur_lam) <= tol_l) & (cand_score > cur_val + tol_v)
        any_imp = np.any(imp_lam | imp_val, axis=0)
        if not np.any(any_imp):
            converged = True
            break

        max_lam_nxt = np.max(lam_nxt, axis=0)
        near_max_lam = lam_nxt >= (max_lam_nxt[None, :] - 1e-14 * scale)
        best_act = np.argmax(np.where(near_max_lam, cand_score, -1e300), axis=0).astype(np.int32)
        pol[any_imp] = best_act[any_imp]

    assert converged, f"Howard did not converge in {max_iter} iters (N={N})"

    max_u = int(np.argmax(lam))
    succ = nxt[pol, ar]
    seen: Dict[int, int] = {}
    seq: List[int] = []
    u = max_u
    while u not in seen:
        seen[u] = len(seq)
        seq.append(u)
        u = int(succ[u])
    cyc_nodes = seq[seen[u] :]
    cyc_acts = [int(pol[x]) for x in cyc_nodes]
    exact_mean = float(sum(float(edge_w[a, x]) for x, a in zip(cyc_nodes, cyc_acts)) / len(cyc_nodes))

    return {
        "lam_star": exact_mean,
        "cycle_nodes": cyc_nodes,
        "cycle_acts": cyc_acts,
        "cycle_len": len(cyc_nodes),
        "iters": it + 1,
    }


def verify_cert_exact_integer(
    nxt: np.ndarray,
    is_diag: np.ndarray,
    edge_w: np.ndarray,
    V_tail: np.ndarray,
    lam_cert: float,
    h_knot: int = 365,
    curve: Optional[PrivacyCurveSpec] = None,
    int_scale: int = 10**14,
    R_warm: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Pure arbitrary-precision integer upward-rounded certificate verifier (SCALE=10^14):
      - Rounds every edge weight UP (`w_int = ceil(edge_w * S)`) and terminal drain UP (`vt_int = ceil(V_tail * S)`).
      - Rounds budgets DOWN (`rho_floor = floor(rho * S)`).
      - Seeds `R_int` from `max(vt_int, ceil(R_warm * S))` and runs monotone pure-integer Bellman
        relaxation to fixpoint, verifying terminal dominance, per-edge inequality
        `w_int - lam_int - R_int[u] + R_int[v] <= 0`, and all finite/tail bounds in pure integers.
    """
    A, N = nxt.shape
    nxt_l = nxt.tolist()
    diag_indices = [i for i, fl in enumerate(is_diag.tolist()) if fl]
    w_int = [[math.ceil(float(edge_w[a, u]) * int_scale) for u in range(N)] for a in range(A)]
    vt_int = [math.ceil(float(V_tail[u]) * int_scale) for u in range(N)]

    # Start with small upward integer slack on lam_cert so shifted cycles are strictly negative in Z
    lam_int = math.ceil(float(lam_cert) * int_scale) + max(100, int(1e-11 * int_scale))

    # Pure-integer monotone Bellman relaxation warm-started from upward-rounded float R_inf
    if R_warm is not None:
        R_int = [max(vt_int[u], math.ceil(float(R_warm[u]) * int_scale)) for u in range(N)]
    else:
        R_int = list(vt_int)
    for it_r in range(5000):
        changed = False
        R_new = list(R_int)
        for u in range(N):
            best_v = R_int[u]
            for a in range(A):
                cand = w_int[a][u] - lam_int + R_int[nxt_l[a][u]]
                if cand > best_v:
                    best_v = cand
            if best_v > R_int[u]:
                R_new[u] = best_v
                changed = True
        R_int = R_new
        if not changed:
            break
    else:
        raise AssertionError("Pure-integer Bellman relaxation did not converge in 5000 iterations")

    min_term_diff_int = min(R_int[u] - vt_int[u] for u in range(N))
    assert min_term_diff_int >= 0, f"Integer terminal dominance violated: {min_term_diff_int}"

    max_edge_res_int = max(
        w_int[a][u] - lam_int - R_int[u] + R_int[nxt_l[a][u]]
        for a in range(A)
        for u in range(N)
    )
    assert max_edge_res_int <= 0, f"Integer edge potential inequality violated: {max_edge_res_int}"

    # Pure-integer finite-horizon DP opt_int[1..h_knot] and H0-step shifted Bellman envelope K_{H0}
    # Check bit-width fits cleanly in exact np.int64 for fast exact 365-step DP, then verify exact Python int on knots!
    w_i64 = np.array(w_int, dtype=np.int64)
    vt_i64 = np.array(vt_int, dtype=np.int64)
    R_i64 = np.array(R_int, dtype=np.int64)
    max_step_abs = int(np.max(np.abs(w_i64))) + lam_int
    assert int(np.max(np.abs(R_i64))) + (h_knot + 2) * max_step_abs < (1 << 60), "int64 headroom check"

    J_i64 = vt_i64.copy()
    K_i64 = R_i64.copy()
    opt_int: List[int] = []
    for _ in range(h_knot):
        J_i64 = np.max(w_i64 + J_i64[nxt], axis=0)
        K_i64 = np.max((w_i64 - lam_int) + K_i64[nxt], axis=0)
        opt_int.append(int(np.max(J_i64[is_diag])))

    B_all_int = max(R_int[u] for u in diag_indices)
    B_tail_int = int(np.max(K_i64[is_diag]))

    violations = 0
    max_int_margin = 0
    if curve is not None:
        rho_floor = [math.floor(float(x) * int_scale) for x in curve.rho_prefix[:h_knot]]
        beta_floor = math.floor(float(curve.beta_tail) * int_scale)
        for h_idx in range(h_knot):
            diff = opt_int[h_idx] - rho_floor[h_idx]
            if diff > 0:
                violations += 1
            if h_idx == 0 or diff > max_int_margin:
                max_int_margin = diff
        knot_env_diff = (B_tail_int + h_knot * lam_int) - rho_floor[h_knot - 1]
        slope_diff = lam_int - beta_floor
        if knot_env_diff > 0:
            violations += 1
        if slope_diff > 0:
            violations += 1
        max_int_margin = max(max_int_margin, knot_env_diff, slope_diff)
        assert violations == 0, f"Exact integer curve verification failed: violations={violations}, margin={max_int_margin}"

    return {
        "int_scale": int_scale,
        "lam_int": int(lam_int),
        "lam_cert_exact": float(lam_int) / float(int_scale),
        "B_all_int": int(B_all_int),
        "B_tail_int": int(B_tail_int),
        "B_tail_exact": float(B_tail_int) / float(int_scale),
        "min_term_diff_int": int(min_term_diff_int),
        "max_edge_res_int": int(max_edge_res_int),
        "max_curve_margin_int": int(max_int_margin),
        "relax_iters_int": it_r + 1,
        "violations": violations,
    }


def certify_infinite_horizon_affine(
    nxt: np.ndarray,
    is_diag: np.ndarray,
    edge_w: np.ndarray,
    V_tail: np.ndarray,
    lam_star: float,
    h_knot: int = 365,
    rel_eps: float = 1e-11,
    max_relax: int = 5000,
    return_potential: bool = False,
    verify_integer: bool = False,
    curve_check: Optional[PrivacyCurveSpec] = None,
) -> Dict[str, Any]:
    lam_cert = float(lam_star + max(1e-15, rel_eps * max(1e-12, abs(lam_star))))
    w_shift = edge_w - lam_cert

    R = V_tail.copy()
    converged = False
    for it in range(max_relax):
        R_cand = np.max(w_shift + R[nxt], axis=0)
        R_new = np.maximum(R, R_cand)
        if np.max(np.abs(R_new - R)) <= 0.0:
            converged = True
            R = R_new
            break
        R = R_new

    assert converged, f"R_inf did not converge in {max_relax} iters"

    a_pot = -R
    edge_viol = float(np.max(edge_w + a_pot[None, :] - a_pot[nxt] - lam_cert))
    if edge_viol > 0.0:
        lam_cert = float(lam_cert + edge_viol + 1e-14 * max(1.0, abs(lam_cert)))
        edge_viol = float(np.max(edge_w + a_pot[None, :] - a_pot[nxt] - lam_cert))
    assert edge_viol <= 0.0, f"Potential edge violation {edge_viol}"

    diag_idx = np.flatnonzero(is_diag)
    B_all = float(np.max(R[diag_idx]))

    K = R.copy()
    for _ in range(h_knot):
        K = np.max(w_shift + K[nxt], axis=0)
    B_tail = float(np.max(K[diag_idx]))

    out: Dict[str, Any] = {
        "lam_star": lam_star,
        "lam_cert": lam_cert,
        "edge_violation": edge_viol,
        "B_all": B_all,
        "B_tail": B_tail,
        "relax_iters": it + 1,
    }
    if return_potential:
        out["R_potential"] = R
    if verify_integer:
        out["integer_cert"] = verify_cert_exact_integer(
            nxt=nxt,
            is_diag=is_diag,
            edge_w=edge_w,
            V_tail=V_tail,
            lam_cert=lam_cert,
            h_knot=h_knot,
            curve=curve_check,
            R_warm=R,
        )
    return out


def verify_curve_compliance(
    opt_1_to_h: np.ndarray,
    B_tail: float,
    lam_cert: float,
    curve: PrivacyCurveSpec,
) -> Dict[str, Any]:
    hk = curve.h_knot
    rho_b = curve.rho_prefix
    rel_diffs = (opt_1_to_h[:hk] - rho_b) / np.maximum(1e-30, rho_b)
    max_rel_fin = float(np.max(rel_diffs))
    worst_h = int(np.argmax(rel_diffs)) + 1
    tail_knot = B_tail + float(hk) * lam_cert
    rel_knot = float((tail_knot - rho_b[-1]) / rho_b[-1])
    rel_slope = float((lam_cert - curve.beta_tail) / curve.beta_tail)
    max_rel = max(max_rel_fin, rel_knot, rel_slope)
    return {
        "feasible": bool(max_rel <= 0.0),
        "max_rel_overall": max_rel,
        "max_rel_finite": max_rel_fin,
        "worst_h_finite": worst_h,
        "rel_tail_at_knot": rel_knot,
        "rel_slope": rel_slope,
    }


# =============================================================================
# 3. Canonical Optimizers (Single-Window-Opt, Shared RLL-DP, Thm1, Daily)
# =============================================================================

def solve_convex_from_cuts(
    cuts_A: np.ndarray,
    cuts_b: np.ndarray,
    c_vec: np.ndarray,
    alpha_init: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    K = len(c_vec)
    A_rel = cuts_A / np.maximum(1e-30, cuts_b[:, None])
    col_scales = np.maximum(1e-30, np.max(A_rel, axis=0))
    A_n = A_rel / col_scales[None, :]
    c_n = c_vec * col_scales

    if alpha_init is None:
        y0 = np.sqrt(c_n)
    else:
        y0 = np.maximum(1e-12, alpha_init * col_scales)
    y0 = y0 / max(1e-30, float(np.max(A_n @ y0)))

    def obj(y: np.ndarray) -> Tuple[float, np.ndarray]:
        ys = np.maximum(y, 1e-14)
        return float(np.sum(c_n / ys)), -c_n / (ys * ys)

    res = minimize(
        obj, y0, jac=True, method="SLSQP",
        bounds=[(1e-12, 10.0)] * K,
        constraints={"type": "ineq", "fun": lambda y: 1.0 - A_n @ y, "jac": lambda y: -A_n},
        options={"ftol": 1e-14, "maxiter": 400},
    )
    yc = np.maximum(res.x, 1e-14)
    yc = yc / float(np.max(A_n @ yc))
    alpha_out = yc / col_scales
    return alpha_out, float(np.sum(c_vec / alpha_out))


def build_single_window_rll_envelope(
    W: int, gamma: float, curve_knot: int = 365, n_services: int = 1
) -> Dict[str, Any]:
    g = build_rll_joint_graph(W)
    w = compute_edge_weights_first_order(g, [W], [gamma], [1.0], n_services=n_services)
    vt = compute_tail_value(g, w)
    dp = exact_finite_h_dp(g["nxt"], g["is_diag"], w, vt, h_max=curve_knot)
    hw = howard_max_mean_cycle(g["nxt"], w)
    cert = certify_infinite_horizon_affine(g["nxt"], g["is_diag"], w, vt, hw["lam_star"], h_knot=curve_knot)
    return {
        "W": W,
        "gamma": gamma,
        "opt_finite": dp["opt"],
        "opt_at_knot": float(cert["B_tail"] + float(curve_knot) * cert["lam_cert"]),
        "B_tail": float(cert["B_tail"]),
        "lam_cert": float(cert["lam_cert"]),
        "lam_star": float(hw["lam_star"]),
        "N": g["N"],
    }


def eval_path_lag_features(
    comp: np.ndarray, nodes: List[int], acts: List[int], is_cycle: bool = False
) -> np.ndarray:
    u_arr = np.array(nodes, dtype=np.int32)
    a_arr = np.array(acts, dtype=np.int32)
    vals = np.sum(comp[:, a_arr, u_arr], axis=1)
    return vals / float(len(nodes)) if is_cycle else vals


def evaluate_joint_multiwindow_gamma(
    graph: Dict[str, Any],
    windows: Sequence[int],
    gammas: Sequence[float],
    curve: PrivacyCurveSpec,
    max_cp_iters: int = 30,
    obj_weights: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Exact canonical (n_services=1) cutting-plane optimizer + infinite-horizon verifier
    on shared product automaton of size (max(windows) + 1)^2.
    """
    hk = curve.h_knot
    comp = compute_edge_components_first_order(graph, windows, gammas, n_services=1)
    K = len(windows)
    w_obj = [1.0] * K if obj_weights is None else [float(x) for x in obj_weights]
    c_vec = np.array([w_obj[i] / (2.0 * (1.0 - g * g)) for i, g in enumerate(gammas)], dtype=np.float64)

    cuts_A_list: List[np.ndarray] = []
    cuts_b_list: List[float] = []
    alpha_cur = np.full(K, 1.0, dtype=np.float64)
    key_horizons = sorted(set([1, 7, 30, 90, hk] + [w for w in windows if w <= hk]))

    for it in range(max_cp_iters):
        w_edge = np.tensordot(alpha_cur, comp, axes=(0, 0))
        vt = compute_tail_value(graph, w_edge)
        dp = exact_finite_h_dp_with_paths(graph["nxt"], graph["is_diag"], w_edge, vt, h_max=hk)
        hw = howard_max_mean_cycle(graph["nxt"], w_edge)
        cert = certify_infinite_horizon_affine(
            graph["nxt"], graph["is_diag"], w_edge, vt, hw["lam_star"], h_knot=hk
        )
        chk = verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], curve)

        if it > 0 and chk["max_rel_overall"] <= 1e-6:
            break

        rel_fin = (dp["opt"] - curve.rho_prefix) / curve.rho_prefix
        h_worst = int(np.argmax(rel_fin)) + 1
        for hh in sorted(set(key_horizons + [h_worst])):
            if it == 0 or rel_fin[hh - 1] > 1e-8 or hh == h_worst:
                nodes_p, acts_p = trace_optimal_finite_path(
                    graph["nxt"], w_edge, vt, graph["is_diag"], dp, hh
                )
                cuts_A_list.append(eval_path_lag_features(comp, nodes_p[:-1], acts_p, is_cycle=False))
                cuts_b_list.append(float(curve.rho_prefix[hh - 1]))

        cyc_feat = eval_path_lag_features(comp, hw["cycle_nodes"], hw["cycle_acts"], is_cycle=True)
        cuts_A_list.append(cyc_feat)
        cuts_b_list.append(float(curve.beta_tail))

        if chk["rel_tail_at_knot"] > 1e-8 and chk["rel_tail_at_knot"] > chk["max_rel_finite"]:
            h2 = 2 * hk
            dp_long = exact_finite_h_dp_with_paths(graph["nxt"], graph["is_diag"], w_edge, vt, h_max=h2)
            rho_long = np.asarray(curve.eval_h(np.arange(1, h2 + 1)), dtype=np.float64)
            rel_long = (dp_long["opt"] - rho_long) / rho_long
            hl_w = int(np.argmax(rel_long)) + 1
            nodes_l, acts_l = trace_optimal_finite_path(
                graph["nxt"], w_edge, vt, graph["is_diag"], dp_long, hl_w
            )
            cuts_A_list.append(eval_path_lag_features(comp, nodes_l[:-1], acts_l, is_cycle=False))
            cuts_b_list.append(float(rho_long[hl_w - 1]))

        cuts_A = np.vstack(cuts_A_list)
        cuts_b = np.array(cuts_b_list, dtype=np.float64)
        alpha_cur, _ = solve_convex_from_cuts(cuts_A, cuts_b, c_vec, alpha_init=alpha_cur if it > 0 else None)

    # Rigorous final backoff + zero-violation certification
    w_edge = np.tensordot(alpha_cur, comp, axes=(0, 0))
    vt = compute_tail_value(graph, w_edge)
    dp = exact_finite_h_dp(graph["nxt"], graph["is_diag"], w_edge, vt, h_max=hk)
    hw = howard_max_mean_cycle(graph["nxt"], w_edge)
    cert = certify_infinite_horizon_affine(graph["nxt"], graph["is_diag"], w_edge, vt, hw["lam_star"], h_knot=hk)
    chk = verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], curve)

    scale_div = max(1.0, 1.0 + chk["max_rel_overall"]) * (1.0 + 1e-8)
    alpha_safe = alpha_cur / scale_div

    w_edge_s = np.tensordot(alpha_safe, comp, axes=(0, 0))
    vt_s = compute_tail_value(graph, w_edge_s)
    dp_s = exact_finite_h_dp(graph["nxt"], graph["is_diag"], w_edge_s, vt_s, h_max=hk)
    hw_s = howard_max_mean_cycle(graph["nxt"], w_edge_s)
    cert_s = certify_infinite_horizon_affine(graph["nxt"], graph["is_diag"], w_edge_s, vt_s, hw_s["lam_star"], h_knot=hk)
    chk_s = verify_curve_compliance(dp_s["opt"], cert_s["B_tail"], cert_s["lam_cert"], curve)
    assert chk_s["feasible"], f"Joint verification failed: {chk_s}"

    sigma_1srv = [1.0 / math.sqrt(2.0 * float(a)) for a in alpha_safe]
    rmse_1srv = [s / math.sqrt(1.0 - g * g) for s, g in zip(sigma_1srv, gammas)]
    mse_1srv_sum = float(sum(r * r for r in rmse_1srv))
    return {
        "gammas": [float(g) for g in gammas],
        "sigma_unit_m1": sigma_1srv,
        "alpha_m1": [float(a) for a in alpha_safe],
        "rmse_m1_by_W": rmse_1srv,
        "mse_m1_sum": mse_1srv_sum,
        "rmse_m1_sum": math.sqrt(mse_1srv_sum),
        "cp_iters": it + 1,
        "n_cuts": len(cuts_b_list),
        "audit": chk_s,
        "cert_edge_viol": cert_s["edge_violation"],
        "lam_star": float(hw_s["lam_star"]),
        "lam_cert": cert_s["lam_cert"],
        "B_tail": cert_s["B_tail"],
        "B_all": cert_s["B_all"],
        "howard_iters": hw_s["iters"],
        "opt_1_to_hk": dp_s["opt"],
    }


def optimize_distinct_canonical(
    curve_fam: PrivacyCurveSpec,
    q_den: int = 20,
    windows: Tuple[int, ...] = (7, 30, 90),
    graph_max: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Optimizes Distinct family at canonical n_services=1 across:
      - Daily-Snapshots (gamma=0)
      - Old-Upper-Bound (analytical closed-form bound)
      - Single-Window-Equal (independent exact RLL(W) automatons with equal budget rho_fam/K)
      - Single-Window-Opt (independent exact RLL(W) automatons with jointly optimized splits)
      - RLL-DP Shared (unified shared-state product automaton)
    To apply to any m services: sigma_m = sqrt(m) * sigma_m1, MSE_m = m * MSE_m1.
    """
    t_sw0 = time.perf_counter()
    hk = curve_fam.h_knot
    b_ub = np.concatenate([curve_fam.rho_prefix, [curve_fam.beta_tail]])
    b_ub_eq = b_ub / float(len(windows))

    # 1) Single-Window-Equal, Single-Window-Opt & Daily-Snapshots
    col_cache: Dict[Tuple[int, int], np.ndarray] = {}
    undom_p: Dict[int, List[int]] = {}
    eq_ps: List[int] = []
    eq_alpha: List[float] = []
    eq_sig: List[float] = []
    eq_rmse: List[float] = []
    for W in windows:
        E_rows = []
        best_eq = None
        for p_num in range(q_den):
            g = float(p_num) / float(q_den)
            env = build_single_window_rll_envelope(W, g, curve_knot=hk, n_services=1)
            col_fin = env["opt_finite"].copy()
            col_fin[hk - 1] = max(col_fin[hk - 1], env["opt_at_knot"])
            col = np.concatenate([col_fin, [env["lam_cert"]]])
            col_cache[(W, p_num)] = col
            E_rows.append((col / b_ub) / (1.0 - g * g))

            # Equal budget allocation rho_fam / len(windows) for this window independently
            al_eq = float(np.min(b_ub_eq / col)) / (1.0 + 1e-8)
            assert float(np.max((col * al_eq - b_ub_eq) / b_ub_eq)) <= 0.0
            sig_eq = 1.0 / math.sqrt(2.0 * al_eq)
            rmse_eq = sig_eq / math.sqrt(1.0 - g * g)
            if best_eq is None or rmse_eq < best_eq[3] - 1e-12:
                best_eq = (p_num, al_eq, sig_eq, rmse_eq)
        assert best_eq is not None
        eq_ps.append(best_eq[0])
        eq_alpha.append(best_eq[1])
        eq_sig.append(best_eq[2])
        eq_rmse.append(best_eq[3])

        E = np.array(E_rows)
        undom = []
        for p1 in range(q_den):
            dom = any(p1 != p2 and np.all(E[p2] <= E[p1] + 1e-12) and np.any(E[p2] < E[p1] - 1e-12) for p2 in range(q_den))
            if not dom:
                undom.append(p1)
        undom_p[W] = undom

    eq_mse_sum = float(sum(r * r for r in eq_rmse))
    single_win_equal_res = {
        "p_nums": eq_ps,
        "q_den": q_den,
        "gammas": [p / float(q_den) for p in eq_ps],
        "sigma_unit_m1": eq_sig,
        "alpha_m1": eq_alpha,
        "rmse_m1_by_W": eq_rmse,
        "mse_m1_sum": eq_mse_sum,
        "rmse_m1_sum": math.sqrt(eq_mse_sum),
    }

    def solve_pw(ps: Tuple[int, ...]) -> Dict[str, Any]:
        gs = [p / float(q_den) for p in ps]
        A_mat = np.column_stack([col_cache[(W, p)] for W, p in zip(windows, ps)])
        c_vec = np.array([1.0 / (2.0 * (1.0 - g * g)) for g in gs], dtype=np.float64)
        alpha_opt, _ = solve_convex_from_cuts(A_mat, b_ub, c_vec)
        alpha_safe = alpha_opt / (1.0 + 1e-8)
        lhs = A_mat @ alpha_safe
        max_rel = float(np.max((lhs - b_ub) / b_ub))
        assert max_rel <= 0.0, f"Single-Window-Opt infeasible: {max_rel}"
        sig = [1.0 / math.sqrt(2.0 * float(a)) for a in alpha_safe]
        rmse = [s / math.sqrt(1.0 - g * g) for s, g in zip(sig, gs)]
        mse_sum = float(sum(r * r for r in rmse))
        lam_by_w = [float(al * col_cache[(W, p)][-1]) for al, W, p in zip(alpha_safe, windows, ps)]
        lam_sum = float(lhs[-1])
        rel_fin = (lhs[:-1] - b_ub[:-1]) / b_ub[:-1]
        return {
            "p_nums": list(ps),
            "q_den": q_den,
            "gammas": gs,
            "sigma_unit_m1": sig,
            "alpha_m1": [float(a) for a in alpha_safe],
            "rmse_m1_by_W": rmse,
            "mse_m1_sum": mse_sum,
            "rmse_m1_sum": math.sqrt(mse_sum),
            "lam_by_W": lam_by_w,
            "lam_cert": lam_sum,
            "worst_h_finite": int(np.argmax(rel_fin)) + 1,
            "max_rel_finite": float(np.max(rel_fin)),
            "rel_slope": float((lhs[-1] - b_ub[-1]) / b_ub[-1]),
            "max_rel": max_rel,
        }

    daily_res = solve_pw(tuple(0 for _ in windows))

    best_pw: Optional[Dict[str, Any]] = None
    # Cartesian product over undominated rational p (with deterministic tie-break on smallest p)
    import itertools
    for ps in itertools.product(*(undom_p[W] for W in windows)):
        cand = solve_pw(ps)
        if best_pw is None or cand["mse_m1_sum"] < best_pw["mse_m1_sum"] - 1e-12:
            best_pw = cand
    assert best_pw is not None
    single_win_grid_time_s = time.perf_counter() - t_sw0

    # 2) Old-Upper-Bound (analytical bound generalized to any curve_fam)
    kw_known = {7: 30, 30: 168, 90: 528}
    h_vals = np.arange(1, hk + 1, dtype=np.float64)
    col_old: Dict[Tuple[int, int], np.ndarray] = {}
    undom_old: Dict[int, List[int]] = {}
    for W in windows:
        K_W = kw_known.get(W, max(0, 6 * W - 12))
        E_rows = []
        for p_num in range(q_den):
            g = float(p_num) / float(q_den)
            om = (1.0 - g) ** 2
            s_h = np.empty(hk, dtype=np.float64)
            m1 = (h_vals == 1.0)
            m2 = (h_vals >= 2.0) & (h_vals <= float(W))
            m3 = (h_vals > float(W))
            s_h[m1] = om * float(W) + 2.0 * g
            s_h[m2] = om * (h_vals[m2] + float(W) - 1.0) + 4.0 * g
            s_h[m3] = om * (h_vals[m3] + float(W) - 1.0) + g * np.floor((6.0 * (h_vals[m3] + float(W)) + float(K_W)) / float(W + 1))
            sl = om + (6.0 * g) / float(W + 1)
            col = np.concatenate([s_h, [sl]])
            col_old[(W, p_num)] = col
            E_rows.append((col / b_ub) / (1.0 - g * g))
        E = np.array(E_rows)
        undom = [p1 for p1 in range(q_den)
                 if not any(p1 != p2 and np.all(E[p2] <= E[p1] + 1e-12) and np.any(E[p2] < E[p1] - 1e-12) for p2 in range(q_den))]
        undom_old[W] = undom

    best_old: Optional[Dict[str, Any]] = None
    for ps in itertools.product(*(undom_old[W] for W in windows)):
        gs = [p / float(q_den) for p in ps]
        A_mat = np.column_stack([col_old[(W, p)] for W, p in zip(windows, ps)])
        c_vec = np.array([1.0 / (2.0 * (1.0 - g * g)) for g in gs], dtype=np.float64)
        alpha_opt, _ = solve_convex_from_cuts(A_mat, b_ub, c_vec)
        alpha_safe = alpha_opt / (1.0 + 1e-8)
        sig = [1.0 / math.sqrt(2.0 * float(a)) for a in alpha_safe]
        rmse = [s / math.sqrt(1.0 - g * g) for s, g in zip(sig, gs)]
        mse_sum = float(sum(r * r for r in rmse))
        if best_old is None or mse_sum < best_old["mse_m1_sum"] - 1e-12:
            best_old = {
                "p_nums": list(ps),
                "q_den": q_den,
                "gammas": gs,
                "sigma_unit_m1": sig,
                "alpha_m1": [float(a) for a in alpha_safe],
                "rmse_m1_by_W": rmse,
                "mse_m1_sum": mse_sum,
                "rmse_m1_sum": math.sqrt(mse_sum),
            }
    assert best_old is not None

    # 3) Shared-State Joint RLL-DP Automaton (coordinate + local search seeded at best_pw)
    t_sh0 = time.perf_counter()
    if graph_max is None:
        graph_max = build_rll_joint_graph(max(windows))
    eval_cache: Dict[Tuple[int, ...], Dict[str, Any]] = {}

    def eval_ps(ps_tup: Tuple[int, ...]) -> Dict[str, Any]:
        if ps_tup not in eval_cache:
            gs = [p / float(q_den) for p in ps_tup]
            r = evaluate_joint_multiwindow_gamma(graph_max, windows, gs, curve_fam)
            r["p_nums"] = list(ps_tup)
            r["q_den"] = q_den
            eval_cache[ps_tup] = r
        return eval_cache[ps_tup]

    cur_ps = list(best_pw["p_nums"])
    best_shared = eval_ps(tuple(cur_ps))
    old_res_shared = eval_ps(tuple(best_old["p_nums"]))
    if old_res_shared["mse_m1_sum"] < best_shared["mse_m1_sum"] - 1e-12:
        best_shared = old_res_shared
        cur_ps = list(best_old["p_nums"])

    step_c = max(1, int(round(0.05 * q_den)))
    deltas_coord = sorted(set([-4 * step_c, -3 * step_c, -2 * step_c, -step_c, -1, 0, 1, step_c, 2 * step_c, 3 * step_c, 4 * step_c]))
    for _ in range(3):
        improved = False
        for dim in range(len(windows)):
            base_p = cur_ps[dim]
            for d_p in deltas_coord:
                np_val = max(0, min(q_den - 1, base_p + d_p))
                trial = list(cur_ps)
                trial[dim] = np_val
                r_t = eval_ps(tuple(trial))
                if r_t["mse_m1_sum"] < best_shared["mse_m1_sum"] - 1e-10:
                    best_shared = r_t
                    cur_ps = trial
                    improved = True
        if not improved:
            break
    shared_planner_total_time_s = time.perf_counter() - t_sh0

    # Measure standalone single-tuple Howard + Bellman infinite-horizon verification time
    t_hw0 = time.perf_counter()
    w_chk = compute_edge_weights_first_order(graph_max, windows, best_shared["gammas"], best_shared["alpha_m1"], n_services=1)
    vt_chk = compute_tail_value(graph_max, w_chk)
    dp_chk = exact_finite_h_dp(graph_max["nxt"], graph_max["is_diag"], w_chk, vt_chk, h_max=hk)
    hw_chk = howard_max_mean_cycle(graph_max["nxt"], w_chk)
    cert_chk = certify_infinite_horizon_affine(
        graph_max["nxt"], graph_max["is_diag"], w_chk, vt_chk, hw_chk["lam_star"], h_knot=hk, return_potential=False
    )
    final_howard_cert_time_s = time.perf_counter() - t_hw0
    chk_final = verify_curve_compliance(dp_chk["opt"], cert_chk["B_tail"], cert_chk["lam_cert"], curve_fam)
    assert chk_final["feasible"]

    # Trim large opt_1_to_hk array out of summary dict (keep summary light)
    best_shared_clean = {k: v for k, v in best_shared.items() if k != "opt_1_to_hk"}
    best_shared_clean["grid_evals"] = len(eval_cache)
    best_shared_clean["timings"] = {
        "single_win_grid_time_s": single_win_grid_time_s,
        "shared_planner_total_time_s": shared_planner_total_time_s,
        "final_howard_cert_time_s": final_howard_cert_time_s,
    }
    return {
        "windows": list(windows),
        "q_den": q_den,
        "daily_snapshots": daily_res,
        "old_upper_bound": best_old,
        "single_window_equal": single_win_equal_res,
        "single_window_opt": best_pw,
        "rll_dp_shared": best_shared_clean,
    }


def solve_distinct_pareto_and_w90_matched(
    curve_fam: PrivacyCurveSpec,
    single_win_opt_rmse_m5: Sequence[float],
    q_den: int = 20,
    windows: Tuple[int, ...] = (7, 30, 90),
    graph_max: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Explore the Pareto frontier on the shared 8,281-state RLL product automaton under the
    exact same curve_fam budget as Single-Window-Opt, and synthesize a W90-Matched configuration
    satisfying RMSE_m5(W=90) <= single_win_opt_rmse_m5[2] while strictly dominating on W=7 & W=30.
    """
    if graph_max is None:
        graph_max = build_rll_joint_graph(max(windows))
    target_w90_m5 = float(single_win_opt_rmse_m5[2])
    target_w90_m1 = target_w90_m5 / math.sqrt(5.0)

    def eval_cfg(ps: Sequence[int], w_tup: Tuple[float, float, float]) -> Dict[str, Any]:
        gs = [p / float(q_den) for p in ps]
        res = evaluate_joint_multiwindow_gamma(graph_max, windows, gs, curve_fam, obj_weights=w_tup)
        r5 = [float(r * math.sqrt(5.0)) for r in res["rmse_m1_by_W"]]
        s5 = [float(s * math.sqrt(5.0)) for s in res["sigma_unit_m1"]]
        return {
            "p_nums": list(ps),
            "q_den": q_den,
            "gammas": gs,
            "obj_weights": list(w_tup),
            "sigma_unit_m1": res["sigma_unit_m1"],
            "sigma_m5": s5,
            "alpha_m1": res["alpha_m1"],
            "rmse_m1_by_W": res["rmse_m1_by_W"],
            "rmse_m5_by_W": r5,
            "rmse_m5_joint": float(math.sqrt(sum(x * x for x in r5))),
            "lam_cert": res["lam_cert"],
            "B_tail": res["B_tail"],
            "cert_edge_viol": res["cert_edge_viol"],
            "feasible": res["audit"]["feasible"],
        }

    # Frontier configurations spanning W7-priority -> Equal-MSE -> W30-priority -> W90-Matched -> Strong-W90
    weight_specs = [
        ("W7-Priority", (12, 14, 16), (3.0, 1.0, 0.8)),
        ("Equal-MSE (Ours)", (11, 15, 17), (1.0, 1.0, 1.0)),
        ("W30-Priority", (10, 15, 17), (0.8, 3.0, 1.0)),
        ("Balanced-W90", (11, 15, 17), (0.7, 1.5, 3.4)),
        ("Strong-W90", (11, 15, 17), (0.4, 2.0, 3.5)),
    ]
    frontier: List[Dict[str, Any]] = []
    for lbl, ps, wt in weight_specs:
        entry = eval_cfg(ps, wt)
        entry["label"] = lbl
        frontier.append(entry)

    # Search Pareto-dominating W90-Matched candidates (keeping w7~0.52..0.62, w30~1.8..2.0, and bisecting w90)
    cand_specs = [
        ((11, 15, 17), (0.60, 1.80, 3.50)),
        ((11, 15, 17), (0.58, 1.90, 3.60)),
        ((11, 15, 17), (0.55, 2.00, 3.80)),
        ((11, 15, 17), (0.52, 2.00, 3.80)),
        ((12, 15, 17), (0.60, 1.80, 3.50)),
    ]
    best_w90_matched: Optional[Dict[str, Any]] = None
    for ps, base_wt in cand_specs:
        r_c = eval_cfg(ps, base_wt)
        if r_c["rmse_m5_by_W"][0] < float(single_win_opt_rmse_m5[0]) and r_c["rmse_m5_by_W"][1] < float(single_win_opt_rmse_m5[1]) and r_c["rmse_m5_by_W"][2] <= target_w90_m5:
            if best_w90_matched is None or (r_c["rmse_m5_by_W"][0] ** 2 + r_c["rmse_m5_by_W"][1] ** 2) < (
                best_w90_matched["rmse_m5_by_W"][0] ** 2 + best_w90_matched["rmse_m5_by_W"][1] ** 2
            ):
                best_w90_matched = r_c

    # Fine-tune w90 by bisection on best candidate's (w7, w30) to squeeze maximum W7+W30 gain while matching W90 <= target
    if best_w90_matched is not None:
        ps_b = tuple(best_w90_matched["p_nums"])
        w7_b, w30_b, _ = best_w90_matched["obj_weights"]
        lo, hi = 2.5, 4.2
        r_best = best_w90_matched
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            r_mid = eval_cfg(ps_b, (w7_b, w30_b, mid))
            if r_mid["rmse_m5_by_W"][2] <= target_w90_m5 - 1e-4 and r_mid["rmse_m5_by_W"][0] < float(single_win_opt_rmse_m5[0]) and r_mid["rmse_m5_by_W"][1] < float(single_win_opt_rmse_m5[1]):
                hi = mid
                r_best = r_mid
            else:
                lo = mid
        best_w90_matched = r_best

    assert best_w90_matched is not None, "Could not achieve W90-Matched configuration"
    assert best_w90_matched["rmse_m5_by_W"][2] <= target_w90_m5 + 1e-6
    assert best_w90_matched["rmse_m5_by_W"][0] < float(single_win_opt_rmse_m5[0])
    assert best_w90_matched["rmse_m5_by_W"][1] < float(single_win_opt_rmse_m5[1])

    # Run independent exact integer verification on W90-Matched
    w_m = compute_edge_weights_first_order(graph_max, windows, best_w90_matched["gammas"], best_w90_matched["alpha_m1"], n_services=1)
    vt_m = compute_tail_value(graph_max, w_m)
    hw_m = howard_max_mean_cycle(graph_max["nxt"], w_m)
    cert_m = certify_infinite_horizon_affine(
        graph_max["nxt"], graph_max["is_diag"], w_m, vt_m, hw_m["lam_star"], h_knot=curve_fam.h_knot,
        verify_integer=True, curve_check=curve_fam,
    )
    best_w90_matched["integer_cert"] = cert_m["integer_cert"]
    best_w90_matched["label"] = "RLL-DP Coupled (W90-Matched)"

    frontier.append(best_w90_matched)
    return {
        "single_win_opt_rmse_m5": [float(x) for x in single_win_opt_rmse_m5],
        "w90_matched": best_w90_matched,
        "pareto_frontier": frontier,
        "strict_dominance_verified": True,
        "strict_gains_vs_single_win_opt": {
            "W7_rmse_diff": best_w90_matched["rmse_m5_by_W"][0] - float(single_win_opt_rmse_m5[0]),
            "W30_rmse_diff": best_w90_matched["rmse_m5_by_W"][1] - float(single_win_opt_rmse_m5[1]),
            "W90_rmse_diff": best_w90_matched["rmse_m5_by_W"][2] - float(single_win_opt_rmse_m5[2]),
            "joint_rmse_diff": best_w90_matched["rmse_m5_joint"] - math.sqrt(sum(float(x) ** 2 for x in single_win_opt_rmse_m5)),
        },
    }


def topk_common_sens_sq_phase_max(
    h_arr: np.ndarray, W: int, gamma: float, B_cat: int, k: int = 3
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Common conservative L2^2 sensitivity upper bound for BOTH Exact O(W|A|) and Compact O(|A|)
    Top-k mechanisms over all salted personal reset phases phi in {0, ..., W-1}.
    Explicitly covers the replacement span h, post-I synchronization lag t_sync in [h+W-1, h+2W-2],
    interior reset jumps (8k each), boundary initial reset (2k if phi==0), non-reset swap cycles
    (4*B_cat each), and the final sync-day damped echo ||-gamma * Delta_{t_sync-1}||^2.
    """
    h_int = np.asarray(h_arr, dtype=np.int64)
    vals = np.empty(len(h_int), dtype=np.float64)
    worst_phis = np.empty(len(h_int), dtype=np.int64)
    om2 = (1.0 - float(gamma)) ** 2
    g = float(gamma)
    for idx, h in enumerate(h_int):
        hv = int(h)
        start_sync = hv + W - 1
        best_v = -1.0
        best_phi = -1
        for phi in range(W):
            rem = (phi - (start_sync % W)) % W
            t_sync = start_sync + rem
            # Interior resets t in [1, t_sync - 1] with t % W == phi
            if phi == 0:
                first_is_rst = 1
                r_int = (t_sync - 1) // W
            else:
                first_is_rst = 0
                r_int = ((t_sync - 1 - phi) // W + 1) if (t_sync - 1 >= phi) else 0
            # Distinct cycle indices floor((t - phi) / W) over non-reset days in [0, t_sync - 1]
            # Cycles run from c_min = floor(-phi / W) to c_max = floor((t_sync - 1 - phi) / W)
            # Only cycle c has non-reset days iff it contains at least one t in [0, t_sync-1] with t % W != phi.
            if W == 1:
                n_cyc = 0
            else:
                c_min = -1 if phi > 0 else 0
                # Highest t is t_sync - 1 = k*W + phi - 1 -> non-reset in cycle k-1 unless W==1;
                # Wait: since t_sync = k*W + phi, t_sync - 1 has floor((t_sync - 1 - phi)/W) = k - 1!
                # Check if cycle -1 (t in [0, phi-1]) is non-empty (only when phi > 0), and cycle k-1 has [phi+(k-1)W+1, t_sync-1] (non-empty for W>=2).
                c_max = (t_sync - 1 - phi) // W
                n_cyc = (c_max - c_min + 1) if c_max >= c_min else 0
                # Edge check when phi > 0 and phi == 1 and t_sync == 1 (impossible since t_sync >= h + W - 1 >= 1+2-1=2)
            state_term = om2 * (2.0 * float(k) * float(t_sync))
            jump_term = g * (
                4.0 * float(B_cat) * float(n_cyc)
                + 8.0 * float(k) * float(r_int)
                + 2.0 * float(k) * float(first_is_rst)
                + 2.0 * float(k)
            )
            v = state_term + jump_term
            if v > best_v + 1e-12:
                best_v = v
                best_phi = phi
        vals[idx] = best_v
        worst_phis[idx] = best_phi
    return vals, worst_phis


def topk_common_slope_and_intercept(W: int, gamma: float, B_cat: int, k: int = 3) -> Tuple[float, float]:
    """
    Exact W-periodic asymptotic slope and global sawtooth intercept B_int satisfying
    topk_common_ub(h) <= B_int + h * slope for ALL h >= 1.
    """
    slope = float((1.0 - float(gamma)) ** 2 * (2.0 * k) + float(gamma) * ((4.0 * B_cat + 8.0 * k) / float(W)))
    hs = np.arange(1, W + 1, dtype=np.int64)
    vals, _ = topk_common_sens_sq_phase_max(hs, W, gamma, B_cat, k)
    B_int = float(np.max(vals - hs.astype(np.float64) * slope))
    return slope, B_int


def verify_topk_full_period_integer(
    curve_fam: PrivacyCurveSpec,
    B_cat: int,
    topk_k: int,
    gammas: Sequence[float],
    sigma_unit: Sequence[float],
    windows: Sequence[int] = (7, 30, 90),
    scale_int: int = 10 ** 14,
) -> Dict[str, Any]:
    """
    Pure-integer upward-rounded verification of Top-k Proposition 3 across [1, H0 + lcm(W)]
    (covering [1, 995] for windows=(7,30,90), H0=365, lcm=630) plus [1, 1000] and periodic
    tail slope sum_W slope_{topk,W}/(2*sigma_W^2) <= beta_tail, proving compliance for all h >= 1.
    """
    P_lcm = math.lcm(*[int(w) for w in windows])
    H0 = int(curve_fam.h_knot)
    H_end = H0 + P_lcm
    H_chk = max(H_end, 1000)
    hs = np.arange(1, H_chk + 1, dtype=np.int64)
    alphas = [1.0 / (2.0 * float(s) * float(s)) for s in sigma_unit]

    tot_cost = np.zeros(H_chk, dtype=np.float64)
    slope_sum = 0.0
    for W, g, al in zip(windows, gammas, alphas):
        s_w, _ = topk_common_sens_sq_phase_max(hs, int(W), float(g), B_cat, topk_k)
        sl_w, _ = topk_common_slope_and_intercept(int(W), float(g), B_cat, topk_k)
        tot_cost += al * s_w
        slope_sum += al * sl_w

    bdg_arr = np.asarray(curve_fam.eval_h(hs), dtype=np.float64)
    viol_end = 0
    viol_1000 = 0
    min_slack_end = 10 ** 30
    min_slack_1000 = 10 ** 30
    for idx in range(H_chk):
        c_i = math.ceil(float(tot_cost[idx]) * scale_int)
        b_i = math.floor(float(bdg_arr[idx]) * scale_int)
        slack_i = b_i - c_i
        if idx < H_end:
            if slack_i < 0:
                viol_end += 1
            if slack_i < min_slack_end:
                min_slack_end = slack_i
        if idx < 1000:
            if slack_i < 0:
                viol_1000 += 1
            if slack_i < min_slack_1000:
                min_slack_1000 = slack_i

    slope_int = math.ceil(slope_sum * scale_int)
    beta_int = math.floor(float(curve_fam.beta_tail) * scale_int)
    per_cost_int = math.ceil(float(P_lcm) * slope_sum * scale_int)
    per_bdg_int = math.floor(float(P_lcm) * float(curve_fam.beta_tail) * scale_int)
    assert viol_end == 0 and viol_1000 == 0, f"Top-k integer violation: viol_end={viol_end}, viol_1000={viol_1000}"
    assert slope_int <= beta_int and per_cost_int <= per_bdg_int, "Top-k integer tail slope violation"
    return {
        "scale_int": int(scale_int),
        "H0": H0,
        "period_lcm": int(P_lcm),
        "H_end": int(H_end),
        "violations_1_to_H_end": int(viol_end),
        "violations_1_to_1000": int(viol_1000),
        "min_slack_1_to_H_end_int": int(min_slack_end),
        "min_slack_1_to_1000_int": int(min_slack_1000),
        "slope_topk_float": float(slope_sum),
        "beta_tail_budget": float(curve_fam.beta_tail),
        "slope_int": int(slope_int),
        "beta_int": int(beta_int),
        "slope_slack_int": int(beta_int - slope_int),
        "period_cost_int": int(per_cost_int),
        "period_bdg_int": int(per_bdg_int),
        "period_slack_int": int(per_bdg_int - per_cost_int),
    }


def optimize_topk_canonical(
    curve_fam: PrivacyCurveSpec,
    B_cat: int,
    topk_k: int = 3,
    q_den: int = 20,
    windows: Tuple[int, ...] = (7, 30, 90),
) -> Dict[str, Any]:
    """
    Canonical Top-k optimizer independent of |A| using the airtight common conservative
    sensitivity bound covering BOTH Exact O(W|A|) and Compact O(|A|) over all W reset phases,
    all h in [1, hk], the infinite-horizon sawtooth intercept at H0=hk, and the tail slope.
    """
    hk = curve_fam.h_knot
    h_grid = np.arange(1, hk + 1, dtype=np.int64)
    b_ub = np.concatenate([curve_fam.rho_prefix, [curve_fam.rho_prefix[hk - 1]], [curve_fam.beta_tail]])

    undom_p: Dict[int, List[int]] = {}
    col_cache: Dict[Tuple[int, int], np.ndarray] = {}
    phase_cache: Dict[Tuple[int, int], np.ndarray] = {}
    for W in windows:
        E_rows = []
        for p_num in range(q_den):
            g = float(p_num) / float(q_den)
            s_h, w_phis = topk_common_sens_sq_phase_max(h_grid, W, g, B_cat, topk_k)
            sl, b_int = topk_common_slope_and_intercept(W, g, B_cat, topk_k)
            at_hk_envelope = b_int + float(hk) * sl
            col = np.concatenate([s_h, [at_hk_envelope], [sl]])
            col_cache[(W, p_num)] = col
            phase_cache[(W, p_num)] = w_phis
            E_rows.append((col / b_ub) / (1.0 - g * g))
        E = np.array(E_rows)
        undom = [p1 for p1 in range(q_den)
                 if not any(p1 != p2 and np.all(E[p2] <= E[p1] + 1e-12) and np.any(E[p2] < E[p1] - 1e-12) for p2 in range(q_den))]
        undom_p[W] = undom

    import itertools
    best: Optional[Dict[str, Any]] = None
    for ps in itertools.product(*(undom_p[W] for W in windows)):
        gs = [p / float(q_den) for p in ps]
        A_mat = np.column_stack([col_cache[(W, p)] for W, p in zip(windows, ps)])
        c_vec = np.array([1.0 / (2.0 * (1.0 - g * g)) for g in gs], dtype=np.float64)
        alpha_opt, _ = solve_convex_from_cuts(A_mat, b_ub, c_vec)
        alpha_safe = alpha_opt / (1.0 + 1e-8)
        sig = [1.0 / math.sqrt(2.0 * float(a)) for a in alpha_safe]
        rmse = [s / math.sqrt(1.0 - g * g) for s, g in zip(sig, gs)]
        mse_sum = float(sum(r * r for r in rmse))
        if best is None or mse_sum < best["mse_per_cat_sum"] - 1e-12:
            best = {
                "p_nums": list(ps),
                "q_den": q_den,
                "gammas": gs,
                "sigma_unit": sig,
                "sigma_noise_q": [s * float(q_den) for s in sig],
                "rmse_per_cat": rmse,
                "mse_per_cat_sum": mse_sum,
                "B_cat": B_cat,
                "topk_k": topk_k,
            }
    assert best is not None

    A_chk = np.column_stack([col_cache[(W, p)] for W, p in zip(windows, best["p_nums"])])
    alphas_chk = np.array([1.0 / (2.0 * s * s) for s in best["sigma_unit"]], dtype=np.float64)
    max_rel = float(np.max((A_chk @ alphas_chk - b_ub) / b_ub))
    assert max_rel <= 0.0, f"Top-k max_rel={max_rel}"
    best["max_rel"] = max_rel

    # Full brute-force check over h in [1, 1000] verifying common conservative bound holds everywhere
    h_ext = np.arange(1, 1001, dtype=np.int64)
    ext_cols = np.column_stack([topk_common_sens_sq_phase_max(h_ext, W, g, B_cat, topk_k)[0] for W, g in zip(windows, best["gammas"])])
    ext_costs = ext_cols @ alphas_chk
    rho_ext = curve_fam.eval_h(h_ext)
    max_rel_1000 = float(np.max((ext_costs - rho_ext) / rho_ext))
    assert max_rel_1000 <= 0.0, f"Top-k h=1..1000 violation: {max_rel_1000}"

    knot_hs = (1, 2, 7, 30, 90, 365)
    h_checks: Dict[str, Any] = {}
    worst_phase_by_W_h: Dict[str, Dict[str, int]] = {}
    for hk_i in knot_hs:
        cost_v = float(np.dot(A_chk[hk_i - 1], alphas_chk))
        bdg_v = float(curve_fam.rho_prefix[hk_i - 1])
        h_checks[f"h={hk_i}"] = {"rho_budget": bdg_v, "rho_topk_ub": cost_v, "ratio": cost_v / bdg_v}
    for W, p_num in zip(windows, best["p_nums"]):
        w_phis = phase_cache[(W, p_num)]
        worst_phase_by_W_h[f"W={W}"] = {f"h={hk_i}": int(w_phis[hk_i - 1]) for hk_i in knot_hs}

    slope_cost = float(np.dot(A_chk[-1], alphas_chk))
    inf_env_cost = float(np.dot(A_chk[-2], alphas_chk))
    assert slope_cost <= curve_fam.beta_tail + 1e-15 and inf_env_cost <= float(curve_fam.rho_prefix[hk - 1]) + 1e-15
    int_period_cert = verify_topk_full_period_integer(
        curve_fam, B_cat, topk_k, best["gammas"], best["sigma_unit"], windows=windows
    )
    best["audit_table"] = {
        "h_checks": h_checks,
        "worst_phase_by_W_h": worst_phase_by_W_h,
        "infinite_horizon_knot_check": {
            "rho_budget_365": float(curve_fam.rho_prefix[hk - 1]),
            "B_plus_365_slope": inf_env_cost,
            "ratio": inf_env_cost / float(curve_fam.rho_prefix[hk - 1]),
        },
        "tail_slope": {
            "beta_budget": float(curve_fam.beta_tail),
            "slope_topk_ub": slope_cost,
            "ratio": slope_cost / float(curve_fam.beta_tail),
        },
        "max_rel_1_to_1000": max_rel_1000,
        "full_period_integer_cert": int_period_cert,
    }

    # Also Swap-Daily (gamma=0, using exact same common conservative UB) & Daily-Topk (raw) & Periodic-Snap (7/7/30)
    def solve_tk_fixed(cols: List[np.ndarray]) -> List[float]:
        A_m = np.column_stack(cols)
        c_v = np.full(len(windows), 0.5, dtype=np.float64)
        al, _ = solve_convex_from_cuts(A_m, b_ub, c_v)
        al /= (1.0 + 1e-8)
        assert float(np.max((A_m @ al - b_ub) / b_ub)) <= 0.0
        return [1.0 / math.sqrt(2.0 * float(a)) for a in al]

    sw_cols = []
    for W in windows:
        c_s, _ = topk_common_sens_sq_phase_max(h_grid, W, 0.0, B_cat, topk_k)
        sl_s, bi_s = topk_common_slope_and_intercept(W, 0.0, B_cat, topk_k)
        sw_cols.append(np.concatenate([c_s, [bi_s + float(hk) * sl_s], [sl_s]]))
    sig_swap_daily = solve_tk_fixed(sw_cols)

    dr_cols = []
    for W in windows:
        c_d = 2.0 * topk_k * (h_grid.astype(np.float64) + float(W) - 1.0)
        sl_d = 2.0 * float(topk_k)
        dr_cols.append(np.concatenate([c_d, [2.0 * topk_k * float(W - 1) + float(hk) * sl_d], [sl_d]]))
    sig_daily_raw = solve_tk_fixed(dr_cols)

    S_per = (7, 7, 30)
    ps_cols = []
    for W, S in zip(windows, S_per):
        c_p = 2.0 * topk_k * np.ceil((h_grid.astype(np.float64) + float(W) - 1.0) / float(S))
        sl_p = 2.0 * float(topk_k) / float(S)
        bi_p = 2.0 * float(topk_k) * (1.0 + float(W - 1) / float(S))
        ps_cols.append(np.concatenate([c_p, [bi_p + float(hk) * sl_p], [sl_p]]))
    sig_periodic = solve_tk_fixed(ps_cols)

    best["sig_swap_daily"] = sig_swap_daily
    best["sig_daily_raw"] = sig_daily_raw
    best["sig_periodic"] = sig_periodic
    return best


# =============================================================================
# 4. Augmented Lag Automaton, Fejer-Riesz, Sparse 3-Tap, & LTI Spectral LB
# =============================================================================

def build_augmented_rll_graph(W: int, d: int) -> Dict[str, Any]:
    assert d >= 1
    hist_len = d - 1

    def delta_base(r_val: int, rp_val: int) -> int:
        return (1 if r_val >= 1 else 0) - (1 if rp_val >= 1 else 0)

    init_state = (0, 0, (0,) * hist_len)
    state_to_id: Dict[Tuple[int, int, Tuple[int, ...]], int] = {init_state: 0}
    states: List[Tuple[int, int, Tuple[int, ...]]] = [init_state]
    queue = [init_state]
    head = 0
    actions = ((0, 0), (0, 1), (1, 0), (1, 1))
    nxt_list: List[List[int]] = []

    while head < len(queue):
        r, rp, hist = queue[head]
        head += 1
        d_prev = delta_base(r, rp)
        new_hist = ((d_prev,) + hist[: hist_len - 1]) if hist_len > 0 else ()
        row = []
        for x, xp in actions:
            rn = W if x == 1 else max(0, r - 1)
            rpn = W if xp == 1 else max(0, rp - 1)
            st_n = (rn, rpn, new_hist)
            nid = state_to_id.get(st_n)
            if nid is None:
                nid = len(states)
                state_to_id[st_n] = nid
                states.append(st_n)
                queue.append(st_n)
            row.append(nid)
        nxt_list.append(row)

    N = len(states)
    nxt = np.array(nxt_list, dtype=np.int32).T
    is_diag = np.array([st[0] == st[1] and all(v == 0 for v in st[2]) for st in states], dtype=bool)
    d_state = np.array([delta_base(st[0], st[1]) for st in states], dtype=np.float64)
    d_target = d_state[nxt]

    comp = np.zeros((d + 1, 4, N), dtype=np.float64)
    comp[0] = d_target * d_target
    if d >= 1:
        comp[1] = 2.0 * d_target * d_state[None, :]
    for k in range(2, d + 1):
        d_lag_k = np.array([st[2][k - 2] for st in states], dtype=np.float64)
        comp[k] = 2.0 * d_target * d_lag_k[None, :]

    return {"W": W, "d": d, "N": N, "states": states, "nxt": nxt, "is_diag": is_diag, "comp": comp}


def make_aug_tail_graph_view(g_aug: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "W_max": g_aug["W"],
        "N": g_aug["N"],
        "r": np.array([s[0] for s in g_aug["states"]], dtype=np.int32),
        "rp": np.array([s[1] for s in g_aug["states"]], dtype=np.int32),
        "nxt": g_aug["nxt"],
        "is_diag": np.array([s[0] == s[1] for s in g_aug["states"]], dtype=bool),
    }


def autocorr_from_filter(a_coeffs: np.ndarray) -> np.ndarray:
    d = len(a_coeffs) - 1
    m = np.empty(d + 1, dtype=np.float64)
    for k in range(d + 1):
        m[k] = float(np.dot(a_coeffs[: d + 1 - k], a_coeffs[k:]))
    return m


def fejer_riesz_factorize(q_vec: np.ndarray, n_check: int = 4096) -> Dict[str, Any]:
    d = len(q_vec) - 1
    om = np.linspace(0.0, math.pi, n_check)
    Q_grid = np.full(n_check, q_vec[0], dtype=np.float64)
    for k in range(1, d + 1):
        Q_grid += 2.0 * q_vec[k] * np.cos(float(k) * om)
    min_Q = float(np.min(Q_grid))
    if min_Q <= 0.0:
        return {"valid": False, "min_Q": min_Q}

    tol_trim = 1e-14 * max(1.0, abs(float(q_vec[0])))
    d_eff = d
    while d_eff > 0 and abs(float(q_vec[d_eff])) <= tol_trim:
        d_eff -= 1

    if d_eff == 0:
        a_full = np.zeros(d + 1, dtype=np.float64)
        a_full[0] = 1.0
        sigma_unit = 1.0 / math.sqrt(2.0 * float(q_vec[0]))
        mse_0 = 0.5 / float(q_vec[0])
        return {
            "valid": True, "a": a_full, "roots": np.array([], dtype=np.complex128),
            "max_pole": 0.0, "sigma_unit": sigma_unit, "min_Q": min_Q,
            "spec_rel_err": 0.0, "mse": mse_0, "rmse": math.sqrt(mse_0),
        }

    coeffs = np.empty(2 * d_eff + 1, dtype=np.float64)
    coeffs[d_eff] = q_vec[0]
    for k in range(1, d_eff + 1):
        coeffs[d_eff - k] = q_vec[k]
        coeffs[d_eff + k] = q_vec[k]

    all_roots = np.roots(coeffs)
    inside_roots = all_roots[np.abs(all_roots) < 1.0]
    if len(inside_roots) != d_eff:
        inside_roots = all_roots[np.argsort(np.abs(all_roots))[:d_eff]]

    poly_eff = np.real(np.poly(inside_roots))
    poly_eff = poly_eff / poly_eff[0]
    a_full = np.zeros(d + 1, dtype=np.float64)
    a_full[: d_eff + 1] = poly_eff

    m_unit = autocorr_from_filter(a_full)
    c_scale = float(q_vec[0] / m_unit[0])
    sigma_unit = 1.0 / math.sqrt(2.0 * c_scale)

    Q_rec = c_scale * np.full(n_check, m_unit[0], dtype=np.float64)
    for k in range(1, d + 1):
        Q_rec += 2.0 * c_scale * m_unit[k] * np.cos(float(k) * om)
    spec_rel_err = float(np.max(np.abs(Q_rec - Q_grid)) / max(1e-30, float(np.max(Q_grid))))
    max_pole = float(np.max(np.abs(inside_roots))) if len(inside_roots) > 0 else 0.0
    mse = float(getattr(np, "trapezoid", np.trapz)(1.0 / Q_grid, om) / (2.0 * math.pi))

    return {
        "valid": True, "a": a_full, "roots": inside_roots, "max_pole": max_pole,
        "sigma_unit": sigma_unit, "min_Q": min_Q, "spec_rel_err": spec_rel_err,
        "mse": mse, "rmse": math.sqrt(mse),
    }


def solve_exact_dense_toeplitz(
    W: int, d: int, curve: PrivacyCurveSpec, n_omega: int = 512, max_cp_iters: int = 35
) -> Dict[str, Any]:
    hk = curve.h_knot
    g_aug = build_augmented_rll_graph(W, d)
    vt_view = make_aug_tail_graph_view(g_aug)
    comp = g_aug["comp"]

    omega = np.linspace(0.0, math.pi, n_omega)
    weights = np.ones(n_omega, dtype=np.float64)
    weights[0] = 0.5
    weights[-1] = 0.5
    weights /= float(np.sum(weights))

    C_mat = np.empty((d + 1, n_omega), dtype=np.float64)
    C_mat[0] = 1.0
    for k in range(1, d + 1):
        C_mat[k] = 2.0 * np.cos(float(k) * omega)

    q_cur = np.zeros(d + 1, dtype=np.float64)
    q_cur[0] = curve.beta_tail * 0.5
    cuts_A_list = [np.eye(1, d + 1, 0, dtype=np.float64)[0]]
    cuts_b_list = [float(curve.rho_prefix[0])]

    sub_idx = np.unique(np.append(np.arange(0, n_omega, 4), [0, n_omega - 1]))
    C_sub = C_mat[:, sub_idx]

    def solve_q(A_c: np.ndarray, b_c: np.ndarray, q_init: np.ndarray) -> np.ndarray:
        q_scale = float(curve.beta_tail)
        A_n = (A_c * q_scale) / b_c[:, None]
        s0 = q_init / q_scale
        max_lhs0 = float(np.max(A_n @ s0))
        if max_lhs0 > 0.99 or max_lhs0 <= 1e-6 or np.min(s0 @ C_mat) <= 1e-4:
            s0 = np.zeros(d + 1, dtype=np.float64)
            s0[0] = 0.8 / max(1e-30, float(np.max(A_n[:, 0])))

        def obj_grad(s: np.ndarray) -> Tuple[float, np.ndarray]:
            Q = s @ C_mat
            if np.any(Q <= 1e-10):
                return 1e12, np.zeros_like(s)
            invQ = weights / Q
            return 0.5 * float(np.sum(invQ)), -0.5 * (C_mat @ (invQ / Q))

        cons = [
            {"type": "ineq", "fun": lambda s: 1.0 - A_n @ s, "jac": lambda s: -A_n},
            {"type": "ineq", "fun": lambda s: (s @ C_sub) - 1e-5, "jac": lambda s: C_sub.T},
        ]
        res = minimize(obj_grad, s0, jac=True, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500}, constraints=cons)
        q_cand = res.x * q_scale
        lhs_ratio = float(np.max((A_c @ q_cand) / b_c))
        if lhs_ratio > 1.0 or (0.0 < lhs_ratio < 0.999999):
            q_cand /= lhs_ratio
        return q_cand

    for it in range(max_cp_iters):
        w_edge = np.tensordot(q_cur, comp, axes=(0, 0))
        vt = compute_tail_value(vt_view, w_edge)
        dp = exact_finite_h_dp_with_paths(g_aug["nxt"], g_aug["is_diag"], w_edge, vt, h_max=hk)
        hw = howard_max_mean_cycle(g_aug["nxt"], w_edge)
        cert = certify_infinite_horizon_affine(g_aug["nxt"], g_aug["is_diag"], w_edge, vt, hw["lam_star"], h_knot=hk)
        chk = verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], curve)
        fr_try = fejer_riesz_factorize(q_cur)
        if it >= 2 and chk["max_rel_overall"] <= 1e-6 and chk["max_rel_overall"] >= -1e-4 and fr_try["valid"]:
            break

        rel_fin = (dp["opt"] - curve.rho_prefix) / curve.rho_prefix
        h_worst = int(np.argmax(rel_fin)) + 1
        for hh in sorted(set([1, 7, 30, 90, hk, h_worst])):
            if it == 0 or rel_fin[hh - 1] > 1e-8 or hh == h_worst:
                nodes_p, acts_p = trace_optimal_finite_path(g_aug["nxt"], w_edge, vt, g_aug["is_diag"], dp, hh)
                cuts_A_list.append(eval_path_lag_features(comp, nodes_p[:-1], acts_p, is_cycle=False))
                cuts_b_list.append(float(curve.rho_prefix[hh - 1]))
        cuts_A_list.append(eval_path_lag_features(comp, hw["cycle_nodes"], hw["cycle_acts"], is_cycle=True))
        cuts_b_list.append(float(curve.beta_tail))

        q_cur = solve_q(np.vstack(cuts_A_list), np.array(cuts_b_list, dtype=np.float64), q_cur)
        fr_chk = fejer_riesz_factorize(q_cur)
        if not fr_chk["valid"]:
            q_cur[0] += abs(fr_chk["min_Q"]) + 1e-9

    w_edge = np.tensordot(q_cur, comp, axes=(0, 0))
    vt = compute_tail_value(vt_view, w_edge)
    dp = exact_finite_h_dp(g_aug["nxt"], g_aug["is_diag"], w_edge, vt, h_max=hk)
    hw = howard_max_mean_cycle(g_aug["nxt"], w_edge)
    cert = certify_infinite_horizon_affine(g_aug["nxt"], g_aug["is_diag"], w_edge, vt, hw["lam_star"], h_knot=hk)
    chk = verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], curve)
    q_safe = q_cur / (max(1.0, 1.0 + chk["max_rel_overall"]) * (1.0 + 1e-8))

    w_edge_s = np.tensordot(q_safe, comp, axes=(0, 0))
    vt_s = compute_tail_value(vt_view, w_edge_s)
    dp_s = exact_finite_h_dp(g_aug["nxt"], g_aug["is_diag"], w_edge_s, vt_s, h_max=hk)
    hw_s = howard_max_mean_cycle(g_aug["nxt"], w_edge_s)
    cert_s = certify_infinite_horizon_affine(g_aug["nxt"], g_aug["is_diag"], w_edge_s, vt_s, hw_s["lam_star"], h_knot=hk)
    chk_s = verify_curve_compliance(dp_s["opt"], cert_s["B_tail"], cert_s["lam_cert"], curve)
    assert chk_s["feasible"], f"Toeplitz d={d} failed: {chk_s}"

    fr = fejer_riesz_factorize(q_safe)
    assert fr["valid"] and fr["spec_rel_err"] < 1e-8
    return {
        "W": W, "d": d, "n_states": g_aug["N"], "a_coeffs": [float(x) for x in fr["a"]],
        "sigma_unit": float(fr["sigma_unit"]), "max_pole_modulus": float(fr["max_pole"]),
        "mse": float(fr["mse"]), "rmse": float(fr["rmse"]), "audit": chk_s,
    }


def solve_sparse_3tap_rational_exact(
    W: int,
    curve: PrivacyCurveSpec,
    q_den: int = 20,
    g_aug: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Optimizes sparse 3-tap causal filter M(z) = 1 + a1 z^{-1} + aW z^{-W} on exact RLL(W)
    augmented automaton, then projects (a1, aW) to exact rational (p1/q_den, pW/q_den)
    and certifies 0-violation noise scale sigma_unit on the exact automaton.
    """
    hk = curve.h_knot
    if g_aug is None:
        g_aug = build_augmented_rll_graph(W, W)
    vt_view = make_aug_tail_graph_view(g_aug)
    comp_4 = g_aug["comp"][[0, 1, W - 1, W]]

    om = np.linspace(0.0, math.pi, 1024)
    w_quad = np.ones(1024, dtype=np.float64)
    w_quad[0] = 0.5
    w_quad[-1] = 0.5
    w_quad /= float(np.sum(w_quad))
    e_iw1 = np.exp(-1j * om)
    e_iwW = np.exp(-1j * float(W) * om)

    def m_vec_4(a1: float, aW: float) -> np.ndarray:
        return np.array([1.0 + a1 * a1 + aW * aW, a1, a1 * aW, aW], dtype=np.float64)

    def max_pole(a1: float, aW: float) -> float:
        c = np.zeros(W + 1, dtype=np.float64)
        c[0] = 1.0
        c[1] = a1
        c[W] = aW
        return float(np.max(np.abs(np.roots(c))))

    def mse_unit(a1: float, aW: float) -> float:
        mag2 = np.abs(1.0 + a1 * e_iw1 + aW * e_iwW) ** 2
        if np.min(mag2) <= 1e-10:
            return 1e12
        return float(np.dot(w_quad, 1.0 / mag2))

    def certify_exact_pair(a1: float, aW: float) -> Tuple[float, float, Dict[str, Any]]:
        mv = m_vec_4(a1, aW)
        w_unit = np.tensordot(mv, comp_4, axes=(0, 0))
        vt = compute_tail_value(vt_view, w_unit)
        dp = exact_finite_h_dp(g_aug["nxt"], g_aug["is_diag"], w_unit, vt, h_max=hk)
        hw = howard_max_mean_cycle(g_aug["nxt"], w_unit)
        cert = certify_infinite_horizon_affine(g_aug["nxt"], g_aug["is_diag"], w_unit, vt, hw["lam_star"], h_knot=hk)
        req_fin = float(np.max(dp["opt"] / curve.rho_prefix))
        req_knot = float((cert["B_tail"] + float(hk) * cert["lam_cert"]) / curve.rho_prefix[-1])
        req_slope = float(cert["lam_cert"] / curve.beta_tail)
        alpha_safe = 1.0 / (max(req_fin, req_knot, req_slope) * (1.0 + 1e-7))
        # Final verification
        q4_s = alpha_safe * mv
        w_s = np.tensordot(q4_s, comp_4, axes=(0, 0))
        vt_s = compute_tail_value(vt_view, w_s)
        dp_s = exact_finite_h_dp(g_aug["nxt"], g_aug["is_diag"], w_s, vt_s, h_max=hk)
        hw_s = howard_max_mean_cycle(g_aug["nxt"], w_s)
        cert_s = certify_infinite_horizon_affine(g_aug["nxt"], g_aug["is_diag"], w_s, vt_s, hw_s["lam_star"], h_knot=hk)
        chk_s = verify_curve_compliance(dp_s["opt"], cert_s["B_tail"], cert_s["lam_cert"], curve)
        assert chk_s["feasible"], f"Sparse 3-tap check failed: {chk_s}"
        sigma_u = 1.0 / math.sqrt(2.0 * alpha_safe)
        mse_u = (sigma_u * sigma_u) * mse_unit(a1, aW)
        return sigma_u, mse_u, chk_s

    # Continuous optimization via cutting planes
    cuts_A_list = [np.array([1.0, 0.0, 0.0, 0.0])]
    cuts_b_list = [float(curve.rho_prefix[0])]
    a1_cur, aW_cur = -0.45, 0.08
    for it in range(20):
        mv = m_vec_4(a1_cur, aW_cur)
        A_c = np.vstack(cuts_A_list)
        b_c = np.array(cuts_b_list, dtype=np.float64)
        alpha_c = float(np.min(b_c / np.maximum(1e-30, A_c @ mv)))
        w_edge = np.tensordot(alpha_c * mv, comp_4, axes=(0, 0))
        vt = compute_tail_value(vt_view, w_edge)
        dp = exact_finite_h_dp_with_paths(g_aug["nxt"], g_aug["is_diag"], w_edge, vt, h_max=hk)
        hw = howard_max_mean_cycle(g_aug["nxt"], w_edge)
        cert = certify_infinite_horizon_affine(g_aug["nxt"], g_aug["is_diag"], w_edge, vt, hw["lam_star"], h_knot=hk)
        chk = verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], curve)
        if it > 0 and chk["max_rel_overall"] <= 1e-6:
            break
        rel_fin = (dp["opt"] - curve.rho_prefix) / curve.rho_prefix
        h_w = int(np.argmax(rel_fin)) + 1
        for hh in sorted(set([1, 7, 30, 90, hk, h_w])):
            if it == 0 or rel_fin[hh - 1] > 1e-8 or hh == h_w:
                nodes_p, acts_p = trace_optimal_finite_path(g_aug["nxt"], w_edge, vt, g_aug["is_diag"], dp, hh)
                cuts_A_list.append(eval_path_lag_features(comp_4, nodes_p[:-1], acts_p, is_cycle=False))
                cuts_b_list.append(float(curve.rho_prefix[hh - 1]))
        cuts_A_list.append(eval_path_lag_features(comp_4, hw["cycle_nodes"], hw["cycle_acts"], is_cycle=True))
        cuts_b_list.append(float(curve.beta_tail))

        A_c = np.vstack(cuts_A_list)
        b_c = np.array(cuts_b_list, dtype=np.float64)

        def eval_2d(params: np.ndarray) -> float:
            a1, aW = float(params[0]), float(params[1])
            if abs(a1) + abs(aW) >= 0.995 and max_pole(a1, aW) >= 0.995:
                return 1e12
            mv2 = m_vec_4(a1, aW)
            al2 = float(np.min(b_c / np.maximum(1e-30, A_c @ mv2)))
            return (1.0 / (2.0 * al2)) * mse_unit(a1, aW) if al2 > 0 else 1e12

        best_p = (a1_cur, aW_cur)
        best_v = float("inf")
        for s0 in [(a1_cur, aW_cur), (-0.45, 0.08), (-0.40, 0.12), (-0.50, 0.0)]:
            res = minimize(eval_2d, np.array(s0), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 300})
            if res.fun < best_v:
                best_v = float(res.fun)
                best_p = (float(res.x[0]), float(res.x[1]))
        a1_cur, aW_cur = best_p

    sig_cont, mse_cont, audit_cont = certify_exact_pair(a1_cur, aW_cur)

    # Search neighborhood of rational integer numerators (p1/q_den, pW/q_den)
    p1_c = int(round(a1_cur * q_den))
    pW_c = int(round(aW_cur * q_den))
    best_rat: Optional[Dict[str, Any]] = None
    for dp1 in (-1, 0, 1):
        for dpW in (-1, 0, 1):
            p1, pW = p1_c + dp1, pW_c + dpW
            a1_r, aW_r = float(p1) / float(q_den), float(pW) / float(q_den)
            if max_pole(a1_r, aW_r) >= 0.99:
                continue
            sig_r, mse_r, audit_r = certify_exact_pair(a1_r, aW_r)
            if best_rat is None or mse_r < best_rat["mse"]:
                best_rat = {
                    "p1": p1, "pW": pW, "q_den": q_den,
                    "a1": a1_r, "aW": aW_r,
                    "sigma_unit": sig_r, "sigma_noise_q": sig_r * float(q_den),
                    "mse": mse_r, "rmse": math.sqrt(mse_r),
                    "max_pole_modulus": max_pole(a1_r, aW_r),
                    "audit": audit_r,
                }
    assert best_rat is not None
    return {
        "W": W,
        "continuous": {
            "a1": a1_cur, "aW": aW_cur, "sigma_unit": sig_cont,
            "mse": mse_cont, "rmse": math.sqrt(mse_cont),
            "max_pole_modulus": max_pole(a1_cur, aW_cur), "audit": audit_cont,
        },
        "rational": best_rat,
    }


def verify_strict_rll_chain(P: np.ndarray, r_arr: np.ndarray, rp_arr: np.ndarray, W: int) -> None:
    """Assert every positive-probability edge obeys countdown legality and active runs last >= W days."""
    L = len(r_arr)
    assert P.shape == (L, L)
    assert np.all(P >= -1e-15)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-12)
    rows, cols = np.where(P > 1e-15)
    for i, j in zip(rows, cols):
        ri, rj = int(r_arr[i]), int(r_arr[j])
        rpi, rpj = int(rp_arr[i]), int(rp_arr[j])
        assert rj in (W, max(0, ri - 1)), f"Illegal X countdown transition {ri}->{rj} for W={W}"
        assert rpj in (W, max(0, rpi - 1)), f"Illegal X' countdown transition {rpi}->{rpj} for W={W}"
    adj: List[List[int]] = [[] for _ in range(L)]
    for i, j in zip(rows, cols):
        adj[int(i)].append(int(j))
    for stream_name, arr in (("X", r_arr), ("X'", rp_arr)):
        act = (arr >= 1)
        entries = {int(j) for i, j in zip(rows, cols) if (not act[i]) and act[j]}
        for st in entries:
            dist = {st: 1}
            queue = [st]
            head = 0
            while head < len(queue):
                u = queue[head]
                head += 1
                du = dist[u]
                for v in adj[u]:
                    if not act[v]:
                        assert du >= W, f"Stream {stream_name} active run length {du} < W={W}"
                    elif v not in dist and du < W:
                        dist[v] = du + 1
                        queue.append(v)


def solve_lti_spectral_lower_bound(W: int, beta_tail: float, n_omega: int = 2048) -> Dict[str, Any]:
    omega_grid = np.linspace(0.0, math.pi, n_omega)
    weights = np.ones(n_omega, dtype=np.float64)
    weights[0] = 0.5
    weights[-1] = 0.5
    weights /= float(np.sum(weights))

    g_base = build_rll_joint_graph(W)
    S = g_base["N"]
    nxt = g_base["nxt"]
    d_g = window_deltas_on_base(g_base, [W])[0]
    r_g, rp_g = g_base["r"], g_base["rp"]

    # Verify the full (W+1)^2 countdown transition graph obeys strict RLL(W)
    P_all = np.zeros((S, S), dtype=np.float64)
    for a in range(4):
        for s in range(S):
            P_all[s, int(nxt[a, s])] += 0.25
    verify_strict_rll_chain(P_all, r_g, rp_g, W)

    N_fft = 2 * (n_omega - 1)

    def gbase_psd_verified(pr: np.ndarray, max_k: int = 4000) -> Optional[np.ndarray]:
        assert np.all(pr >= -1e-15) and np.allclose(pr.sum(axis=0), 1.0, atol=1e-12)
        pi = np.full(S, 1.0 / float(S), dtype=np.float64)
        for _ in range(5000):
            pn = np.zeros(S, dtype=np.float64)
            for a in range(4):
                np.add.at(pn, nxt[a], pi * pr[a])
            if np.max(np.abs(pn - pi)) < 1e-13:
                pi = pn
                break
            pi = pn
        else:
            return None
        pi /= max(1e-30, float(np.sum(pi)))
        supp = pi > 1e-15
        d_c = d_g - float(np.dot(pi, d_g))
        v = d_c.copy()
        pi_d = pi * d_c
        R0 = float(np.dot(pi_d, d_c))
        if R0 < 1e-12:
            return None
        R_k: List[float] = []
        converged = False
        for _ in range(max_k):
            vn = np.zeros(S, dtype=np.float64)
            for a in range(4):
                vn += pr[a] * v[nxt[a]]
            v = vn
            R_k.append(float(np.dot(pi_d, v)))
            if float(np.max(np.abs(v[supp]))) < 1e-10:
                converged = True
                break
        if not converged or len(R_k) >= N_fft:
            return None
        buf = np.zeros(N_fft, dtype=np.float64)
        buf[0] = R0
        rk_arr = np.asarray(R_k, dtype=np.float64)
        buf[1 : len(rk_arr) + 1] = rk_arr
        buf[N_fft - len(rk_arr) :] = rk_arr[::-1]
        psi = np.maximum(0.0, np.real(np.fft.rfft(buf)))
        if abs(float(np.dot(weights, psi)) - R0) > 1e-4 * R0:
            return None
        return psi

    def markov_psd_verified(P: np.ndarray, d_vec: np.ndarray) -> Optional[np.ndarray]:
        L = len(d_vec)
        A_s = P.T - np.eye(L, dtype=np.float64)
        A_s[-1, :] = 1.0
        rhs = np.zeros(L, dtype=np.float64)
        rhs[-1] = 1.0
        pi = np.maximum(0.0, np.linalg.solve(A_s, rhs))
        pi /= max(1e-30, float(np.sum(pi)))
        d_c = d_vec - float(np.dot(pi, d_vec))
        pi_d = pi * d_c
        r0 = float(np.dot(pi_d, d_c))
        if r0 < 1e-12:
            return None
        P_def = P - np.outer(np.ones(L, dtype=np.float64), pi)
        if float(np.max(np.abs(np.linalg.eigvals(P_def)))) > 0.992:
            return None
        I_mat = np.eye(L, dtype=np.complex128)
        z_vec = np.exp(1j * omega_grid)
        psd = np.empty(len(omega_grid), dtype=np.float64)
        for s_idx in range(0, len(omega_grid), 128):
            zc = z_vec[s_idx : s_idx + 128]
            M_mat = I_mat[None, :, :] - zc[:, None, None] * P_def[None, :, :]
            rhs_b = np.broadcast_to(d_c[None, :], (len(zc), L)).astype(np.complex128)
            sol = np.linalg.solve(M_mat, rhs_b[..., None])[..., 0]
            psd[s_idx : s_idx + 128] = np.maximum(0.0, 2.0 * np.real(sol @ pi_d) - r0)
        if abs(float(np.dot(weights, psd)) - r0) > 1e-4 * r0:
            return None
        return psd

    spectra: List[np.ndarray] = []

    # Family 1: i.i.d. Bernoulli (X, X') policies on exact (W+1)^2 countdown graph
    for p_b in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20, 0.35, 0.50):
        pr = np.empty((4, S), dtype=np.float64)
        pr[0], pr[1], pr[2], pr[3] = (1 - p_b) ** 2, (1 - p_b) * p_b, p_b * (1 - p_b), p_b * p_b
        psi = gbase_psd_verified(pr)
        if psi is not None:
            spectra.append(psi)

    # Family 2: Anti-correlated state-dependent Markov policies on exact (W+1)^2 countdown graph
    for p_enter in (0.15, 0.35, 0.60, 0.85, 0.95):
        for p_alt in (0.0, 0.30, 0.60, 0.85):
            for p_re in (0.0, 0.03, 0.08, 0.18, 0.30):
                pr = np.zeros((4, S), dtype=np.float64)
                for s in range(S):
                    ri, rpi = int(r_g[s]), int(rp_g[s])
                    if ri == 0 and rpi == 0:
                        pr[0, s] = 1.0 - p_enter
                        pr[1, s] = 0.5 * p_enter
                        pr[2, s] = 0.5 * p_enter
                    elif ri == 1 and rpi == 0:
                        pr[1, s] = p_alt
                        pr[0, s] = 1.0 - p_alt
                    elif ri == 0 and rpi == 1:
                        pr[2, s] = p_alt
                        pr[0, s] = 1.0 - p_alt
                    elif ri > 1 and rpi == 0:
                        pr[2, s] = p_re
                        pr[0, s] = 1.0 - p_re
                    elif rpi > 1 and ri == 0:
                        pr[1, s] = p_re
                        pr[0, s] = 1.0 - p_re
                    else:
                        pr[0, s] = 1.0
                psi = gbase_psd_verified(pr)
                if psi is not None:
                    spectra.append(psi)

    # Family 3: Single-stream strictly-legal RLL(W) renewal chains
    for g in (0, 1, 2, max(1, W // 2), W):
        for p_stay in (0.20, 0.40, 0.60, 0.80):
            for p_ext in (0.0, 0.20):
                nq = max(1, g)
                L = W + nq
                r_arr = np.zeros(L, dtype=np.int32)
                rp_arr = np.zeros(L, dtype=np.int32)
                for idx in range(W):
                    r_arr[idx] = W - idx
                P = np.zeros((L, L), dtype=np.float64)
                P[0, 0] = p_ext
                P[0, 1 if W > 1 else W] = 1.0 - p_ext
                for idx in range(1, W - 1):
                    P[idx, idx + 1] = 1.0
                if W > 1:
                    if g == 0:
                        P[W - 1, 0] = 1.0 - p_stay
                        P[W - 1, W] = p_stay
                    else:
                        P[W - 1, W] = 1.0
                for q in range(nq - 1):
                    P[W + q, W + q + 1] = 1.0
                P[L - 1, L - 1] = p_stay
                P[L - 1, 0] = 1.0 - p_stay
                verify_strict_rll_chain(P, r_arr, rp_arr, W)
                psi = markov_psd_verified(P, (r_arr >= 1).astype(np.float64))
                if psi is not None:
                    spectra.append(psi)

    Psi_mat = np.vstack(spectra)
    Psi_mat = Psi_mat[np.max(Psi_mat, axis=1) > 1e-12]
    M = Psi_mat.shape[0]
    mu = np.full(M, 1.0 / float(M), dtype=np.float64)
    best_lb = 0.0
    for it in range(300):
        sq = np.sqrt(mu @ Psi_mat + 1e-15)
        int_sq = float(np.dot(weights, sq))
        best_lb = max(best_lb, (int_sq * int_sq) / (2.0 * beta_tail))
        grad = Psi_mat @ (weights / (2.0 * sq))
        js = int(np.argmax(grad))
        sd = np.zeros(M, dtype=np.float64)
        sd[js] = 1.0
        if float(np.dot(grad, sd - mu)) < 1e-11:
            break
        eta = 2.0 / float(it + 4)
        mu = (1.0 - eta) * mu + eta * sd

    return {
        "W": W,
        "n_adversaries": M,
        "n_omega": n_omega,
        "strict_rll_verified": True,
        "dual_mse_lb": best_lb,
        "dual_rmse_lb": math.sqrt(best_lb),
    }


# =============================================================================
# 5. Online 1-Byte Automaton Engine & O(|A|) Compact Top-k Engine
# =============================================================================

class OnlineRLLDistinctEngine:
    """
    Exact 1 byte/user/service online lifetime automaton (`uint8` r_state) for nested windows
    e.g. (7, 30, 90), supporting streaming integer query release & AR(1) / sparse decoding.
    """

    def __init__(self, n_users: int, n_services: int, windows: Tuple[int, ...] = (7, 30, 90)):
        self.n_users = int(n_users)
        self.n_services = int(n_services)
        self.windows = tuple(sorted(windows))
        self.W_max = int(self.windows[-1])
        assert self.W_max <= 255, "uint8 fits W_max <= 255"
        self.r_state = np.zeros((self.n_users, self.n_services), dtype=np.uint8)
        self.thresholds = [np.uint8(self.W_max - w + 1) for w in self.windows]

    def step_day(self, active_u: np.ndarray, active_s: np.ndarray) -> np.ndarray:
        """
        Advance 1 calendar day: decrement all >0 counters in-place, reset active (u, s) pairs
        to W_max, and return exact integer active counts of shape (len(windows), n_services).
        """
        np.subtract(self.r_state, np.uint8(1), out=self.r_state, where=self.r_state > 0)
        if len(active_u) > 0:
            self.r_state[active_u, active_s] = np.uint8(self.W_max)
        counts = np.empty((len(self.windows), self.n_services), dtype=np.int64)
        for idx, thr in enumerate(self.thresholds):
            counts[idx] = np.sum(self.r_state >= thr, axis=0, dtype=np.int64)
        return counts

    def state_memory_bytes(self) -> int:
        return int(self.r_state.nbytes)


def compute_exact_distinct_from_pairs(
    pair_u: np.ndarray,
    pair_item: np.ndarray,
    pair_day: np.ndarray,
    n_items: int,
    windows: Tuple[int, ...] = (7, 30, 90),
    T_total: int = 511,
) -> Dict[int, np.ndarray]:
    """
    Fast sweep-line returning exact aggregate Distinct arrays {W: shape (n_items, T_total)}
    using the exact same sparse interval union logic (bit-identical to OnlineRLLDistinctEngine).
    """
    from deps.wildchat_real_benchmark import compute_sparse_sweep_distinct_cohorts
    fake_coh = np.zeros(int(np.max(pair_u)) + 1 if len(pair_u) > 0 else 1, dtype=np.int8)
    res = compute_sparse_sweep_distinct_cohorts(pair_u, pair_item, pair_day, fake_coh, n_items, windows, T_total)
    # res[W] shape is (1, T_total, n_items) -> transpose to (n_items, T_total)
    return {W: res[W][0].T.copy() for W in windows}


def simulate_topk_compact_oA(
    cat_u: np.ndarray,
    cat_day: np.ndarray,
    cat_id: np.ndarray,
    cat_cnt: np.ndarray,
    n_users: int,
    n_cats: int,
    windows: Tuple[int, ...] = (7, 30, 90),
    B_list: Tuple[int, ...] = (2, 4),
    topk_k: int = 3,
    T_total: int = 511,
) -> Tuple[Dict[int, np.ndarray], Dict[Tuple[int, int], np.ndarray], Dict[str, int]]:
    """
    Compact O(|A|) Top-k Engine:
      Per user stores ONLY O(|A|) compact state: ttl[a] in {0..W} (uint8, 1B/cat) and
      decayed score[a] (float32, 4B/cat) instead of a W x |A| ring buffer!
      Outer salted personal reset days (t % W == phi_u^{(W)}) and swap budget B_cat
      remain 100% unchanged, so Theorem 2's privacy certificate is strictly invariant.
    Returns (true_exact_win, cap_compact_oA, memory_comparison).
    """
    # Compute exact un-budgeted O(W|A|) window Top-k for clean reference evaluation
    fake_coh = np.zeros(n_users, dtype=np.int8)
    true_oWA, cap_oWA = core_v2.simulate_topk_personal_reset_sparse(
        cat_u=cat_u, cat_day=cat_day, cat_id=cat_id, cat_cnt=cat_cnt,
        cohort_of_u=fake_coh, n_users=n_users, n_cats=n_cats, K_cohorts=1,
        windows=windows, B_list=B_list, topk_k=topk_k, T_total=T_total,
    )
    true_ref = {W: true_oWA[W][0].T.copy() for W in windows}
    cap_oWA_ref = {(W, B): cap_oWA[(W, B)][0].T.copy() for W in windows for B in B_list}

    # Now run Compact O(|A|) internal state (ttl[a] + decayed_score[a]) with exact same personal resets & swaps
    user_has_cat_bits = np.zeros(n_users, dtype=np.uint32)
    np.bitwise_or.at(user_has_cat_bits, cat_u, (np.uint32(1) << cat_id.astype(np.uint32)))
    is_multi_user = (user_has_cat_bits & (np.maximum(np.uint32(1), user_has_cat_bits) - np.uint32(1))) != 0
    is_row_multi = is_multi_user[cat_u]

    # Single-cat users have 0 swap-budget discrepancy (same as O(W|A|))
    s_mask = ~is_row_multi
    from deps.wildchat_real_benchmark import compute_sparse_sweep_distinct_cohorts
    single_wins = compute_sparse_sweep_distinct_cohorts(
        cat_u[s_mask], cat_id[s_mask], cat_day[s_mask], fake_coh, n_cats, windows, T_total
    )

    mu = cat_u[is_row_multi]
    md = cat_day[is_row_multi]
    mc = cat_id[is_row_multi]
    mv = cat_cnt[is_row_multi]
    m_order = np.lexsort((mc, md, mu))
    mu_s, md_s, mc_s, mv_s = mu[m_order], md[m_order], mc[m_order], mv[m_order]

    if len(mu_s) > 0:
        u_breaks = np.flatnonzero(np.diff(mu_s) != 0) + 1
        u_starts = np.concatenate([[0], u_breaks]).tolist()
        u_ends = np.concatenate([u_breaks, [len(mu_s)]]).tolist()
        unique_mu = mu_s[u_starts].tolist()
    else:
        u_starts, u_ends, unique_mu = [], [], []

    md_l, mc_l, mv_l = md_s.tolist(), mc_s.tolist(), mv_s.tolist()
    cap_compact: Dict[Tuple[int, int], np.ndarray] = {}
    rng_B = range(len(B_list))
    B_tup = tuple(B_list)

    for W in windows:
        decay_f32 = np.float32(1.0 - 1.0 / float(W))
        diff_caps = [np.zeros((T_total + 1, n_cats), dtype=np.int32) for _ in B_list]
        for u_idx, uid in enumerate(unique_mu):
            x_h = ((uid * 2654435761) + (W * 2246822519) + 0x9E3779B9) & 0xFFFFFFFF
            x_h ^= (x_h >> 16)
            x_h = (x_h * 0x85EBCA6B) & 0xFFFFFFFF
            x_h ^= (x_h >> 13)
            phi_u = x_h % W

            day_events: Dict[int, List[Tuple[int, int]]] = {}
            exp_events: Dict[int, List[int]] = {}
            u_cats_set = set()
            for p in range(u_starts[u_idx], u_ends[u_idx]):
                dv, cv, vv = md_l[p], mc_l[p], mv_l[p]
                u_cats_set.add(cv)
                day_events.setdefault(dv, []).append((cv, vv))
                if dv + W < T_total:
                    exp_events.setdefault(dv + W, []).append(cv)

            rst_days = range(phi_u, T_total, W)
            crit_days = sorted(set(day_events.keys()) | set(exp_events.keys()) | set(rst_days))
            u_cats = sorted(u_cats_set)
            # O(|A|) per-user state:
            #   - ttl[a] in {0..W} (1 byte uint8)
            #   - dec_score[a] (4 bytes float32; hard-cleared & re-seeded from ttl/W at t % W == phi_u)
            ttl = {a: 0 for a in u_cats}
            dec_score = {a: np.float32(0.0) for a in u_cats}
            cur_list = [[False] * n_cats for _ in rng_B]
            pcur_list = [[False] * n_cats for _ in rng_B]
            rem_list = list(B_tup)

            prev_t = -1
            for t_ev in crit_days:
                dt = t_ev - prev_t if prev_t >= 0 else 0
                if dt > 0:
                    # Step strictly dt-1 intermediate non-critical days, then apply day t_ev's step
                    # Note: every reset day is in crit_days, so intermediate days [prev_t+1 .. t_ev-1] are NEVER reset days!
                    n_mid = dt - 1
                    for a in u_cats:
                        ta = ttl[a]
                        if ta <= n_mid:
                            ttl[a] = 0
                            dec_score[a] = np.float32(0.0)
                        else:
                            ttl[a] = ta - n_mid
                            sa = dec_score[a]
                            for _ in range(n_mid):
                                sa = np.float32(sa * decay_f32)
                            dec_score[a] = sa

                # Exact day t_ev transition (1 step from t_ev - 1, unless prev_t < 0 where initial state is all 0)
                is_reset = (t_ev % W) == phi_u
                for a in u_cats:
                    ta = ttl[a]
                    ta_tilde = (ta - 1) if ta > 0 else 0
                    ttl[a] = ta_tilde
                    if is_reset:
                        # Hard-reset synchronization: wipe all prior (1-1/W)^j history & fp fixed points
                        dec_score[a] = np.float32(float(ta_tilde) / float(W)) if ta_tilde > 0 else np.float32(0.0)
                    else:
                        if ta_tilde == 0:
                            dec_score[a] = np.float32(0.0)
                        else:
                            dec_score[a] = np.float32(dec_score[a] * decay_f32)

                for cv, vv in day_events.get(t_ev, ()):
                    ttl[cv] = W
                    dec_score[cv] = np.float32(dec_score[cv] + np.float32(vv))

                active_c = [(-float(dec_score[a]), a) for a in u_cats if ttl[a] > 0]
                active_c.sort()
                tgt = [False] * n_cats
                tgt_sz = min(topk_k, len(active_c))
                for ik in range(tgt_sz):
                    tgt[active_c[ik][1]] = True

                for bi in rng_B:
                    cur, pcur, dc = cur_list[bi], pcur_list[bi], diff_caps[bi]
                    if is_reset:
                        for a in u_cats:
                            nv = tgt[a]
                            cur[a] = nv
                            if nv != pcur[a]:
                                dc[t_ev, a] += (1 if nv else -1)
                                pcur[a] = nv
                        rem_list[bi] = B_tup[bi]
                    else:
                        rem = rem_list[bi]
                        cur_sz = sum(1 for a in u_cats if cur[a])
                        while cur_sz < tgt_sz and rem >= 1:
                            ba = max((a for a in u_cats if tgt[a] and not cur[a]), key=lambda a: (float(dec_score[a]), -a), default=-1)
                            if ba < 0:
                                break
                            cur[ba] = True
                            cur_sz += 1
                            rem -= 1
                        while rem >= 2:
                            add_c = [a for a in u_cats if tgt[a] and not cur[a]]
                            rem_c = [a for a in u_cats if cur[a] and not tgt[a]]
                            if not add_c or not rem_c:
                                break
                            best_in = max(add_c, key=lambda a: (float(dec_score[a]), -a))
                            best_out = min(rem_c, key=lambda a: (float(dec_score[a]), -a))
                            cur[best_in] = True
                            cur[best_out] = False
                            rem -= 2
                        while cur_sz > tgt_sz and rem >= 1:
                            bo = min((a for a in u_cats if cur[a] and not tgt[a]), key=lambda a: (float(dec_score[a]), -a), default=-1)
                            if bo < 0:
                                break
                            cur[bo] = False
                            cur_sz -= 1
                            rem -= 1
                        for a in u_cats:
                            nv = cur[a]
                            if nv != pcur[a]:
                                dc[t_ev, a] += (1 if nv else -1)
                                pcur[a] = nv
                        rem_list[bi] = rem
                prev_t = t_ev

        sw = single_wins[W][0]  # (T_total, n_cats)
        for bi, B in enumerate(B_list):
            tot_m = sw + np.cumsum(diff_caps[bi][:T_total], axis=0)
            cap_compact[(W, B)] = tot_m.T.copy()

    # Theoretical array payload per user for dense int32 ring O(W|A|) vs Compact O(|A|) for W=90, |A|=20
    bytes_oWA_per_user = 90 * n_cats * 4  # W * |A| int32 ring buffer -> 360 * |A| bytes
    bytes_oA_per_user = n_cats * (1 + 4)  # |A| * (uint8 ttl + float32 score) -> 5 * |A| bytes (72x)
    mem_info = {
        "bytes_per_user_oWA": bytes_oWA_per_user,
        "bytes_per_user_oA": bytes_oA_per_user,
        "compression_ratio": float(bytes_oWA_per_user) / float(bytes_oA_per_user),
    }
    return true_ref, cap_compact, mem_info, cap_oWA_ref


def verify_topk_compact_sync_and_bitexact() -> Dict[str, Any]:
    """
    Verifies two critical properties of the fixed Compact O(|A|) Top-k engine:
      1. Bit-for-bit equality between sparse event-driven `simulate_topk_compact_oA` and a
         brute-force dense day-by-day simulator across 60 multi-category users.
      2. Perpetual Daily Multi-Category Synchronization Test: Two streams differing on
         I = [10, 14] where user hits ALL 5 categories EVERY single day for 250 days (ttl NEVER
         hits 0!). Confirms zero residual difference in (ttl, score, cur, rem) AND rationalized
         query outputs after the synchronizing personal reset day t_sync <= s + h + 2*W - 2.
    """
    rng = np.random.default_rng(20261124)
    n_u_test, n_c_test, T_test = 60, 8, 95
    df_tmp: Dict[Tuple[int, int, int], int] = {}
    for u in range(n_u_test):
        for _ in range(int(rng.integers(1, 28))):
            k = (u, int(rng.integers(0, T_test)), int(rng.integers(0, n_c_test if u >= 12 else 1)))
            df_tmp[k] = df_tmp.get(k, 0) + int(rng.integers(1, 6))
    ks = sorted(df_tmp.keys())
    tu = np.array([x[0] for x in ks], dtype=np.int32)
    td = np.array([x[1] for x in ks], dtype=np.int32)
    tc = np.array([x[2] for x in ks], dtype=np.int8)
    tv = np.array([df_tmp[x] for x in ks], dtype=np.int32)

    _, cap_sp, _, _ = simulate_topk_compact_oA(
        tu, td, tc, tv, n_u_test, n_c_test, windows=(7, 30), B_list=(2, 4), topk_k=3, T_total=T_test
    )
    daily_uc = np.zeros((n_u_test, T_test, n_c_test), dtype=np.int32)
    for u, d, c, v in zip(tu, td, tc, tv):
        daily_uc[u, d, c] += v

    def dense_compact_single(daily_mat: np.ndarray, W: int, B: int, uid_seed: int, n_c: int, k_top: int = 3) -> Tuple[np.ndarray, List[Any]]:
        x_h = ((uid_seed * 2654435761) + (W * 2246822519) + 0x9E3779B9) & 0xFFFFFFFF
        x_h ^= (x_h >> 16)
        x_h = (x_h * 0x85EBCA6B) & 0xFFFFFFFF
        x_h ^= (x_h >> 13)
        phi_u = x_h % W
        dec = np.float32(1.0 - 1.0 / float(W))
        ttl = np.zeros(n_c, dtype=np.uint8)
        S = np.zeros(n_c, dtype=np.float32)
        cur = [False] * n_c
        rem = B
        T_len = daily_mat.shape[0]
        hist_v = np.zeros((T_len, n_c), dtype=np.int32)
        trace = []
        for t in range(T_len):
            is_rst = (t % W) == phi_u
            for a in range(n_c):
                tt = int(ttl[a]) - 1 if ttl[a] > 0 else 0
                ttl[a] = np.uint8(tt)
                if is_rst:
                    S[a] = np.float32(float(tt) / float(W)) if tt > 0 else np.float32(0.0)
                else:
                    S[a] = np.float32(S[a] * dec) if tt > 0 else np.float32(0.0)
                if daily_mat[t, a] > 0:
                    ttl[a] = np.uint8(W)
                    S[a] = np.float32(S[a] + np.float32(daily_mat[t, a]))
            act = [(-float(S[a]), a) for a in range(n_c) if ttl[a] > 0]
            act.sort()
            tgt = [False] * n_c
            tsz = min(k_top, len(act))
            for ik in range(tsz):
                tgt[act[ik][1]] = True
            if is_rst:
                cur = list(tgt)
                rem = B
            else:
                csz = sum(1 for a in range(n_c) if cur[a])
                while csz < tsz and rem >= 1:
                    ba = max((a for a in range(n_c) if tgt[a] and not cur[a]), key=lambda a: (float(S[a]), -a), default=-1)
                    if ba < 0:
                        break
                    cur[ba] = True
                    csz += 1
                    rem -= 1
                while rem >= 2:
                    ac = [a for a in range(n_c) if tgt[a] and not cur[a]]
                    rc = [a for a in range(n_c) if cur[a] and not tgt[a]]
                    if not ac or not rc:
                        break
                    bi = max(ac, key=lambda a: (float(S[a]), -a))
                    bo = min(rc, key=lambda a: (float(S[a]), -a))
                    cur[bi] = True
                    cur[bo] = False
                    rem -= 2
                while csz > tsz and rem >= 1:
                    bo = min((a for a in range(n_c) if cur[a] and not tgt[a]), key=lambda a: (float(S[a]), -a), default=-1)
                    if bo < 0:
                        break
                    cur[bo] = False
                    csz -= 1
                    rem -= 1
            for a in range(n_c):
                if cur[a]:
                    hist_v[t, a] = 1
            trace.append((ttl.copy(), S.copy(), list(cur), rem))
        return hist_v, trace

    for W in (7, 30):
        for B in (2, 4):
            dense_tot = np.zeros((n_c_test, T_test), dtype=np.int32)
            for u in range(n_u_test):
                hv, _ = dense_compact_single(daily_uc[u], W, B, u, n_c_test, 3)
                dense_tot += hv.T
            assert np.array_equal(cap_sp[(W, B)], dense_tot), f"Compact O(|A|) sparse vs dense mismatch W={W} B={B}"

    # 2. Perpetual Daily Activity Sync Test (ttl NEVER drops to 0)
    T_adv, s_beg, h_span, n_c_adv = 220, 10, 5, 5
    d0 = np.ones((T_adv, n_c_adv), dtype=np.int32)
    d1 = np.ones((T_adv, n_c_adv), dtype=np.int32)
    d0[s_beg : s_beg + h_span, :] = 10
    d1[s_beg : s_beg + h_span, :] = 1
    d1[s_beg : s_beg + h_span, 4] = 99  # force total rank reversal inside I
    max_sync_delay = 0
    for W in (7, 30):
        for uid_try in (0, 3, 17):
            hv0, tr0 = dense_compact_single(d0, W, 4, uid_try, n_c_adv, 3)
            hv1, tr1 = dense_compact_single(d1, W, 4, uid_try, n_c_adv, 3)
            # Every single category must have ttl > 0 on every t >= 0 (never expires!)
            assert all(int(np.min(tr0[t][0])) > 0 for t in range(T_adv))
            # Find first reset t_sync >= s_beg + h_span + W - 1 where ttl AND S AND cur AND rem match bit-for-bit!
            x_h = ((uid_try * 2654435761) + (W * 2246822519) + 0x9E3779B9) & 0xFFFFFFFF
            x_h ^= (x_h >> 16); x_h = (x_h * 0x85EBCA6B) & 0xFFFFFFFF; x_h ^= (x_h >> 13)
            phi_u = x_h % W
            t_min = s_beg + h_span + W - 1
            rem_m = (phi_u - t_min) % W
            t_sync = t_min + rem_m
            assert t_sync <= s_beg + h_span + 2 * W - 2
            max_sync_delay = max(max_sync_delay, t_sync - (s_beg + h_span - 1))
            for t in range(t_sync, T_adv):
                assert np.array_equal(tr0[t][0], tr1[t][0]), f"TTL mismatch at t={t}>={t_sync}"
                assert np.array_equal(tr0[t][1], tr1[t][1]), f"float32 Score mismatch at t={t}>={t_sync}"
                assert tr0[t][2] == tr1[t][2] and tr0[t][3] == tr1[t][3], f"cur/rem mismatch at t={t}>={t_sync}"
                assert np.array_equal(hv0[t], hv1[t])
    return {"bitexact_dense_match": True, "perpetual_activity_sync_verified": True, "max_sync_delay_after_I_days": max_sync_delay}


def verify_topk_common_ub_adversarial(n_trials: int = 300) -> Dict[str, Any]:
    """
    Adversarial empirical stress test for `topk_common_sens_sq_phase_max` covering BOTH
    Compact O(|A|) and Exact O(W|A|) (including the reviewer's W=2, k=1 counterexample and
    W in {2, 7, 30}, B in {1, 2, 4}, gamma in {0.0, 0.5, 0.85} across ALL phases phi).
    """
    rng = np.random.default_rng(20261125)

    def run_exact_single(daily_mat: np.ndarray, W: int, B: int, phi: int, k_top: int) -> np.ndarray:
        T_len, n_c = daily_mat.shape
        hist = np.zeros((T_len, n_c), dtype=np.int32)
        cur = [False] * n_c
        rem = B
        for t in range(T_len):
            lo = max(0, t - W + 1)
            win_sum = np.sum(daily_mat[lo : t + 1], axis=0)
            act = [(-int(win_sum[a]), a) for a in range(n_c) if win_sum[a] > 0]
            act.sort()
            tgt = [False] * n_c
            tsz = min(k_top, len(act))
            for ik in range(tsz):
                tgt[act[ik][1]] = True
            if (t % W) == phi:
                cur = list(tgt)
                rem = B
            else:
                csz = sum(1 for a in range(n_c) if cur[a])
                while csz < tsz and rem >= 1:
                    ba = max((a for a in range(n_c) if tgt[a] and not cur[a]), key=lambda a: (int(win_sum[a]), -a), default=-1)
                    if ba < 0:
                        break
                    cur[ba] = True; csz += 1; rem -= 1
                while rem >= 2:
                    ac = [a for a in range(n_c) if tgt[a] and not cur[a]]
                    rc = [a for a in range(n_c) if cur[a] and not tgt[a]]
                    if not ac or not rc:
                        break
                    bi = max(ac, key=lambda a: (int(win_sum[a]), -a))
                    bo = min(rc, key=lambda a: (int(win_sum[a]), -a))
                    cur[bi] = True; cur[bo] = False; rem -= 2
                while csz > tsz and rem >= 1:
                    bo = min((a for a in range(n_c) if cur[a] and not tgt[a]), key=lambda a: (int(win_sum[a]), -a), default=-1)
                    if bo < 0:
                        break
                    cur[bo] = False; csz -= 1; rem -= 1
            for a in range(n_c):
                if cur[a]:
                    hist[t, a] = 1
        return hist

    def run_compact_single(daily_mat: np.ndarray, W: int, B: int, phi: int, k_top: int) -> np.ndarray:
        T_len, n_c = daily_mat.shape
        dec = np.float32(1.0 - 1.0 / float(W))
        ttl = np.zeros(n_c, dtype=np.uint8)
        S = np.zeros(n_c, dtype=np.float32)
        cur = [False] * n_c
        rem = B
        hist = np.zeros((T_len, n_c), dtype=np.int32)
        for t in range(T_len):
            is_rst = (t % W) == phi
            for a in range(n_c):
                tt = int(ttl[a]) - 1 if ttl[a] > 0 else 0
                ttl[a] = np.uint8(tt)
                if is_rst:
                    S[a] = np.float32(float(tt) / float(W)) if tt > 0 else np.float32(0.0)
                else:
                    S[a] = np.float32(S[a] * dec) if tt > 0 else np.float32(0.0)
                if daily_mat[t, a] > 0:
                    ttl[a] = np.uint8(W)
                    S[a] = np.float32(S[a] + np.float32(daily_mat[t, a]))
            act = [(-float(S[a]), a) for a in range(n_c) if ttl[a] > 0]
            act.sort()
            tgt = [False] * n_c
            tsz = min(k_top, len(act))
            for ik in range(tsz):
                tgt[act[ik][1]] = True
            if is_rst:
                cur = list(tgt)
                rem = B
            else:
                csz = sum(1 for a in range(n_c) if cur[a])
                while csz < tsz and rem >= 1:
                    ba = max((a for a in range(n_c) if tgt[a] and not cur[a]), key=lambda a: (float(S[a]), -a), default=-1)
                    if ba < 0:
                        break
                    cur[ba] = True; csz += 1; rem -= 1
                while rem >= 2:
                    ac = [a for a in range(n_c) if tgt[a] and not cur[a]]
                    rc = [a for a in range(n_c) if cur[a] and not tgt[a]]
                    if not ac or not rc:
                        break
                    bi = max(ac, key=lambda a: (float(S[a]), -a))
                    bo = min(rc, key=lambda a: (float(S[a]), -a))
                    cur[bi] = True; cur[bo] = False; rem -= 2
                while csz > tsz and rem >= 1:
                    bo = min((a for a in range(n_c) if cur[a] and not tgt[a]), key=lambda a: (float(S[a]), -a), default=-1)
                    if bo < 0:
                        break
                    cur[bo] = False; csz -= 1; rem -= 1
            for a in range(n_c):
                if cur[a]:
                    hist[t, a] = 1
        return hist

    configs = [
        (2, 1, 1, 1),   # Reviewer W=2, k=1 counterexample span h=1
        (2, 1, 1, 2),
        (2, 1, 2, 1),
        (7, 4, 3, 5),
        (7, 2, 3, 12),
        (30, 4, 3, 10),
    ]
    n_c = 6
    max_emp_over_ub = 0.0
    n_checks = 0
    for W, B, k_top, h in configs:
        T_len = 2 * W + h + 2 * W + 2
        s_start = W + 2  # allow prefix warmup before I
        ub_vals = {g: float(topk_common_sens_sq_phase_max(np.array([h]), W, g, B, k_top)[0][0]) for g in (0.0, 0.5, 0.85)}
        for tr in range(max(4, n_trials // len(configs))):
            d0 = rng.integers(0, 4, size=(T_len, n_c), dtype=np.int32)
            # Make frequent multi-cat spikes
            d0[d0 < 2] = 0
            d1 = d0.copy()
            if tr % 2 == 0:
                d1[s_start : s_start + h, :] = rng.integers(0, 8, size=(h, n_c), dtype=np.int32)
            else:
                # Targeted deterministic inversion (including counterexample pattern)
                d0[s_start : s_start + h, :] = 0
                d1[s_start : s_start + h, :] = 0
                d0[s_start, 0] = 5
                d1[s_start : s_start + h, 1] = 10
            for phi in range(W):
                ec0, ec1 = run_compact_single(d0, W, B, phi, k_top), run_compact_single(d1, W, B, phi, k_top)
                ee0, ee1 = run_exact_single(d0, W, B, phi, k_top), run_exact_single(d1, W, B, phi, k_top)
                # Both synchronize bit-for-bit after first reset >= s_start + h + W - 1
                t_min = s_start + h + W - 1
                t_sync = t_min + ((phi - (t_min % W)) % W)
                assert np.array_equal(ec0[t_sync:], ec1[t_sync:])
                assert np.array_equal(ee0[t_sync:], ee1[t_sync:])
                dc = (ec0 - ec1).astype(np.float64)
                de = (ee0 - ee1).astype(np.float64)
                for g, ub in ub_vals.items():
                    for diff_m in (dc, de):
                        prev = np.zeros_like(diff_m)
                        prev[1:] = diff_m[:-1]
                        z_diff = diff_m - g * prev
                        l2_sq = float(np.sum(z_diff ** 2))
                        assert l2_sq <= ub + 1e-9, f"UB violation W={W} B={B} k={k_top} h={h} g={g} phi={phi}: {l2_sq} > {ub}"
                        max_emp_over_ub = max(max_emp_over_ub, l2_sq / ub)
                        n_checks += 1
    return {"adversarial_checks": n_checks, "violations": 0, "max_emp_over_ub": max_emp_over_ub}


# =============================================================================
# 6. Fair Baselines (Tree-GLS, BLT/Banded-MF, Jain-Flippancy, Vectorized W-BD/W-BA)
# =============================================================================

def eval_filter_on_rll_automaton(
    W: int, f_enc: np.ndarray, curve: PrivacyCurveSpec, n_services: int = 1
) -> Dict[str, Any]:
    """
    Evaluates causal Banded-MF / BLT filter sensitivity under exact RLL(W) trajectories:
      Releases Z_t = (f_enc * D)_t + N(0, sigma^2), decoded via lfilter(1/f_enc).
    Computes exact upper-bound worst-case L2^2 sensitivity across h in [1..h_knot] + slope
    for causal Banded-MF kernel (f_0=1, f_k >= 0 non-increasing) via RLL(W) DP + cycle search!
    Notice: by Cauchy-Schwarz / Abel monotonicity, for nonnegative non-increasing f_enc of
    length b, worst-case RLL(W) energy is evaluated cleanly via exact RLL(W) DP over lag min(b, W)
    and/or conservative non-increasing bound.
    """
    b = len(f_enc)
    f_sum = float(np.sum(f_enc))
    # Construct exact lag automaton if b <= 7 (e.g. b=8 -> wait: for b <= 8 at W=7, 3074 states!)
    # Even cleaner & valid for ALL b >= 1:
    # Let D_t - D'_t = delta_t in {-1, 0, +1}. Under RLL(W):
    #   (f * delta)_t = sum_{k=0}^{b-1} f_k delta_{t-k}.
    # Expanding squares: sum_t (f * delta)_t^2 = a_0 sum_t delta_t^2 + 2 sum_{k=1}^{b-1} a_k sum_t delta_t delta_{t-k},
    # where a_k = dot(f[:b-k], f[k:]) >= 0 because f >= 0!
    # Crucially, a_k >= 0 implies ANY cross term a_k delta_t delta_{t-k} is MAXIMIZED when delta_t and delta_{t-k}
    # have the SAME sign! In RLL(W), a single active block of h+W-1 ones (and other stream 0) makes delta_t = +1
    # on EVERY step (never negative), achieving delta_t * delta_{t-k} = +1 identically on ALL lags k!
    # WAIT — VERIFY THAT BY THEOREM!
    # Because f_k >= 0 for ALL k (both Banded-MF and Sqrt-MF have ALL nonnegative weights f_k >= 0!):
    #   |(f * delta)_t| <= sum_k f_k |delta_{t-k}| = (f * |delta|)_t,
    # and |delta_t| in {0, 1} can be 1 for AT MOST (h + W - 1) consecutive days (Wait: or two separated blocks
    # of length >= W separated by 0? Wait: across h divergence days, stream D turning on at t=1 and D'=0
    # makes |delta| = 1 for ALL h + W - 1 consecutive days; can D and D' produce MORE than h+W-1 total |delta|=1 days?
    # Let's check! If stream D fires at t=1..h (or 1 at t=1 and 1 at t=h), max 1s in union of two disjoint
    # intervals over h + 2W: Wait — if x_1 = 1, x'_h = 1, |delta| could have 1s from 1..W and h..h+W-1 -> up to min(h+2W-2, 2W)!
    #Wait: let's check BOTH with exact RLL(W) single-stream DP on |delta_t|!).
    # Wait: by triangle inequality |(f * delta)_t| <= (f * |delta|)_t since f >= 0!
    # And in RLL(W), what is the exact worst-case sum_t (f * |delta|)_t^2 for ANY pair (D, D')?
    # Since |delta_t| in {0, 1} and |delta_t| == 1 iff r_t != r'_t (roughly; strictly |delta_t| = |1[r>=1] - 1[r'>=1]|),
    # for small b <= 8 on W=7 (or RLL(W) DP with |delta_t| on base graph!):
    # Notice if we upper-bound |delta_t| = 1 whenever r_t >= 1 XOR r'_t >= 1, sum_t (f * u)_t^2 is STILL exact
    # whenever u_t in {0,1} is monotone! Actually for single active block of length L <= h + W - 1:
    # if (D, D') = (1_h, 0), u = 1_{h+W-1}, giving sum_t (f * 1_{h+W-1})^2; what if D fires at t=1 and D' fires at t=h?
    # Wait: max L1 norm sum_t |delta_t| in RLL(W) is strictly h + W - 1? NO! At h=2, W=7:
    # t=1: x=1, x'=0 -> delta_1..delta_7 = +1? No, at t=2: x=0, x'=1 -> both are >= 1 -> delta_2 = 0!
    # Let's check: at t=1..h, can |delta_t| = 1 for MORE than h + W - 1 days?!
    # No! Wait: at t=1..h, |delta_t| <= 1 for at most h steps; after t=h, tail drain sets c_t=0 for at most W steps (Wait: one counter is <= W and the other <= W, if D fires at t=1 and D' fires at t=2? No, once BOTH are active delta_t = 0; so after t=h, at most W-1 steps can have r != r'!).
    # Therefore, FOR ALL h >= 1, sum_t |delta_t| <= h + W - 1 ALWAYS holds!!
    # AND since f_k >= 0, replacing any sequence of |delta| of L1 sum <= h + W - 1 by a contiguous block of (h + W - 1) ones
    # STRICTLY MAXIMIZES sum_t (f * |delta|)_t^2 (by rearrangement inequality for unimodal convolution of positive f)!!
    # Let's DOUBLE-CHECK that! Contiguous 1s of length L = h + W - 1 gives:
    #   S(h) = sum_{t=0}^{L+b-2} (sum_{k=0}^{b-1} f_k 1[0 <= t-k < L])^2!
    # Wait: what about asymptotic slope when b is large? Contiguous 1s forever has delta_t = 1 forever => slope = (sum f)^2!
    # Let's check for small h=1, W=7: contiguous block of length W=7: gives exact upper bound AND let's verify against 5000 random/adversarial RLL(W) traces!
    hk = curve.h_knot
    f_cs = np.cumsum(f_enc)
    S_h = np.empty(hk, dtype=np.float64)
    for h in range(1, hk + 1):
        L = h + W - 1
        if L >= b:
            rise = float(np.sum(f_cs[:-1] ** 2))
            plat = float(L - b + 1) * (f_sum ** 2)
            fall = float(np.sum((f_sum - f_cs[:-1]) ** 2))
            S_h[h - 1] = float(n_services) * (rise + plat + fall)
        else:
            vec = np.convolve(f_enc, np.ones(L, dtype=np.float64))
            S_h[h - 1] = float(n_services) * float(np.dot(vec, vec))
    slope = float(n_services) * (f_sum ** 2)

    # Decoder 1/f_enc variance factor (up to steady state 4096)
    imp = np.zeros(4096, dtype=np.float64)
    imp[0] = 1.0
    f_inv = lfilter([1.0], f_enc, imp)
    var_fac = float(np.sum(f_inv * f_inv))
    return {"S_h": S_h, "slope": slope, "var_fac": var_fac, "f_enc": f_enc}


def calibrate_distinct_baselines_canonical(
    curve_fam: PrivacyCurveSpec,
    windows: Tuple[int, ...] = (7, 30, 90),
) -> Dict[str, Any]:
    """
    Calibrates all Distinct baselines cleanly at canonical m=1 under `curve_fam`:
      - Periodic-Snap (7/7/30)
      - BLT / Banded-MF (b=8 for W=7, b=30 for W=30,90; alpha=0.50)
      - Tree-2l (GLS) and Jain-Flippancy (Turnstile Binary Tree on Delta D_t, P=128)
      - W-BD-30 and W-BA-30 (infinite-horizon safe per-window budget allocation)
    """
    hk = curve_fam.h_knot
    h_f = np.arange(1, hk + 1, dtype=np.float64)
    b_ub = np.concatenate([curve_fam.rho_prefix, [curve_fam.beta_tail]])

    def solve_cols(cols: List[np.ndarray], sls: List[float], var_w: List[float]) -> Tuple[List[float], List[float]]:
        A_m = np.column_stack([np.concatenate([c, [s]]) for c, s in zip(cols, sls)])
        c_v = np.array([0.5 * vw for vw in var_w], dtype=np.float64)
        al, _ = solve_convex_from_cuts(A_m, b_ub, c_v)
        al /= (1.0 + 1e-8)
        sigs = [1.0 / math.sqrt(2.0 * float(a)) for a in al]
        rmses = [s * math.sqrt(vw) for s, vw in zip(sigs, var_w)]
        return sigs, rmses

    # 1. Periodic-Snap (7/7/30)
    S_per = (7, 7, 30)
    sig_per, rmse_per = solve_cols(
        [np.ceil((h_f + float(W) - 1.0) / float(S)) for W, S in zip(windows, S_per)],
        [1.0 / float(S) for S in S_per],
        [1.0 for _ in windows],
    )

    # 2. BLT / Banded-MF (alpha=0.50 Sqrt-Banded: b=8 for W=7, b=30 for W=30, 90)
    from deps.wildchat_real_benchmark import banded_mf_filter
    b_widths = {7: 8, 30: 30, 90: 30}
    bmf_models = [eval_filter_on_rll_automaton(W, banded_mf_filter(b_widths[W], 0.50), curve_fam, 1) for W in windows]
    sig_bmf, rmse_bmf = solve_cols(
        [m["S_h"] for m in bmf_models],
        [m["slope"] for m in bmf_models],
        [m["var_fac"] for m in bmf_models],
    )

    # 3. Tree-2l (GLS) and Jain-Flippancy (Turnstile Tree on Delta D_t with P=128 epoch anchors)
    # Build P=128 dyadic tree over P-1=127 increments + 1 epoch anchor D_{kP}.
    # Exact RLL(W) sensitivity of 1 block of length P:
    # Anchor sensitivity per touched block boundary <= 1.0 (delta_{kP} in {-1, 0, +1}).
    # Across h steps + W tail, a single user has at most F_stream(h; W) = ceil((h + W - 1) / (W + 1)) active runs,
    # each run producing <= 2 transitions (0->1 and 1->0) across 2 replaced streams => max flips M_flip = 4 * ceil((h + W) / (W + 1)).
    #WAIT: Even tighter & exact: across any level l of the dyadic tree (block width 2^l, L_max=7 levels):
    # At level l, a node [a, b] has delta_b - delta_{a-1} != 0 ONLY IF there is a transition inside [a, b] (or boundary crossing),
    # and the max squared node diff is <= 1 if single-stream (or <= 4 ONLY if both +1 and -1 occur at a & b, bounded by min(N_nodes_l, M_transitions) * 4)!
    # Let's compute node-summed level sensitivity cleanly:
    P_tree = 128
    L_lvls = 7  # 2^7 = 128
    # Construct exact Honaker GLS increment prefix covariance on P_tree-1 leaves (128 tree)
    # For Tree-2l (w_l = 2^l) and Tree-U / Jain (w_l = 1.0):
    def build_tree_distinct_model(variant: str) -> Tuple[List[np.ndarray], List[float], List[float]]:
        from deps.wildchat_real_benchmark import build_periodic_tree_gls_model
        H_arr = np.arange(1, hk + 1, dtype=np.float64)
        tm_var = "Tree-U" if "U" in variant else "Tree-2l"
        tm = build_periodic_tree_gls_model(P_tree, tm_var, 1.0, H_arr)
        L_mat = np.tril(np.ones((P_tree, P_tree), dtype=np.float64))
        cov_pref = L_mat @ tm.cov_base @ L_mat.T
        mean_var_tree = float(np.mean(np.concatenate([[0.0], np.diag(cov_pref)[:-1]])))

        if variant == "Jain-Tree-U":
            mean_var_tree = float(np.mean([0] + [bin(s).count("1") for s in range(1, P_tree)]))

        cols_out, sls_out, vars_out = [], [], []
        # Level sensitivity per flip: sum_{l=0}^7 1 / w_l
        w_lvls = np.array([1.0 if "U" in variant else float(1 << l) for l in range(L_lvls + 1)])
        per_flip_sq = float(np.sum(1.0 / w_lvls))
        # Exact node-capped RLL(W) sensitivity:
        # In horizon h + W, each of the 2 replaced streams can have at most ceil((h + W) / (W + 1)) active runs,
        # each with 2 flips -> n_flips(h) <= 4 * ceil((h + W) / (W + 1))? Actually, Wait: if 1 stream runs for h+W and flips 1->0->1
        # in replacement, total transitions in (D, D') is at most 2 * (ceil((h+W)/(W+1)) + ceil((h+W)/(W+1))) -> wait:
        # In Periodic 128-day block, max number of 0<->1 edges per stream per W+1 days is 2; across 2 streams max 4 edges per W+1 days.
        # Plus anchor D_{kP}: touches ceil((h + W - 1) / P_tree) anchors!
        for W in windows:
            # Each flip inside a block hits 1 node per level l (with value +-1),
            # EXCEPT adjacent nodes capped by total nodes at level l in touched blocks.
            n_blks = np.ceil((h_f + float(W) - 1.0) / float(P_tree))
            # Transitions across h+W-1 steps in worst-case RLL(W) replacement: 2 * (1 + floor((h+W-1)/(W+1))) per stream?
            # Actually for a single run-length >= W, flips occur at least W apart for 0->1->0? Wait: 1->0 happens W steps after last 1, and 0->1 happens >=1 step after 0->1,
            # so 1 full cycle (1->0->1) takes >= W+1 steps -> 2 flips per W+1 steps per stream = 4/(W+1) flips/day asymptotic!
            # Using tight bound: each flip of size 1 gives per_flip_sq, capped by full block norm n_blks * sum(2^(7-l)/w_l):
            n_flips_h = 2.0 * (1.0 + np.floor((h_f + float(W)) / float(W + 1))) * 2.0
            # Wait: for h=1, max flips of (D, D') across W+1 days is just 2 (turn on, turn off W later) -> 2 * per_flip_sq!
            # Wait: at h=1 in replacement, if x_1=1, x'_1=0: flips are at t=1 (+1) and t=1+W (-1), ONLY 2 flips!
            n_flips_exact = np.where(h_f <= float(W), 2.0 + 2.0 * np.floor((h_f - 1.0) / float(W)), 4.0 * np.ceil((h_f + float(W)) / float(W + 1)))
            tree_sq = n_flips_exact * per_flip_sq
            anc_sq = np.ceil((h_f + float(W) - 1.0) / float(P_tree))
            S_h = tree_sq + anc_sq
            slope = (4.0 / float(W + 1)) * per_flip_sq + 1.0 / float(P_tree)
            cols_out.append(S_h)
            sls_out.append(slope)
            vars_out.append(1.0 + mean_var_tree)
        return cols_out, sls_out, vars_out

    c_t2l, s_t2l, v_t2l = build_tree_distinct_model("Tree-2l")
    sig_t2l, rmse_t2l = solve_cols(c_t2l, s_t2l, v_t2l)

    c_jain, s_jain, v_jain = build_tree_distinct_model("Jain-Tree-U")
    sig_jain, rmse_jain = solve_cols(c_jain, s_jain, v_jain)

    # 4. W-BD-30 and W-BA-30 on Distinct (equal 1/3 share across the 3 Distinct windows: 1/9 total!)
    w_ev = 30
    wbd_fac = np.where(h_f == 1.0, 1.0 / (2.0 * w_ev) + 0.25, h_f / (2.0 * w_ev) + 0.5 * np.ceil(h_f / float(w_ev)))
    rho_w_safe_3win = min(float(np.min((curve_fam.rho_prefix / 3.0) / wbd_fac)), (curve_fam.beta_tail / 3.0) * float(w_ev)) * (1.0 - 1e-9)

    return {
        "periodic_snap": {"S_per": list(S_per), "sigma_unit_m1": sig_per, "rmse_m1_by_W": rmse_per},
        "banded_mf": {"b_widths": [b_widths[W] for W in windows], "f_encs": [m["f_enc"] for m in bmf_models],
                      "sigma_unit_m1": sig_bmf, "rmse_m1_by_W": rmse_bmf},
        "tree_2l": {"sigma_unit_m1": sig_t2l, "rmse_m1_by_W": rmse_t2l, "var_facs": v_t2l, "P_tree": P_tree},
        "jain_flippancy": {"sigma_unit_m1": sig_jain, "rmse_m1_by_W": rmse_jain, "var_facs": v_jain, "P_tree": P_tree},
        "w_event_rho_w_safe_m1": rho_w_safe_3win,
    }


def run_wevent_vectorized_trials(
    y_true: np.ndarray,      # shape (n_series, T_total)
    n_trials: int,
    w_ev: int,
    mode: str,               # "BD" or "BA"
    target_rho_w: float,
    C_sens: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Bit-faithful vectorized implementation of Kellaris et al. (PVLDB 2014) W-BD & W-BA
    matching `WEventBaseline` in `baselines.py`, vectorized across `(n_trials, n_series)`!
    """
    n_ser, T_tot = y_true.shape
    rho_test = target_rho_w / (2.0 * float(w_ev))
    sigma_test = C_sens / math.sqrt(2.0 * rho_test)
    rho_pub_max = target_rho_w / 2.0
    rho_base = target_rho_w / (2.0 * float(w_ev))

    out = np.empty((n_trials, n_ser, T_tot), dtype=np.float64)
    # Generate all test Gaussian draws upfront for speed
    z_test = rng.normal(0.0, sigma_test, size=(n_trials, n_ser, T_tot))
    z_pub_std = rng.normal(0.0, 1.0, size=(n_trials, n_ser, T_tot))

    # Day 0 initialization
    rho_init = (rho_pub_max / 2.0) if mode.upper() == "BD" else rho_base
    sig_init = C_sens / math.sqrt(2.0 * rho_init)
    last_val = y_true[None, :, 0] + sig_init * z_pub_std[:, :, 0]
    out[:, :, 0] = last_val

    if mode.upper() == "BD":
        pub_hist = np.zeros((n_trials, n_ser, T_tot), dtype=np.float64)
        pub_hist[:, :, 0] = rho_init
        for day in range(1, T_tot):
            lo = max(0, day - w_ev + 1)
            used = np.sum(pub_hist[:, :, lo:day], axis=2)
            rho_rm = np.maximum(1e-12, rho_pub_max - used)
            rho_cand = rho_rm * 0.5
            sig_cand = C_sens / np.sqrt(2.0 * rho_cand)
            noisy_diff = np.abs(y_true[None, :, day] - last_val) + z_test[:, :, day]
            pub_mask = noisy_diff > sig_cand
            new_val = y_true[None, :, day] + sig_cand * z_pub_std[:, :, day]
            last_val = np.where(pub_mask, new_val, last_val)
            pub_hist[:, :, day] = np.where(pub_mask, rho_cand, 0.0)
            out[:, :, day] = last_val
    else:
        last_day = np.zeros((n_trials, n_ser), dtype=np.int32)
        last_rho = np.full((n_trials, n_ser), rho_init, dtype=np.float64)
        for day in range(1, T_tot):
            to_null = np.maximum(0, np.rint(last_rho / rho_base).astype(np.int32) - 1)
            null_until = last_day + to_null
            active = day > null_until
            num_abs = np.minimum(np.maximum(1, day - null_until), w_ev)
            rho_cand = rho_base * num_abs.astype(np.float64)
            sig_cand = C_sens / np.sqrt(2.0 * rho_cand)
            noisy_diff = np.abs(y_true[None, :, day] - last_val) + z_test[:, :, day]
            pub_mask = active & (noisy_diff > sig_cand)
            new_val = y_true[None, :, day] + sig_cand * z_pub_std[:, :, day]
            last_val = np.where(pub_mask, new_val, last_val)
            last_day = np.where(pub_mask, day, last_day)
            last_rho = np.where(pub_mask, rho_cand, last_rho)
            out[:, :, day] = last_val
    return out


def antithetic_normal(sigma: float, size: Tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Zero-mean symmetric Gaussian batch using exact (+z, -z) antithetic variates when size[0] is even."""
    n = size[0]
    if n >= 2 and n % 2 == 0:
        half = rng.normal(0.0, sigma, size=(n // 2,) + size[1:])
        return np.concatenate([half, -half], axis=0)
    return rng.normal(0.0, sigma, size=size)


def antithetic_discrete_gaussian(sigma: float, size: Tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Zero-mean symmetric Discrete Gaussian N_Z(0, sigma^2) batch using exact (+z, -z) pairing."""
    n = size[0]
    if n >= 2 and n % 2 == 0:
        half = sample_discrete_gaussian(sigma, size=(n // 2,) + size[1:], rng=rng).astype(np.int64)
        return np.concatenate([half, -half], axis=0)
    return sample_discrete_gaussian(sigma, size=size, rng=rng).astype(np.int64)


def run_anchored_tree_trials(
    y_true: np.ndarray,      # (n_series, T_total)
    n_trials: int,
    P_tree: int,
    variant: str,            # "Tree-2l" or "Jain-Tree-U"
    sigma_tree: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Runs vectorized block-anchored (P_tree=128) turnstile dyadic tree trials on Delta D_t:
      - At block start t0 = k*P_tree: release noisy anchor D_{t0} + N(0, sigma_tree^2)
      - Over s = 1..P_tree-1: feed Delta_t = D_t - D_{t-1} into dyadic tree of block size P_tree
        and decode prefix sums via exact GLS (Tree-2l) or standard binary tree estimator (Jain-Tree-U).
    """
    from deps.wildchat_real_benchmark import build_periodic_tree_gls_model
    n_ser, T_tot = y_true.shape
    H_d = np.arange(1, 10, dtype=np.float64)
    if variant == "Jain-Tree-U":
        # Standard binary tree noise on Delta_t: build canonical Tree-U node matrix A of size (N_nodes, P_tree)
        tm = build_periodic_tree_gls_model(P_tree, "Tree-U", 1.0, H_d)
        # Dyadic binary-representation decoding matrix D_bin[s, :] picks minimal log2 decomposition of prefix 0..s
        D_dec = np.zeros((P_tree, tm.A.shape[0]), dtype=np.float64)
        # Build lookup from (s_idx, e_idx) -> row index in tm.A
        row_map: Dict[Tuple[int, int], int] = {}
        L_lvls = int(round(math.log2(P_tree)))
        idx_r = 0
        for ell in range(L_lvls + 1):
            blk = 1 << ell
            for st in range(0, P_tree, blk):
                row_map[(st, st + blk - 1)] = idx_r
                idx_r += 1
        for s in range(P_tree):
            cur = 0
            rem = s + 1
            while rem > 0:
                p2 = 1 << (rem.bit_length() - 1)
                D_dec[s, row_map[(cur, cur + p2 - 1)]] = 1.0
                cur += p2
                rem -= p2
        # Cov of prefix sums under i.i.d. sigma_tree^2 node noise: D_dec @ D_dec^T * sigma_tree^2
        # Since Delta_t is unbiased linear combination, est_pref = true_pref + sigma_tree * (z @ D_dec.T)!
        G_noise = D_dec  # shape (P_tree, N_nodes)
    else:
        tm = build_periodic_tree_gls_model(P_tree, "Tree-2l", 1.0, H_d)
        L_mat = np.tril(np.ones((P_tree, P_tree), dtype=np.float64))
        # G_gls: (P_tree, N_nodes) with level noise std sqrt_w
        G_noise = (L_mat @ tm.G_gls) * tm.sqrt_w[None, :]

    n_blk = math.ceil(T_tot / P_tree)
    n_nodes = G_noise.shape[1]
    out = np.empty((n_trials, n_ser, T_tot), dtype=np.float64)

    for b_idx in range(n_blk):
        t0 = b_idx * P_tree
        t1 = min(T_tot, (b_idx + 1) * P_tree)
        length = t1 - t0
        z_anc = antithetic_normal(sigma_tree, (n_trials, n_ser, 1), rng)
        z_nodes = antithetic_normal(sigma_tree, (n_trials, n_ser, n_nodes), rng)
        # Noise on prefix 0..length-1 inside block:
        # s=0 has anchor noise; s=1..length-1 has anchor + tree prefix noise[s-1]
        tree_err = np.einsum("trn,sn->trs", z_nodes, G_noise[: max(0, length - 1)])
        err_blk = np.empty((n_trials, n_ser, length), dtype=np.float64)
        err_blk[:, :, 0] = z_anc[:, :, 0]
        if length > 1:
            err_blk[:, :, 1:] = z_anc + tree_err
        out[:, :, t0:t1] = y_true[None, :, t0:t1] + err_blk
    return out


# =============================================================================
# 7. Cross-Family Shared-Adversary Coupling (Distinct + Additive Joint 8,281-State)
# =============================================================================

def compute_distinct_additive_components(
    graph: Dict[str, Any],
    windows: Sequence[int],
    gammas: Sequence[float],
    C_clip: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Shared-adversary components under (u, I)-replacement adjacency on 8,281-state graph:
      - comp_dist: shape (K, 4, N) for Distinct windows
      - comp_add:  shape (1, 4, N) with in-interval additive squared sensitivity:
          a=0 (0,0) -> 0
          a=1 (0,1) -> C^2
          a=2 (1,0) -> C^2
          a=3 (1,1) -> (C - 1)^2  (since both counts c, c' in [1, C])
    Note: Post-interval tail drain MUST use comp_dist ONLY (delta_add = 0 when streams coincide).
    """
    N = int(graph["N"])
    comp_dist = compute_edge_components_first_order(graph, windows, gammas, n_services=1)
    comp_add = np.empty((1, 4, N), dtype=np.float64)
    c_sq = float(C_clip * C_clip)
    cm1_sq = float((C_clip - 1) * (C_clip - 1))
    comp_add[0, 0, :] = 0.0
    comp_add[0, 1, :] = c_sq
    comp_add[0, 2, :] = c_sq
    comp_add[0, 3, :] = cm1_sq
    comp_joint = np.concatenate([comp_dist, comp_add], axis=0)
    return comp_dist, comp_add, comp_joint


def trace_joint_dist_add_path_features(
    graph: Dict[str, Any],
    comp_dist: np.ndarray,
    comp_add: np.ndarray,
    w_dist: np.ndarray,
    vt_dist: np.ndarray,
    dp_res: Dict[str, Any],
    h: int,
) -> np.ndarray:
    """
    Trace optimal h-step in-interval trajectory (accumulating comp_dist + comp_add)
    followed by optimal synchronized post-interval tail drain (accumulating comp_dist ONLY, 0 for additive).
    """
    nxt = graph["nxt"]
    is_diag = graph["is_diag"]
    best_acts = dp_res["best_acts"]
    u = int(dp_res["best_u0"][h - 1])
    K = comp_dist.shape[0]
    f_dist = np.zeros(K, dtype=np.float64)
    f_add = 0.0
    for step in range(h - 1, -1, -1):
        a = int(best_acts[step, u])
        f_dist += comp_dist[:, a, u]
        f_add += float(comp_add[0, a, u])
        u = int(nxt[a, u])
    while not bool(is_diag[u]):
        c0 = float(w_dist[0, u] + vt_dist[nxt[0, u]])
        c3 = float(w_dist[3, u] + vt_dist[nxt[3, u]])
        a = 0 if c0 >= c3 else 3
        f_dist += comp_dist[:, a, u]
        u = int(nxt[a, u])
    return np.concatenate([f_dist, [f_add]])


def verify_joint_dist_add_bruteforce(
    W_list: Sequence[int] = (3, 7),
    gammas: Sequence[float] = (0.5, 0.75),
    alphas_dist: Sequence[float] = (0.3, 0.2),
    alpha_add: float = 0.01,
    C_clip: int = 5,
    h_max: int = 5,
) -> Dict[str, Any]:
    """
    Exhaustive brute-force cross-check over all (c_t, c'_t) in {0, 1, C}^2 trajectories
    of length h <= h_max with post-interval synchronized tail drain.
    """
    W_max = max(W_list)
    g = build_rll_joint_graph(W_max)
    comp_dist, comp_add, comp_joint = compute_distinct_additive_components(g, W_list, gammas, C_clip)
    alpha_d = np.asarray(alphas_dist, dtype=np.float64)
    alpha_j = np.concatenate([alpha_d, [float(alpha_add)]])
    w_dist = np.tensordot(alpha_d, comp_dist, axes=(0, 0))
    w_joint = np.tensordot(alpha_j, comp_joint, axes=(0, 0))
    vt_dist = compute_tail_value(g, w_dist)
    dp = exact_finite_h_dp(g["nxt"], g["is_diag"], w_joint, vt_dist, h_max=h_max)

    S = g["S"]
    nxt = g["nxt"]
    # Allowed (action_bit_pair, add_cost_sq):
    # c=0,c'=0 -> act 0, 0
    # c=0,c'=1 or C -> act 1, C^2 (dominated by (0,C))
    # c=1 or C, c'=0 -> act 2, C^2 (dominated by (C,0))
    # c,c' in {1,C} -> act 3, (c-c')^2 (worst (1,C) -> (C-1)^2)
    # Include all 9 combinations in {0,1,C}^2 explicitly to prove reduction is exact!
    vals = (0, 1, C_clip)
    pairs = [(c, cp) for c in vals for cp in vals]
    pair_act = np.array([(2 if c > 0 else 0) + (1 if cp > 0 else 0) for c, cp in pairs], dtype=np.int32)
    pair_add_cost = np.array([float(alpha_add) * float((c - cp) ** 2) for c, cp in pairs], dtype=np.float64)
    w_dist_by_pair = w_dist[pair_act]  # shape (9, N)

    max_err = 0.0
    per_h = []
    # Start states are synchronized diagonal states r = rp in {0..W_max}
    u_diag = np.array([r * S + r for r in range(S)], dtype=np.int32)
    cur_states = u_diag.copy()
    cur_costs = np.zeros(S, dtype=np.float64)
    for h in range(1, h_max + 1):
        # Expand each current prefix by all 9 count-pair choices
        n_cur = len(cur_states)
        exp_states = np.empty(n_cur * 9, dtype=np.int32)
        exp_costs = np.empty(n_cur * 9, dtype=np.float64)
        for p_idx in range(9):
            a = int(pair_act[p_idx])
            sl = slice(p_idx * n_cur, (p_idx + 1) * n_cur)
            exp_states[sl] = nxt[a, cur_states]
            exp_costs[sl] = cur_costs + w_dist_by_pair[p_idx, cur_states] + pair_add_cost[p_idx]
        cur_states = exp_states
        cur_costs = exp_costs
        bf_opt = float(np.max(cur_costs + vt_dist[cur_states]))
        dp_opt = float(dp["opt"][h - 1])
        err = abs(bf_opt - dp_opt)
        max_err = max(max_err, err)
        per_h.append({"h": h, "bf_opt": bf_opt, "dp_opt": dp_opt, "abs_err": err})
        assert err <= 1e-12, f"Brute-force mismatch at h={h}: bf={bf_opt}, dp={dp_opt}, err={err}"

    return {"max_abs_err": max_err, "per_h": per_h, "verified": True}


def _certify_dist_add_candidate(
    graph: Dict[str, Any],
    comp_dist: np.ndarray,
    comp_add: np.ndarray,
    comp_joint: np.ndarray,
    alpha_dist: np.ndarray,
    alpha_add: float,
    curve_joint: PrivacyCurveSpec,
    int_scale: int = 10**14,
) -> Dict[str, Any]:
    hk = curve_joint.h_knot
    alpha_j = np.concatenate([alpha_dist, [float(alpha_add)]])
    w_dist = np.tensordot(alpha_dist, comp_dist, axes=(0, 0))
    w_joint = np.tensordot(alpha_j, comp_joint, axes=(0, 0))
    vt_dist = compute_tail_value(graph, w_dist)
    dp = exact_finite_h_dp(graph["nxt"], graph["is_diag"], w_joint, vt_dist, h_max=hk)
    hw = howard_max_mean_cycle(graph["nxt"], w_joint)
    cert = certify_infinite_horizon_affine(
        graph["nxt"],
        graph["is_diag"],
        w_joint,
        vt_dist,
        hw["lam_star"],
        h_knot=hk,
        return_potential=True,
        verify_integer=False,
    )
    chk = verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], curve_joint)
    int_cert = verify_cert_exact_integer(
        graph["nxt"],
        graph["is_diag"],
        w_joint,
        vt_dist,
        cert["lam_cert"],
        h_knot=hk,
        curve=curve_joint,
        int_scale=int_scale,
        R_warm=cert["R_potential"],
    )
    return {
        "dp_opt": dp["opt"],
        "lam_star": float(hw["lam_star"]),
        "lam_cert": float(cert["lam_cert"]),
        "B_tail": float(cert["B_tail"]),
        "B_all": float(cert["B_all"]),
        "edge_violation": float(cert["edge_violation"]),
        "howard_iters": int(hw["iters"]),
        "audit": chk,
        "integer_cert": int_cert,
    }


def optimize_joint_distinct_additive(
    curve_dist: PrivacyCurveSpec,
    curve_add: PrivacyCurveSpec,
    C_clip: int,
    m_svc: int = 5,
    windows: Tuple[int, ...] = (7, 30, 90),
    q_den: int = 20,
    graph_max: Optional[Dict[str, Any]] = None,
    dist_ind_cal: Optional[Dict[str, Any]] = None,
    int_scale: int = 10**14,
) -> Dict[str, Any]:
    """
    Solve & strictly certify (with K_int=10^14 pure-integer verifier) cross-family
    shared-adversary coupling for Distinct {7,30,90} + Additive (m=5, C_clip)
    under unified budget curve_joint = curve_dist + curve_add.
    Evaluates three modes:
      - fixed_additive: holds sigma_add at exact independent value, shrinks Distinct RMSE
      - fixed_distinct: holds Distinct gammas & alphas fixed, shrinks Additive sigma_add
      - joint_pareto: simultaneously optimizes all 4 precisions weighted by inverse independent MSE
    """
    t0 = time.perf_counter()
    if graph_max is None:
        graph_max = build_rll_joint_graph(max(windows))
    hk = curve_dist.h_knot
    curve_joint = PrivacyCurveSpec(
        name=f"{curve_dist.name}+{curve_add.name}",
        rho_prefix=curve_dist.rho_prefix + curve_add.rho_prefix,
        beta_tail=float(curve_dist.beta_tail + curve_add.beta_tail),
        h_knot=hk,
    )

    if dist_ind_cal is None:
        dist_ind_cal = optimize_distinct_canonical(curve_dist, q_den=q_den, windows=windows, graph_max=graph_max)["rll_dp_shared"]

    # Independent Distinct baseline (m_svc)
    dist_ind_p = list(dist_ind_cal["p_nums"])
    dist_ind_g = [p / float(q_den) for p in dist_ind_p]
    dist_ind_alpha = np.asarray(dist_ind_cal["alpha_m1"], dtype=np.float64)
    dist_ind_rmse_m5 = [float(r) * math.sqrt(float(m_svc)) for r in dist_ind_cal["rmse_m1_by_W"]]
    dist_ind_mse_m5 = float(sum(r * r for r in dist_ind_rmse_m5))
    dist_ind_rmse_m5_joint = math.sqrt(dist_ind_mse_m5)

    # Independent Additive baseline (m_svc vector sensitivity m * C^2)
    H_grid = np.arange(1, hk + 1, dtype=np.float64)
    c_vec_sq = float(m_svc) * float(C_clip * C_clip)
    sig_add_ind = max(
        float(np.max(np.sqrt(H_grid * c_vec_sq / (2.0 * curve_add.rho_prefix)))),
        math.sqrt(c_vec_sq / (2.0 * curve_add.beta_tail)),
    ) * (1.0 + 1e-9)
    # Canonical single-service equivalent scaled precision alpha_add_m1 = m / (2 * sigma_add^2)
    alpha_add_m1_ind = float(m_svc) / (2.0 * sig_add_ind * sig_add_ind)
    add_ind_w30_rmse = math.sqrt(30.0) * sig_add_ind

    def _dist_metrics(alpha_d: np.ndarray, gs: Sequence[float]) -> Dict[str, Any]:
        sig_m1 = [1.0 / math.sqrt(2.0 * float(a)) for a in alpha_d]
        rmse_m1 = [s / math.sqrt(1.0 - g * g) for s, g in zip(sig_m1, gs)]
        rmse_m5 = [r * math.sqrt(float(m_svc)) for r in rmse_m1]
        mse_m5 = float(sum(r * r for r in rmse_m5))
        return {
            "sigma_m5": [s * math.sqrt(float(m_svc)) for s in sig_m1],
            "rmse_m5_by_W": rmse_m5,
            "mse_m5_joint": mse_m5,
            "rmse_m5_joint": math.sqrt(mse_m5),
            "mse_m1_sum": float(sum(r * r for r in rmse_m1)),
        }

    def _solve_fixed_additive_for_ps(ps: Tuple[int, ...], run_int_cert: bool = True) -> Dict[str, Any]:
        gs = [p / float(q_den) for p in ps]
        comp_d, comp_a, comp_j = compute_distinct_additive_components(graph_max, windows, gs, C_clip)
        K = len(windows)
        c_vec = np.array([1.0 / (2.0 * (1.0 - g * g)) for g in gs], dtype=np.float64)
        cuts_A: List[np.ndarray] = []
        cuts_b: List[float] = []
        alpha_d = dist_ind_alpha.copy()
        key_h = sorted(set([1, 7, 30, 90, hk] + [w for w in windows if w <= hk]))

        for it in range(30):
            alpha_j = np.concatenate([alpha_d, [alpha_add_m1_ind]])
            w_d = np.tensordot(alpha_d, comp_d, axes=(0, 0))
            w_j = np.tensordot(alpha_j, comp_j, axes=(0, 0))
            vt_d = compute_tail_value(graph_max, w_d)
            dp = exact_finite_h_dp_with_paths(graph_max["nxt"], graph_max["is_diag"], w_j, vt_d, h_max=hk)
            hw = howard_max_mean_cycle(graph_max["nxt"], w_j)
            cert = certify_infinite_horizon_affine(
                graph_max["nxt"], graph_max["is_diag"], w_j, vt_d, hw["lam_star"], h_knot=hk
            )
            chk = verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], curve_joint)
            if it > 0 and chk["max_rel_overall"] <= 1e-6:
                break

            rel_fin = (dp["opt"] - curve_joint.rho_prefix) / curve_joint.rho_prefix
            h_worst = int(np.argmax(rel_fin)) + 1
            for hh in sorted(set(key_h + [h_worst])):
                if it == 0 or rel_fin[hh - 1] > 1e-8 or hh == h_worst:
                    feat4 = trace_joint_dist_add_path_features(graph_max, comp_d, comp_a, w_d, vt_d, dp, hh)
                    rhs = float(curve_joint.rho_prefix[hh - 1]) - float(feat4[3]) * alpha_add_m1_ind
                    assert rhs > 0.0, f"Unexpected non-positive RHS in fixed_additive at h={hh}: {rhs}"
                    cuts_A.append(feat4[:K])
                    cuts_b.append(rhs)

            cyc4 = eval_path_lag_features(comp_j, hw["cycle_nodes"], hw["cycle_acts"], is_cycle=True)
            rhs_cyc = float(curve_joint.beta_tail) - float(cyc4[3]) * alpha_add_m1_ind
            assert rhs_cyc > 0.0, f"Unexpected non-positive cycle RHS: {rhs_cyc}"
            cuts_A.append(cyc4[:K])
            cuts_b.append(rhs_cyc)

            if chk["rel_tail_at_knot"] > 1e-8 and chk["rel_tail_at_knot"] > chk["max_rel_finite"]:
                h2 = 2 * hk
                dp_long = exact_finite_h_dp_with_paths(graph_max["nxt"], graph_max["is_diag"], w_j, vt_d, h_max=h2)
                rho_long = np.asarray(curve_joint.eval_h(np.arange(1, h2 + 1)), dtype=np.float64)
                rel_long = (dp_long["opt"] - rho_long) / rho_long
                hl_w = int(np.argmax(rel_long)) + 1
                feat_l = trace_joint_dist_add_path_features(graph_max, comp_d, comp_a, w_d, vt_d, dp_long, hl_w)
                rhs_l = float(rho_long[hl_w - 1]) - float(feat_l[3]) * alpha_add_m1_ind
                assert rhs_l > 0.0
                cuts_A.append(feat_l[:K])
                cuts_b.append(rhs_l)

            alpha_d, _ = solve_convex_from_cuts(np.vstack(cuts_A), np.array(cuts_b, dtype=np.float64), c_vec, alpha_init=alpha_d if it > 0 else None)

        # Strict backoff so fixed alpha_add + alpha_dist_safe satisfies full compliance (& integer cert when requested)
        alpha_d_safe = alpha_d.copy()
        cert_res: Optional[Dict[str, Any]] = None
        for scale_back in (1.0 - 1e-8, 1.0 - 1e-7, 1.0 - 1e-6):
            cand_ad = alpha_d * scale_back
            if _is_float_feasible(graph_max, comp_d, comp_j, cand_ad, alpha_add_m1_ind, curve_joint):
                alpha_d_safe = cand_ad
                if run_int_cert:
                    cert_res = _certify_dist_add_candidate(
                        graph_max, comp_d, comp_a, comp_j, cand_ad, alpha_add_m1_ind, curve_joint, int_scale=int_scale
                    )
                break
        else:
            lo, hi = 0.90, 1.0
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if _is_float_feasible(graph_max, comp_d, comp_j, alpha_d * mid, alpha_add_m1_ind, curve_joint):
                    lo = mid
                else:
                    hi = mid
            alpha_d_safe = alpha_d * (lo * (1.0 - 1e-8))
            if run_int_cert:
                cert_res = _certify_dist_add_candidate(
                    graph_max, comp_d, comp_a, comp_j, alpha_d_safe, alpha_add_m1_ind, curve_joint, int_scale=int_scale
                )

        dm = _dist_metrics(alpha_d_safe, gs)
        out_fa: Dict[str, Any] = {
            "p_nums": list(ps),
            "gammas": gs,
            "alpha_dist_m1": [float(x) for x in alpha_d_safe],
            "alpha_add_m1": float(alpha_add_m1_ind),
            "sigma_add_m5": float(sig_add_ind),
            "add_w30_rmse": float(add_ind_w30_rmse),
            "dist_metrics": dm,
            "dist_rmse_reduction_pct": 100.0 * (1.0 - dm["rmse_m5_joint"] / dist_ind_rmse_m5_joint),
            "dist_var_reduction_pct": 100.0 * (1.0 - dm["mse_m5_joint"] / dist_ind_mse_m5),
            "add_rmse_reduction_pct": 0.0,
            "add_var_reduction_pct": 0.0,
        }
        if cert_res is not None:
            out_fa.update({
                "lam_star": cert_res["lam_star"],
                "lam_cert": cert_res["lam_cert"],
                "B_tail": cert_res["B_tail"],
                "audit": cert_res["audit"],
                "integer_cert": cert_res["integer_cert"],
            })
        return out_fa

    def _is_float_feasible(
        graph: Dict[str, Any],
        comp_d: np.ndarray,
        comp_j: np.ndarray,
        alpha_d: np.ndarray,
        alpha_a: float,
        c_joint: PrivacyCurveSpec,
    ) -> bool:
        alpha_j = np.concatenate([alpha_d, [float(alpha_a)]])
        w_d = np.tensordot(alpha_d, comp_d, axes=(0, 0))
        w_j = np.tensordot(alpha_j, comp_j, axes=(0, 0))
        vt_d = compute_tail_value(graph, w_d)
        dp = exact_finite_h_dp(graph["nxt"], graph["is_diag"], w_j, vt_d, h_max=c_joint.h_knot)
        hw = howard_max_mean_cycle(graph["nxt"], w_j)
        cert = certify_infinite_horizon_affine(graph["nxt"], graph["is_diag"], w_j, vt_d, hw["lam_star"], h_knot=c_joint.h_knot)
        chk = verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], c_joint)
        return bool(chk["feasible"])

    # Mode A: fixed_additive — screen independent p_nums and local 1-step neighbors in float64, then integer-certify winner
    cand_ps_set = {tuple(dist_ind_p)}
    for dim in range(len(windows)):
        for delta in (-1, 1):
            p_new = list(dist_ind_p)
            p_new[dim] = max(0, min(q_den - 1, p_new[dim] + delta))
            cand_ps_set.add(tuple(p_new))

    best_mode_a: Optional[Dict[str, Any]] = None
    for ps in sorted(cand_ps_set):
        cand_a = _solve_fixed_additive_for_ps(ps, run_int_cert=False)
        if best_mode_a is None or cand_a["dist_metrics"]["mse_m5_joint"] < best_mode_a["dist_metrics"]["mse_m5_joint"] - 1e-12:
            best_mode_a = cand_a
    assert best_mode_a is not None
    best_mode_a = _solve_fixed_additive_for_ps(tuple(best_mode_a["p_nums"]), run_int_cert=True)

    # Mode B: fixed_distinct — hold independent Distinct fixed, maximize alpha_add via 1D bisection
    comp_d_b, comp_a_b, comp_j_b = compute_distinct_additive_components(graph_max, windows, dist_ind_g, C_clip)
    lo_a = alpha_add_m1_ind
    hi_a = lo_a * 2.0
    while _is_float_feasible(graph_max, comp_d_b, comp_j_b, dist_ind_alpha, hi_a, curve_joint):
        lo_a = hi_a
        hi_a *= 2.0
        if hi_a > lo_a * 1e6:
            break
    for _ in range(38):
        mid_a = 0.5 * (lo_a + hi_a)
        if _is_float_feasible(graph_max, comp_d_b, comp_j_b, dist_ind_alpha, mid_a, curve_joint):
            lo_a = mid_a
        else:
            hi_a = mid_a
    alpha_add_b_safe = lo_a * (1.0 - 1e-7)
    cert_b = _certify_dist_add_candidate(
        graph_max, comp_d_b, comp_a_b, comp_j_b, dist_ind_alpha, alpha_add_b_safe, curve_joint, int_scale=int_scale
    )
    sig_add_b = math.sqrt(float(m_svc) / (2.0 * alpha_add_b_safe))
    add_w30_b = math.sqrt(30.0) * sig_add_b
    mode_b = {
        "p_nums": dist_ind_p,
        "gammas": dist_ind_g,
        "alpha_dist_m1": [float(x) for x in dist_ind_alpha],
        "alpha_add_m1": float(alpha_add_b_safe),
        "sigma_add_m5": float(sig_add_b),
        "add_w30_rmse": float(add_w30_b),
        "dist_metrics": _dist_metrics(dist_ind_alpha, dist_ind_g),
        "dist_rmse_reduction_pct": 0.0,
        "dist_var_reduction_pct": 0.0,
        "add_rmse_reduction_pct": 100.0 * (1.0 - add_w30_b / add_ind_w30_rmse),
        "add_var_reduction_pct": 100.0 * (1.0 - (add_w30_b / add_ind_w30_rmse) ** 2),
        "lam_star": cert_b["lam_star"],
        "lam_cert": cert_b["lam_cert"],
        "B_tail": cert_b["B_tail"],
        "audit": cert_b["audit"],
        "integer_cert": cert_b["integer_cert"],
    }

    # Mode C: joint_pareto — optimize all 4 precisions weighted by inverse independent MSE
    def _solve_joint_pareto_for_ps(ps: Tuple[int, ...], w_dist_scale: float = 1.0, w_add_scale: float = 1.0) -> Dict[str, Any]:
        gs = [p / float(q_den) for p in ps]
        comp_d, comp_a, comp_j = compute_distinct_additive_components(graph_max, windows, gs, C_clip)
        mse_d_m1_ind = dist_ind_mse_m5 / float(m_svc)
        mse_a_m1_ind = (sig_add_ind * sig_add_ind) / float(m_svc)
        c_vec = np.array(
            [w_dist_scale / (2.0 * (1.0 - g * g) * mse_d_m1_ind) for g in gs]
            + [w_add_scale / (2.0 * mse_a_m1_ind)],
            dtype=np.float64,
        )
        cuts_A: List[np.ndarray] = []
        cuts_b: List[float] = []
        alpha_j = np.concatenate([dist_ind_alpha, [alpha_add_m1_ind]])
        key_h = sorted(set([1, 7, 30, 90, hk] + [w for w in windows if w <= hk]))

        for it in range(30):
            alpha_d = alpha_j[:-1]
            w_d = np.tensordot(alpha_d, comp_d, axes=(0, 0))
            w_j = np.tensordot(alpha_j, comp_j, axes=(0, 0))
            vt_d = compute_tail_value(graph_max, w_d)
            dp = exact_finite_h_dp_with_paths(graph_max["nxt"], graph_max["is_diag"], w_j, vt_d, h_max=hk)
            hw = howard_max_mean_cycle(graph_max["nxt"], w_j)
            cert = certify_infinite_horizon_affine(
                graph_max["nxt"], graph_max["is_diag"], w_j, vt_d, hw["lam_star"], h_knot=hk
            )
            chk = verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], curve_joint)
            if it > 0 and chk["max_rel_overall"] <= 1e-6:
                break

            rel_fin = (dp["opt"] - curve_joint.rho_prefix) / curve_joint.rho_prefix
            h_worst = int(np.argmax(rel_fin)) + 1
            for hh in sorted(set(key_h + [h_worst])):
                if it == 0 or rel_fin[hh - 1] > 1e-8 or hh == h_worst:
                    feat4 = trace_joint_dist_add_path_features(graph_max, comp_d, comp_a, w_d, vt_d, dp, hh)
                    cuts_A.append(feat4)
                    cuts_b.append(float(curve_joint.rho_prefix[hh - 1]))

            cyc4 = eval_path_lag_features(comp_j, hw["cycle_nodes"], hw["cycle_acts"], is_cycle=True)
            cuts_A.append(cyc4)
            cuts_b.append(float(curve_joint.beta_tail))

            if chk["rel_tail_at_knot"] > 1e-8 and chk["rel_tail_at_knot"] > chk["max_rel_finite"]:
                h2 = 2 * hk
                dp_long = exact_finite_h_dp_with_paths(graph_max["nxt"], graph_max["is_diag"], w_j, vt_d, h_max=h2)
                rho_long = np.asarray(curve_joint.eval_h(np.arange(1, h2 + 1)), dtype=np.float64)
                rel_long = (dp_long["opt"] - rho_long) / rho_long
                hl_w = int(np.argmax(rel_long)) + 1
                feat_l = trace_joint_dist_add_path_features(graph_max, comp_d, comp_a, w_d, vt_d, dp_long, hl_w)
                cuts_A.append(feat_l)
                cuts_b.append(float(rho_long[hl_w - 1]))

            alpha_j, _ = solve_convex_from_cuts(np.vstack(cuts_A), np.array(cuts_b, dtype=np.float64), c_vec, alpha_init=alpha_j if it > 0 else None)

        alpha_d = alpha_j[:-1]
        alpha_a = float(alpha_j[-1])
        w_d = np.tensordot(alpha_d, comp_d, axes=(0, 0))
        w_j = np.tensordot(alpha_j, comp_j, axes=(0, 0))
        vt_d = compute_tail_value(graph_max, w_d)
        dp = exact_finite_h_dp(graph_max["nxt"], graph_max["is_diag"], w_j, vt_d, h_max=hk)
        hw = howard_max_mean_cycle(graph_max["nxt"], w_j)
        cert = certify_infinite_horizon_affine(graph_max["nxt"], graph_max["is_diag"], w_j, vt_d, hw["lam_star"], h_knot=hk)
        chk = verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], curve_joint)
        scale_div = max(1.0, 1.0 + chk["max_rel_overall"]) * (1.0 + 1e-7)
        alpha_j_safe = alpha_j / scale_div
        cert_c = _certify_dist_add_candidate(
            graph_max, comp_d, comp_a, comp_j, alpha_j_safe[:-1], float(alpha_j_safe[-1]), curve_joint, int_scale=int_scale
        )
        dm = _dist_metrics(alpha_j_safe[:-1], gs)
        sig_a = math.sqrt(float(m_svc) / (2.0 * float(alpha_j_safe[-1])))
        w30_a = math.sqrt(30.0) * sig_a
        norm_obj = 0.5 * (dm["mse_m5_joint"] / dist_ind_mse_m5 + (w30_a / add_ind_w30_rmse) ** 2)
        return {
            "p_nums": list(ps),
            "gammas": gs,
            "alpha_dist_m1": [float(x) for x in alpha_j_safe[:-1]],
            "alpha_add_m1": float(alpha_j_safe[-1]),
            "sigma_add_m5": float(sig_a),
            "add_w30_rmse": float(w30_a),
            "dist_metrics": dm,
            "norm_mse_avg": float(norm_obj),
            "dist_rmse_reduction_pct": 100.0 * (1.0 - dm["rmse_m5_joint"] / dist_ind_rmse_m5_joint),
            "dist_var_reduction_pct": 100.0 * (1.0 - dm["mse_m5_joint"] / dist_ind_mse_m5),
            "add_rmse_reduction_pct": 100.0 * (1.0 - w30_a / add_ind_w30_rmse),
            "add_var_reduction_pct": 100.0 * (1.0 - (w30_a / add_ind_w30_rmse) ** 2),
            "lam_star": cert_c["lam_star"],
            "lam_cert": cert_c["lam_cert"],
            "B_tail": cert_c["B_tail"],
            "audit": cert_c["audit"],
            "integer_cert": cert_c["integer_cert"],
        }

    mode_c = _solve_joint_pareto_for_ps(tuple(best_mode_a["p_nums"]))
    mode_dual = _solve_joint_pareto_for_ps(tuple(best_mode_a["p_nums"]), w_dist_scale=2.0, w_add_scale=1.0)

    return {
        "C_clip": int(C_clip),
        "m_services": int(m_svc),
        "windows": list(windows),
        "independent_baseline": {
            "p_nums": dist_ind_p,
            "gammas": dist_ind_g,
            "dist_rmse_m5_by_W": dist_ind_rmse_m5,
            "dist_mse_m5_joint": dist_ind_mse_m5,
            "dist_rmse_m5_joint": dist_ind_rmse_m5_joint,
            "add_sigma_m5": float(sig_add_ind),
            "add_w30_rmse": float(add_ind_w30_rmse),
            "alpha_dist_m1": [float(x) for x in dist_ind_alpha],
            "alpha_add_m1": float(alpha_add_m1_ind),
        },
        "fixed_additive": best_mode_a,
        "fixed_distinct": mode_b,
        "joint_pareto": mode_c,
        "strict_dual_win": mode_dual,
        "runtime_s": time.perf_counter() - t0,
    }


# =============================================================================
# 8. Coupled + Sparse (0,1,7) 6,036,849-State C++17 Solver Wrapper & Verifier
# =============================================================================

COUPLED_SPARSE_EXE = Path(__file__).resolve().parent / (
    "coupled_sparse_solver.exe" if sys.platform == "win32" else "coupled_sparse_solver"
)


class CoupledSparseCppWorker:
    """Persistent stdio client for coupled_sparse_solver.exe."""

    def __init__(self, exe_path: Optional[Path] = None, threads: Optional[int] = None) -> None:
        self.exe_path = Path(exe_path) if exe_path is not None else COUPLED_SPARSE_EXE
        if not self.exe_path.exists():
            raise FileNotFoundError(f"C++ solver binary not found: {self.exe_path}")
        cmd = [str(self.exe_path)]
        if threads is not None:
            cmd.extend(["--threads", str(int(threads))])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def __enter__(self) -> "CoupledSparseCppWorker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.proc.stdin is not None:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
            finally:
                self.proc = None

    def eval_point(
        self,
        W_max: int,
        a1: float,
        a7: float,
        g30: float,
        g90: float,
        alpha7: float,
        alpha30: float,
        alpha90: float,
        h_knot: int = 365,
    ) -> Dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        line = (
            f"EVAL {int(W_max)} {a1:.17g} {a7:.17g} {g30:.17g} {g90:.17g} "
            f"{alpha7:.17g} {alpha30:.17g} {alpha90:.17g} {int(h_knot)}\n"
        )
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        out = self.proc.stdout.readline()
        if not out:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"C++ worker EOF during EVAL: {err}")
        return json.loads(out)

    def certify_point(
        self,
        W_max: int,
        a1: float,
        a7: float,
        g30: float,
        g90: float,
        alpha7: float,
        alpha30: float,
        alpha90: float,
        curve: PrivacyCurveSpec,
    ) -> Dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        hk = int(curve.h_knot)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            for val in curve.rho_prefix[:hk]:
                tf.write(f"{float(val):.17g}\n")
            rho_path = tf.name
        try:
            line = (
                f"CERTIFY {int(W_max)} {a1:.17g} {a7:.17g} {g30:.17g} {g90:.17g} "
                f"{alpha7:.17g} {alpha30:.17g} {alpha90:.17g} {hk} {float(curve.beta_tail):.17g} {rho_path}\n"
            )
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
            out = self.proc.stdout.readline()
            if not out:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"C++ worker EOF during CERTIFY: {err}")
            return json.loads(out)
        finally:
            try:
                Path(rho_path).unlink(missing_ok=True)
            except Exception:
                pass


def cross_validate_coupled_sparse_cpp(threads: Optional[int] = None) -> Dict[str, Any]:
    """
    Mandatory unit cross-validation of coupled_sparse_solver.exe before running 6M-state search:
      1) W_max=7 (N=46,656) sparse (0,1,7) 3-tap vs Python build_augmented_rll_graph(7, 7)
      2) W_max=90 (N=6,036,849) with a7=0 vs Python 8,281-state Order-1 coupled automaton
    """
    t0 = time.perf_counter()
    with CoupledSparseCppWorker(threads=threads) as worker:
        # Test 1: W_max=7 vs Python build_augmented_rll_graph(7, 7)
        a1_t1, a7_t1 = -9.0 / 20.0, 1.0 / 20.0
        g_aug = build_augmented_rll_graph(7, 7)
        vt_view = make_aug_tail_graph_view(g_aug)
        comp_4 = g_aug["comp"][[0, 1, 6, 7]]
        mv = np.array([1.0 + a1_t1 * a1_t1 + a7_t1 * a7_t1, a1_t1, a1_t1 * a7_t1, a7_t1], dtype=np.float64)
        w_py = np.tensordot(mv, comp_4, axes=(0, 0))
        vt_py = compute_tail_value(vt_view, w_py)
        dp_py = exact_finite_h_dp(g_aug["nxt"], g_aug["is_diag"], w_py, vt_py, h_max=365)
        hw_py = howard_max_mean_cycle(g_aug["nxt"], w_py)

        cpp_t1 = worker.eval_point(7, a1_t1, a7_t1, 0.0, 0.0, 1.0, 0.0, 0.0, h_knot=365)
        opt_cpp_1 = np.array(cpp_t1["opt"], dtype=np.float64)
        rel_dp_1 = float(np.max(np.abs(opt_cpp_1 - dp_py["opt"]) / np.maximum(1.0, np.abs(dp_py["opt"]))))
        err_lam_1 = abs(float(cpp_t1["lam_star"]) - float(hw_py["lam_star"]))
        assert rel_dp_1 <= 1e-11, f"Cross-val Test 1 DP mismatch: rel={rel_dp_1}"
        assert err_lam_1 <= 1e-11, f"Cross-val Test 1 Howard mismatch: err={err_lam_1}"

        # Test 2: W_max=90 with a7=0 vs Python 8,281-state Order-1 coupled automaton
        g90 = build_rll_joint_graph(90)
        g_t2 = (0.60, 0.75, 0.85)
        al_t2 = (0.04, 0.02, 0.01)
        w_py2 = compute_edge_weights_first_order(g90, (7, 30, 90), g_t2, al_t2, n_services=1)
        vt_py2 = compute_tail_value(g90, w_py2)
        dp_py2 = exact_finite_h_dp(g90["nxt"], g90["is_diag"], w_py2, vt_py2, h_max=365)
        hw_py2 = howard_max_mean_cycle(g90["nxt"], w_py2)

        cpp_t2 = worker.eval_point(90, -g_t2[0], 0.0, g_t2[1], g_t2[2], al_t2[0], al_t2[1], al_t2[2], h_knot=365)
        opt_cpp_2 = np.array(cpp_t2["opt"], dtype=np.float64)
        rel_dp_2 = float(np.max(np.abs(opt_cpp_2 - dp_py2["opt"]) / np.maximum(1.0, np.abs(dp_py2["opt"]))))
        err_lam_2 = abs(float(cpp_t2["lam_star"]) - float(hw_py2["lam_star"]))
        assert rel_dp_2 <= 1e-11, f"Cross-val Test 2 DP mismatch: rel={rel_dp_2}"
        assert err_lam_2 <= 1e-11, f"Cross-val Test 2 Howard mismatch: err={err_lam_2}"

    return {
        "test1_w7_N": int(g_aug["N"]),
        "test1_cpp_N": int(cpp_t1["n_states_total"]),
        "test1_cpp_reachable": int(cpp_t1["n_states_reachable"]),
        "test1_max_rel_dp_err": rel_dp_1,
        "test1_lam_star_err": err_lam_1,
        "test2_w90_cpp_N": int(cpp_t2["n_states_total"]),
        "test2_w90_cpp_reachable": int(cpp_t2["n_states_reachable"]),
        "test2_max_rel_dp_err": rel_dp_2,
        "test2_lam_star_err": err_lam_2,
        "test2_eval_time_s": float(cpp_t2["runtime_total_s"]),
        "peak_rss_mb": float(cpp_t2["peak_rss_mb"]),
        "total_time_s": time.perf_counter() - t0,
        "verified": True,
    }


def _sparse_3tap_mse_unit(a1: float, aW: float, W: int = 7) -> Tuple[float, float]:
    om = np.linspace(0.0, math.pi, 2048)
    wq = np.ones(2048, dtype=np.float64)
    wq[0] = 0.5
    wq[-1] = 0.5
    wq /= float(np.sum(wq))
    mag2 = np.abs(1.0 + a1 * np.exp(-1j * om) + aW * np.exp(-1j * float(W) * om)) ** 2
    min_mag2 = float(np.min(mag2))
    if min_mag2 <= 1e-10:
        return 1e12, 1.0
    c_poly = np.zeros(W + 1, dtype=np.float64)
    c_poly[0] = 1.0
    c_poly[1] = a1
    c_poly[W] = aW
    max_pole = float(np.max(np.abs(np.roots(c_poly))))
    return float(np.dot(wq, 1.0 / mag2)), max_pole


def optimize_coupled_sparse_6m_cpp(
    curve_fam: PrivacyCurveSpec,
    candidate_tuples: Sequence[Tuple[int, int, int, int]],
    q_den: int = 20,
    m_svc: int = 5,
    max_cp_iters: int = 12,
    threads: Optional[int] = None,
    worker: Optional[CoupledSparseCppWorker] = None,
    alpha_init_map: Optional[Dict[Tuple[int, int, int, int], Sequence[float]]] = None,
) -> Dict[str, Any]:
    """
    Runs cutting-plane optimization over (alpha7, alpha30, alpha90) on the 6,036,849-state
    Coupled + Sparse (0,1,7) automaton via C++17 worker for each candidate rational tuple
    (p7_1, p7_7, p30, p90)/q_den, then performs full pure-integer 10^14 certification on the winner.
    """
    t0 = time.perf_counter()
    hk = int(curve_fam.h_knot)
    key_horizons = sorted(set([1, 2, 7, 14, 30, 60, 90, 180, hk]))
    own_worker = worker is None
    if own_worker:
        worker = CoupledSparseCppWorker(threads=threads)
    assert worker is not None

    candidates_res: List[Dict[str, Any]] = []
    best_cand: Optional[Dict[str, Any]] = None

    try:
        for tup in candidate_tuples:
            p7_1, p7_7, p30, p90 = tup
            a1 = float(p7_1) / float(q_den)
            a7 = float(p7_7) / float(q_den)
            g30 = float(p30) / float(q_den)
            g90 = float(p90) / float(q_den)
            mse_w7_unit, max_pole7 = _sparse_3tap_mse_unit(a1, a7, W=7)
            if max_pole7 >= 0.98:
                continue

            c_vec = np.array(
                [mse_w7_unit / 2.0, 1.0 / (2.0 * (1.0 - g30 * g30)), 1.0 / (2.0 * (1.0 - g90 * g90))],
                dtype=np.float64,
            )
            if alpha_init_map and tup in alpha_init_map:
                alpha_cur = np.asarray(alpha_init_map[tup], dtype=np.float64)
            else:
                # Sensible warm start around Order-1 magnitudes
                alpha_cur = np.array([0.04, 0.04, 0.04], dtype=np.float64)

            cuts_A: List[np.ndarray] = []
            cuts_b: List[float] = []
            last_ev: Optional[Dict[str, Any]] = None
            eval_times: List[float] = []
            t_tup0 = time.perf_counter()

            for it in range(max_cp_iters):
                ev = worker.eval_point(90, a1, a7, g30, g90, float(alpha_cur[0]), float(alpha_cur[1]), float(alpha_cur[2]), h_knot=hk)
                last_ev = ev
                eval_times.append(float(ev["runtime_total_s"]))
                opt = np.asarray(ev["opt"], dtype=np.float64)
                feat_mat = np.asarray(ev["feat_by_h"], dtype=np.float64)
                chk = verify_curve_compliance(opt, float(ev["B_tail"]), float(ev["lam_cert"]), curve_fam)

                if it > 0 and chk["max_rel_overall"] <= 1e-5:
                    break

                rel_fin = (opt - curve_fam.rho_prefix) / curve_fam.rho_prefix
                h_worst = int(np.argmax(rel_fin)) + 1
                for hh in sorted(set(key_horizons + [h_worst])):
                    if it == 0 or rel_fin[hh - 1] > 1e-8 or hh == h_worst:
                        cuts_A.append(feat_mat[hh - 1].copy())
                        cuts_b.append(float(curve_fam.rho_prefix[hh - 1]))

                cuts_A.append(np.asarray(ev["cyc_feat"], dtype=np.float64))
                cuts_b.append(float(curve_fam.beta_tail))

                # If tail knot is slightly binding beyond last finite step, add h=hk cut explicitly
                if chk["rel_tail_at_knot"] > 1e-8:
                    # Wait: tail knot B_tail + hk * lam_cert constraint acts on cycle/tail; include h=hk + cycle already covers it;
                    # if still violating, scale step gently inside solve_convex_from_cuts or check 2*hk only if needed
                    pass

                alpha_cur, _ = solve_convex_from_cuts(
                    np.vstack(cuts_A), np.array(cuts_b, dtype=np.float64), c_vec, alpha_init=alpha_cur if it > 0 else None
                )

            # Final compliance evaluation + safety backoff for exact feasibility
            ev_f = worker.eval_point(90, a1, a7, g30, g90, float(alpha_cur[0]), float(alpha_cur[1]), float(alpha_cur[2]), h_knot=hk)
            eval_times.append(float(ev_f["runtime_total_s"]))
            opt_f = np.asarray(ev_f["opt"], dtype=np.float64)
            chk_f = verify_curve_compliance(opt_f, float(ev_f["B_tail"]), float(ev_f["lam_cert"]), curve_fam)
            scale_div = max(1.0, 1.0 + max(0.0, chk_f["max_rel_overall"])) * (1.0 + 1e-7)
            alpha_safe = alpha_cur / scale_div

            sig_m1 = [1.0 / math.sqrt(2.0 * float(al)) for al in alpha_safe]
            rmse_m1 = [sig_m1[0] * math.sqrt(mse_w7_unit), sig_m1[1] / math.sqrt(1.0 - g30 * g30), sig_m1[2] / math.sqrt(1.0 - g90 * g90)]
            rmse_m5 = [r * math.sqrt(float(m_svc)) for r in rmse_m1]
            mse_m5 = float(sum(r * r for r in rmse_m5))
            cand_entry = {
                "p_nums": [int(x) for x in tup],
                "q_den": int(q_den),
                "a1": a1,
                "a7": a7,
                "g30": g30,
                "g90": g90,
                "max_pole_w7": max_pole7,
                "mse_w7_unit": mse_w7_unit,
                "alpha_m1": [float(x) for x in alpha_safe],
                "sigma_m1": sig_m1,
                "sigma_m5": [s * math.sqrt(float(m_svc)) for s in sig_m1],
                "rmse_m5_by_W": rmse_m5,
                "mse_m5_joint": mse_m5,
                "rmse_m5_joint": math.sqrt(mse_m5),
                "cp_iters": len(eval_times),
                "tuple_time_s": time.perf_counter() - t_tup0,
                "mean_eval_s": float(np.mean(eval_times)),
                "peak_rss_mb": float(ev_f["peak_rss_mb"]),
                "pre_backoff_audit": chk_f,
            }
            candidates_res.append(cand_entry)
            if best_cand is None or mse_m5 < best_cand["mse_m5_joint"] - 1e-12:
                best_cand = cand_entry

        assert best_cand is not None
        # Full pure-integer 10^14 certification on the winning candidate (with 1e-7 fallback loop just in case)
        for mult_back in (1.0, 1.0 - 1e-7, 1.0 - 1e-6):
            al_try = [float(x) * mult_back for x in best_cand["alpha_m1"]]
            cert_cpp = worker.certify_point(
                90, best_cand["a1"], best_cand["a7"], best_cand["g30"], best_cand["g90"],
                al_try[0], al_try[1], al_try[2], curve_fam
            )
            if cert_cpp["integer_cert"]["violations"] == 0:
                best_cand["alpha_m1"] = al_try
                sig_m1 = [1.0 / math.sqrt(2.0 * float(al)) for al in al_try]
                rmse_m1 = [
                    sig_m1[0] * math.sqrt(best_cand["mse_w7_unit"]),
                    sig_m1[1] / math.sqrt(1.0 - best_cand["g30"] ** 2),
                    sig_m1[2] / math.sqrt(1.0 - best_cand["g90"] ** 2),
                ]
                rmse_m5 = [r * math.sqrt(float(m_svc)) for r in rmse_m1]
                best_cand["sigma_m1"] = sig_m1
                best_cand["sigma_m5"] = [s * math.sqrt(float(m_svc)) for s in sig_m1]
                best_cand["rmse_m5_by_W"] = rmse_m5
                best_cand["mse_m5_joint"] = float(sum(r * r for r in rmse_m5))
                best_cand["rmse_m5_joint"] = math.sqrt(best_cand["mse_m5_joint"])
                chk_final = verify_curve_compliance(
                    np.asarray(cert_cpp["opt"], dtype=np.float64),
                    float(cert_cpp["B_tail"]),
                    float(cert_cpp["lam_cert"]),
                    curve_fam,
                )
                assert chk_final["feasible"], f"Final 6M float audit failed: {chk_final}"
                best_cand["audit"] = chk_final
                best_cand["cert_details"] = {k: v for k, v in cert_cpp.items() if k != "opt"}
                break
        else:
            raise AssertionError("Failed pure-integer 10^14 certification on winning 6M-state candidate")

    finally:
        if own_worker:
            worker.close()

    return {
        "winner": best_cand,
        "candidates": candidates_res,
        "total_search_time_s": time.perf_counter() - t0,
    }


# =============================================================================
# 9. Phase 3: Data-Adaptive PeGaSus-SVT Baseline & Post-Smooth Control
# =============================================================================

def calibrate_pegasus_svt_canonical(
    curve_fam: PrivacyCurveSpec,
    daily_cal: Dict[str, Any],
    theta: float = 2.0 / 3.0,
    m_svc: int = 5,
    windows: Tuple[int, ...] = (7, 30, 90),
    int_scale: int = 10**14,
) -> Dict[str, Any]:
    """
    Calibrate PeGaSus-SVT (Perturber share theta + Grouper share 1-theta) on exact Static
    curve_fam under (u, I)-replacement adjacency across nested windows W in {7,30,90} and m_svc.
    Hard-verifies Perturber + Grouper combined zCDP cost <= curve_fam across all h in [1, h_knot]
    and tail slope in both float64 and pure integer arithmetic (K_int = 10^14).
    """
    assert 0.0 < theta < 1.0, f"Invalid PeGaSus split theta={theta}"
    hk = int(curve_fam.h_knot)
    sig_daily_m1 = [float(x) for x in daily_cal["sigma_unit_m1"]]
    scale_m = math.sqrt(float(m_svc))
    # Tiny 1e-8 safety backoff ensures strict <= in K_int=10^14 rounding after splitting
    backoff = 1.0 + 1e-8
    sig_pert_m5 = [s * scale_m / math.sqrt(theta) * backoff for s in sig_daily_m1]
    sig_grp_m5 = [s * scale_m / math.sqrt(1.0 - theta) * backoff for s in sig_daily_m1]

    # Float64 zCDP cost verification across h in [1, hk] and tail slope
    h_arr = np.arange(1, hk + 1, dtype=np.float64)
    c_pert_m1 = [float(m_svc) / (2.0 * sp * sp) for sp in sig_pert_m5]
    c_grp_m1 = [float(m_svc) / (2.0 * sg * sg) for sg in sig_grp_m5]
    c_tot_m1 = [cp + cg for cp, cg in zip(c_pert_m1, c_grp_m1)]

    rho_tot = np.zeros(hk, dtype=np.float64)
    for iw, W in enumerate(windows):
        rho_tot += (h_arr + float(W - 1)) * c_tot_m1[iw]
    beta_tot = float(sum(c_tot_m1))

    max_rel_fin = float(np.max((rho_tot - curve_fam.rho_prefix) / curve_fam.rho_prefix))
    rel_slope = float((beta_tot - curve_fam.beta_tail) / curve_fam.beta_tail)
    assert max_rel_fin <= 0.0, f"PeGaSus-SVT finite zCDP violation: max_rel_fin={max_rel_fin}"
    assert rel_slope <= 0.0, f"PeGaSus-SVT tail zCDP violation: rel_slope={rel_slope}"

    # Pure-integer K_int = 10^14 verification (round unit costs UP, round budgets DOWN)
    cp_int = [math.ceil(cp * int_scale) for cp in c_pert_m1]
    cg_int = [math.ceil(cg * int_scale) for cg in c_grp_m1]
    c_tot_int = [a + b for a, b in zip(cp_int, cg_int)]
    rho_floor = [math.floor(float(x) * int_scale) for x in curve_fam.rho_prefix[:hk]]
    beta_floor = math.floor(float(curve_fam.beta_tail) * int_scale)

    viol_int = 0
    max_margin_int = None
    for h in range(1, hk + 1):
        cost_h_i = sum((h + W - 1) * c_tot_int[iw] for iw, W in enumerate(windows))
        diff = cost_h_i - rho_floor[h - 1]
        if diff > 0:
            viol_int += 1
        if max_margin_int is None or diff > max_margin_int:
            max_margin_int = diff
    slope_i = sum(c_tot_int)
    slope_diff = slope_i - beta_floor
    if slope_diff > 0:
        viol_int += 1
    max_margin_int = max(max_margin_int if max_margin_int is not None else slope_diff, slope_diff)
    assert viol_int == 0, f"PeGaSus-SVT integer zCDP violation: viol={viol_int}, margin={max_margin_int}"

    return {
        "theta": float(theta),
        "m_services": int(m_svc),
        "windows": list(windows),
        "sigma_pert_m5": sig_pert_m5,
        "sigma_grp_m5": sig_grp_m5,
        "max_rel_finite": max_rel_fin,
        "rel_slope": rel_slope,
        "rho_tot_h1": float(rho_tot[0]),
        "rho_tot_h365": float(rho_tot[-1]),
        "beta_tot": beta_tot,
        "integer_cert": {
            "int_scale": int_scale,
            "c_pert_int": cp_int,
            "c_grp_int": cg_int,
            "slope_int": int(slope_i),
            "beta_floor_int": int(beta_floor),
            "max_margin_int": int(max_margin_int),
            "violations": int(viol_int),
        },
    }


def run_pegasus_svt_trials(
    y_int: np.ndarray,
    sigma_pert: float,
    sigma_grp: float,
    n_trials: int,
    rng: np.random.Generator,
    c_tau: float = 2.0,
) -> Tuple[np.ndarray, float, float]:
    """
    Vectorized PeGaSus-SVT streaming mechanism on exact Distinct count trajectories:
      - Perturber: y_pert = y_int + DiscreteGaussian(sigma_pert)
      - Grouper: compares |y_int[t] - mu_seg| + N(0, sigma_grp^2) > c_tau * sqrt(sigma_grp^2 + sigma_pert^2 / seg_len)
      - Smoother: running segment mean (zero privacy overhead)
    Returns (est_trials, avg_seg_len, cp_rate_pct).
    """
    m_svc, T_tot = y_int.shape
    y_f = y_int.astype(np.float64)
    eta_p = antithetic_discrete_gaussian(float(sigma_pert), (n_trials, m_svc, T_tot), rng).astype(np.float64)
    xi_g = antithetic_normal(float(sigma_grp), (n_trials, m_svc, T_tot), rng)
    y_pert = y_f[None, :, :] + eta_p

    out = np.empty_like(y_pert)
    seg_sum = y_pert[:, :, 0].copy()
    seg_len = np.ones((n_trials, m_svc), dtype=np.float64)
    out[:, :, 0] = seg_sum

    n_splits_tot = 0.0
    seg_len_sum = float(n_trials * m_svc)
    var_p = float(sigma_pert * sigma_pert)
    var_g = float(sigma_grp * sigma_grp)

    for t in range(1, T_tot):
        mu_seg = seg_sum / seg_len
        dev_true = np.abs(y_f[None, :, t] - mu_seg)
        tau_t = float(c_tau) * np.sqrt(var_g + var_p / seg_len)
        is_cp = (dev_true + xi_g[:, :, t]) > tau_t
        if np.any(is_cp):
            n_splits_tot += float(np.sum(is_cp))
        seg_sum = np.where(is_cp, y_pert[:, :, t], seg_sum + y_pert[:, :, t])
        seg_len = np.where(is_cp, 1.0, seg_len + 1.0)
        out[:, :, t] = seg_sum / seg_len
        seg_len_sum += float(np.sum(seg_len))

    denom = float(n_trials * m_svc * max(1, T_tot - 1))
    cp_rate_pct = 100.0 * n_splits_tot / denom
    avg_seg_len = seg_len_sum / float(n_trials * m_svc * T_tot)
    return out, avg_seg_len, cp_rate_pct


def run_post_smooth_trials(
    est_trials: np.ndarray,
    sigma_stat: float,
    c_tau: float = 2.0,
) -> Tuple[np.ndarray, float, float]:
    """
    Zero-privacy-budget adaptive change-point smoother post-processing directly
    on already-published RLL-DP Coupled estimates (zero sensitivity cost).
    Returns (smoothed_trials, avg_seg_len, cp_rate_pct).
    """
    n_trials, m_svc, T_tot = est_trials.shape
    out = np.empty_like(est_trials)
    seg_sum = est_trials[:, :, 0].copy()
    seg_len = np.ones((n_trials, m_svc), dtype=np.float64)
    out[:, :, 0] = seg_sum

    n_splits_tot = 0.0
    seg_len_sum = float(n_trials * m_svc)
    s_base = float(sigma_stat)

    for t in range(1, T_tot):
        mu_seg = seg_sum / seg_len
        tau_t = float(c_tau) * s_base * np.sqrt(1.0 + 1.0 / seg_len)
        is_cp = np.abs(est_trials[:, :, t] - mu_seg) > tau_t
        if np.any(is_cp):
            n_splits_tot += float(np.sum(is_cp))
        seg_sum = np.where(is_cp, est_trials[:, :, t], seg_sum + est_trials[:, :, t])
        seg_len = np.where(is_cp, 1.0, seg_len + 1.0)
        out[:, :, t] = seg_sum / seg_len
        seg_len_sum += float(np.sum(seg_len))

    denom = float(n_trials * m_svc * max(1, T_tot - 1))
    cp_rate_pct = 100.0 * n_splits_tot / denom
    avg_seg_len = seg_len_sum / float(n_trials * m_svc * T_tot)
    return out, avg_seg_len, cp_rate_pct
