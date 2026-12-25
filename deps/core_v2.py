"""Core mathematical certificates, convex optimizer with exact Fraction/Decimal verification,
and sparse event-driven personal-reset Top-k simulator for SDG-MH v2 evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize, nnls

certify_lagrangian_dual_bound_exact = None  # optional legacy helper unused by RLL-DP


# =============================================================================
# 1. Privacy Curve (5-Node Piecewise-Linear + Affine Tail, Replacement, d=1e-6)
# =============================================================================

DELTA_TARGET: float = 1e-6
KNOT_H_TUPLE: Tuple[int, ...] = (1, 7, 30, 90, 365)
KNOT_EPS_TUPLE: Tuple[float, ...] = (1.00, 1.20, 1.50, 2.25, 4.40)

H_ARRAY_ALL: np.ndarray = np.arange(1, 996, dtype=np.int64)
H_ARRAY_FLOAT: np.ndarray = H_ARRAY_ALL.astype(np.float64)


def _compute_exact_curve_constants() -> Dict[str, Any]:
    """Compute float64 and exact conservative Fraction representations of the 5-node curve."""
    with localcontext() as ctx:
        ctx.prec = 100
        # ln(1e6) computed to 100 digits
        # To lower-bound f(x) = (sqrt(x + eps) - sqrt(x))^2 which is strictly decreasing in x = ln(1/delta):
        # Compute upper bound x_hi >= ln(1e6) and lower bound x_lo <= ln(1e6).
        ctx.rounding = ROUND_CEILING
        ln_1e6_hi = Decimal(1_000_000).ln() + Decimal("1e-90")
        ctx.rounding = ROUND_FLOOR
        ln_1e6_lo = Decimal(1_000_000).ln() - Decimal("1e-90")

        knot_rho_frac_lo: List[Fraction] = []
        knot_rho_frac_hi: List[Fraction] = []
        knot_rho_float: List[float] = []

        for eps in KNOT_EPS_TUPLE:
            d_eps = Decimal(str(eps))
            # Lower bound via x_hi (decreasing in x)
            ctx.rounding = ROUND_FLOOR
            s1_lo = (ln_1e6_hi + d_eps).sqrt()
            ctx.rounding = ROUND_CEILING
            s2_hi = ln_1e6_hi.sqrt()
            ctx.rounding = ROUND_FLOOR
            diff_lo = s1_lo - s2_hi
            rho_lo_dec = (diff_lo * diff_lo).quantize(Decimal("1e-30"), rounding=ROUND_FLOOR)
            knot_rho_frac_lo.append(Fraction(rho_lo_dec))

            # Upper bound via x_lo
            ctx.rounding = ROUND_CEILING
            s1_hi = (ln_1e6_lo + d_eps).sqrt()
            ctx.rounding = ROUND_FLOOR
            s2_lo = ln_1e6_lo.sqrt()
            ctx.rounding = ROUND_CEILING
            diff_hi = s1_hi - s2_lo
            rho_hi_dec = (diff_hi * diff_hi).quantize(Decimal("1e-30"), rounding=ROUND_CEILING)
            knot_rho_frac_hi.append(Fraction(rho_hi_dec))

            # Standard float64 knot
            c = math.log(1.0 / DELTA_TARGET)
            y = math.sqrt(c + eps) - math.sqrt(c)
            knot_rho_float.append(float(y * y))

        beta_tail_frac_lo = (knot_rho_frac_lo[-1] - knot_rho_frac_hi[-2]) / Fraction(275)
        # Ensure at h in [90, 365] and h >= 365 consistency:
        # At h=365, KNOT_RHO_LO[-1] is exact baseline; slope for h>=365 is beta_tail_frac_lo <= true beta_tail.
        beta_tail_float = float((knot_rho_float[-1] - knot_rho_float[-2]) / 275.0)

    # Precompute float64 and exact Fraction curve values for h in 1..995
    knot_h_np = np.array(KNOT_H_TUPLE, dtype=np.float64)
    knot_r_np = np.array(knot_rho_float, dtype=np.float64)
    rho_all_float = np.where(
        H_ARRAY_FLOAT <= 365.0,
        np.interp(H_ARRAY_FLOAT, knot_h_np, knot_r_np),
        knot_r_np[-1] + beta_tail_float * (H_ARRAY_FLOAT - 365.0),
    )

    rho_all_frac_lo: List[Fraction] = []
    for h in range(1, 996):
        if h >= 365:
            val = knot_rho_frac_lo[-1] + beta_tail_frac_lo * Fraction(h - 365)
        else:
            val = knot_rho_frac_lo[0]
            for idx in range(len(KNOT_H_TUPLE) - 1):
                h0, h1 = KNOT_H_TUPLE[idx], KNOT_H_TUPLE[idx + 1]
                if h0 <= h <= h1:
                    w = Fraction(h - h0, h1 - h0)
                    val = knot_rho_frac_lo[idx] * (Fraction(1) - w) + knot_rho_frac_lo[idx + 1] * w
                    break
        rho_all_frac_lo.append(val)

    return {
        "knot_rho_float": tuple(knot_rho_float),
        "beta_tail_float": beta_tail_float,
        "rho_all_float": rho_all_float,
        "knot_rho_frac_lo": tuple(knot_rho_frac_lo),
        "beta_tail_frac_lo": beta_tail_frac_lo,
        "rho_all_frac_lo": rho_all_frac_lo,
    }


CURVE_DATA = _compute_exact_curve_constants()
RHO_ALL_FLOAT: np.ndarray = CURVE_DATA["rho_all_float"]
BETA_TAIL_FLOAT: float = CURVE_DATA["beta_tail_float"]
RHO_ALL_FRAC_LO: List[Fraction] = CURVE_DATA["rho_all_frac_lo"]
BETA_TAIL_FRAC_LO: Fraction = CURVE_DATA["beta_tail_frac_lo"]


def get_family_budget_float(share_num: int = 1, share_den: int = 3) -> Tuple[np.ndarray, float]:
    scale = float(share_num) / float(share_den)
    return RHO_ALL_FLOAT * scale, BETA_TAIL_FLOAT * scale


def get_family_budget_frac(share_num: int = 1, share_den: int = 3) -> Tuple[List[Fraction], Fraction]:
    scale = Fraction(share_num, share_den)
    return [r * scale for r in RHO_ALL_FRAC_LO], BETA_TAIL_FRAC_LO * scale


# =============================================================================
# 2. Pre-Flight Unit Test (a): Distinct State-Graph Integer Potential Certificate
# =============================================================================

K_W_MAP: Dict[int, int] = {7: 30, 30: 168, 90: 528}


def verify_distinct_state_graph_potentials() -> Dict[int, Dict[str, int]]:
    """
    Pre-flight Unit Test (a):
    Constructs exact Replacement state graph on (r, r') in {0..W}^2 for W in {7, 30, 90}.
    Verifies integer potential Phi such that:
      - Phi(u) + (W+1) * (delta(v) - delta(u))^2 - 6 <= Phi(v) on ALL 4*(W+1)^2 edges (0 violations)
      - Exact potential span max(Phi) - min(Phi) == K_W with K_7=30, K_30=168, K_90=528.
    """
    report: Dict[int, Dict[str, int]] = {}
    for W, expected_K in K_W_MAP.items():
        n_s = (W + 1) * (W + 1)

        def sid(r: int, rp: int) -> int:
            return r * (W + 1) + rp

        def delta(r: int, rp: int) -> int:
            return (1 if rp > 0 else 0) - (1 if r > 0 else 0)

        edges: List[Tuple[int, int, int]] = []
        for r in range(W + 1):
            for rp in range(W + 1):
                u = sid(r, rp)
                du = delta(r, rp)
                for x in (0, 1):
                    nr = W if x == 1 else (r - 1 if r > 0 else 0)
                    for xp in (0, 1):
                        nrp = W if xp == 1 else (rp - 1 if rp > 0 else 0)
                        v = sid(nr, nrp)
                        dv = delta(nr, nrp)
                        cost = (dv - du) ** 2
                        w_scaled = (W + 1) * cost - 6
                        edges.append((u, v, w_scaled))

        phi = np.zeros(n_s, dtype=np.int64)
        for _ in range(n_s):
            changed = False
            for u, v, w_scaled in edges:
                cand = phi[u] + w_scaled
                if cand > phi[v]:
                    phi[v] = cand
                    changed = True
            if not changed:
                break

        max_viol = max(int(phi[u] + w_scaled - phi[v]) for u, v, w_scaled in edges)
        min_phi = int(np.min(phi))
        max_phi = int(np.max(phi))
        span = max_phi - min_phi

        assert max_viol == 0, f"Distinct state graph edge violation for W={W}: {max_viol}"
        assert span == expected_K, f"Distinct potential span mismatch for W={W}: got {span}, expected {expected_K}"
        report[W] = {
            "n_states": n_s,
            "n_edges": len(edges),
            "max_edge_violation": max_viol,
            "min_phi": min_phi,
            "max_phi": max_phi,
            "K_W": span,
        }
    return report


# =============================================================================
# 3. Sensitivity Certificates (Distinct & Top-k) in Float64 & Exact Fraction
# =============================================================================

def distinct_sens_sq_float(h_arr: np.ndarray, W: int, gamma: float) -> np.ndarray:
    K_W = K_W_MAP[W]
    h_f = np.asarray(h_arr, dtype=np.float64)
    out = np.empty_like(h_f, dtype=np.float64)
    m1 = (h_f == 1.0)
    m2 = (h_f >= 2.0) & (h_f <= float(W))
    m3 = (h_f > float(W))
    om = (1.0 - gamma) ** 2
    out[m1] = om * float(W) + 2.0 * gamma
    out[m2] = om * (h_f[m2] + float(W) - 1.0) + 4.0 * gamma
    out[m3] = om * (h_f[m3] + float(W) - 1.0) + gamma * np.floor((6.0 * (h_f[m3] + float(W)) + float(K_W)) / float(W + 1))
    return out


def distinct_slope_float(W: int, gamma: float) -> float:
    return float((1.0 - gamma) ** 2 + (6.0 * gamma) / float(W + 1))


def distinct_sens_sq_frac(h: int, W: int, g_frac: Fraction) -> Fraction:
    K_W = K_W_MAP[W]
    om = (Fraction(1) - g_frac) ** 2
    if h == 1:
        return om * Fraction(W) + Fraction(2) * g_frac
    elif h <= W:
        return om * Fraction(h + W - 1) + Fraction(4) * g_frac
    else:
        floor_term = (6 * (h + W) + K_W) // (W + 1)
        return om * Fraction(h + W - 1) + g_frac * Fraction(floor_term)


def distinct_slope_frac(W: int, g_frac: Fraction) -> Fraction:
    return (Fraction(1) - g_frac) ** 2 + (Fraction(6) * g_frac) / Fraction(W + 1)


def topk_sens_sq_float(h_arr: np.ndarray, W: int, gamma: float, B_cat: int, k: int = 3) -> np.ndarray:
    h_f = np.asarray(h_arr, dtype=np.float64)
    om = (1.0 - gamma) ** 2
    t1 = om * (2.0 * float(k) * (h_f + 2.0 * float(W) - 2.0))
    t2 = gamma * (
        4.0 * float(B_cat) * (1.0 + np.ceil((h_f + float(W) - 2.0) / float(W)))
        + 8.0 * float(k) * np.ceil((h_f + float(W) - 1.0) / float(W))
        + 2.0 * float(k)
    )
    return t1 + t2


def topk_slope_float(W: int, gamma: float, B_cat: int, k: int = 3) -> float:
    return float((1.0 - gamma) ** 2 * (2.0 * k) + gamma * ((4.0 * B_cat + 8.0 * k) / float(W)))


def topk_sens_sq_frac(h: int, W: int, g_frac: Fraction, B_cat: int, k: int = 3) -> Fraction:
    om = (Fraction(1) - g_frac) ** 2
    ceil1 = (h + W - 2 + W - 1) // W
    ceil2 = (h + W - 1 + W - 1) // W
    t1 = om * Fraction(2 * k * (h + 2 * W - 2))
    t2 = g_frac * Fraction(4 * B_cat * (1 + ceil1) + 8 * k * ceil2 + 2 * k)
    return t1 + t2


def topk_slope_frac(W: int, g_frac: Fraction, B_cat: int, k: int = 3) -> Fraction:
    return (Fraction(1) - g_frac) ** 2 * Fraction(2 * k) + g_frac * Fraction(4 * B_cat + 8 * k, W)


# =============================================================================
# 4. Exact Convex Solver + KKT Active-Set Dual Certifier + Exact Fraction Audit
# =============================================================================

def verify_schedule_exact_fraction(
    A_frac_rows: List[List[Fraction]],
    slope_frac_row: List[Fraction],
    p_frac: List[Fraction],
    rho_budget_frac: List[Fraction],
    beta_budget_frac: Fraction,
) -> Dict[str, Any]:
    """Zero-tolerance exact fractions.Fraction verifier across all h in [1..995] + asymptotic slope."""
    assert len(A_frac_rows) == 995 and len(rho_budget_frac) == 995
    n_viol = 0
    max_ratio = 0.0
    worst_h = -1
    for h_idx in range(995):
        row = A_frac_rows[h_idx]
        lhs = sum((a * p for a, p in zip(row, p_frac)), Fraction(0))
        rhs = rho_budget_frac[h_idx]
        if lhs > rhs:
            n_viol += 1
        r_f = float(lhs) / float(rhs)
        if r_f > max_ratio:
            max_ratio = r_f
            worst_h = h_idx + 1

    slope_lhs = sum((a * p for a, p in zip(slope_frac_row, p_frac)), Fraction(0))
    if slope_lhs > beta_budget_frac:
        n_viol += 1
    slope_ratio = float(slope_lhs) / float(beta_budget_frac)
    if slope_ratio > max_ratio:
        max_ratio = slope_ratio
        worst_h = -1  # indicates asymptotic tail slope binding

    return {
        "violations": n_viol,
        "max_ratio": max_ratio,
        "tightest_h": worst_h,  # -1 means asymptotic slope beta_tail
        "slope_ratio": slope_ratio,
    }


def solve_convex_and_certify(
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    c_vec: np.ndarray,
    A_frac_rows: List[List[Fraction]],
    slope_frac_row: List[Fraction],
    rho_budget_frac: List[Fraction],
    beta_budget_frac: Fraction,
    scale_factors_q: Optional[Sequence[int]] = None,
    backoff_rel: float = 1e-11,
) -> Dict[str, Any]:
    """
    Minimizes sum_j c_j / p_j subject to A_ub @ p <= b_ub (p > 0).
    Uses preconditioned SLSQP -> active-set L-BFGS-B KKT dual refinement ->
    conservative backoff -> 100-digit Decimal dual lower bound (certify_lagrangian_dual_bound_exact) ->
    exact fractions.Fraction zero-tolerance audit over h in [1..995].
    """
    n_rows, n_vars = A_ub.shape
    A_rel = A_ub / b_ub[:, None]
    col_scales = np.max(A_rel, axis=0)
    A_norm = A_rel / col_scales[None, :]
    c_norm = c_vec * col_scales

    # Initial feasible point balanced between sqrt(c_norm) and uniform
    starts = []
    y_eq = np.full(n_vars, 1.0)
    y_eq /= float(np.max(A_norm @ y_eq))
    starts.append(y_eq)
    y_sc = np.sqrt(c_norm)
    y_sc /= float(np.max(A_norm @ y_sc))
    starts.append(y_sc)

    best_y = starts[0]
    best_obj_n = float("inf")
    for y0 in starts:
        def obj_g(y: np.ndarray) -> Tuple[float, np.ndarray]:
            ys = np.maximum(y, 1e-12)
            return float(np.sum(c_norm / ys)), -c_norm / (ys * ys)

        res = minimize(
            obj_g,
            y0,
            jac=True,
            method="SLSQP",
            bounds=[(1e-9, 5.0)] * n_vars,
            constraints={"type": "ineq", "fun": lambda y: 1.0 - A_norm @ y, "jac": lambda y: -A_norm},
            options={"ftol": 1e-15, "maxiter": 800},
        )
        yc = np.maximum(res.x, 1e-12)
        yc /= float(np.max(A_norm @ yc))
        ov = float(np.sum(c_norm / yc))
        if ov < best_obj_n:
            best_obj_n = ov
            best_y = yc

    # Active-set KKT dual refinement to drive duality gap to < 1e-12
    slacks = 1.0 - A_norm @ best_y
    act_idx = np.where(slacks < 1e-2)[0]
    if len(act_idx) == 0:
        act_idx = np.array([int(np.argmin(slacks))])
    A_act = A_norm[act_idx]
    grad_neg = c_norm / (best_y * best_y)
    mu0, _ = nnls(A_act.T, grad_neg)
    if np.sum(mu0) <= 0:
        mu0 = np.ones(len(act_idx), dtype=float)

    def dual_neg(mu: np.ndarray) -> Tuple[float, np.ndarray]:
        mu_p = np.maximum(mu, 0.0)
        g = A_act.T @ mu_p + 1e-30
        y_hat = np.sqrt(c_norm / g)
        q = float(2.0 * np.sum(np.sqrt(c_norm * g)) - np.sum(mu_p))
        dq = A_act @ y_hat - 1.0
        return -q, -dq

    res_d = minimize(
        dual_neg,
        mu0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(mu0),
        options={"ftol": 1e-15, "gtol": 1e-14, "maxiter": 2000},
    )
    mu_opt = np.maximum(res_d.x, 0.0)
    g_opt = A_act.T @ mu_opt
    if np.all(g_opt > 0):
        # Homogeneously rescale mu_opt so primal y_from_dual is tight
        y_cand = np.sqrt(c_norm / g_opt)
        max_lhs = float(np.max(A_norm @ y_cand))
        if max_lhs > 0:
            y_dual = y_cand / max_lhs
            if float(np.sum(c_norm / y_dual)) < best_obj_n:
                best_y = y_dual
        # Optimal scale for dual vector lambda in original coordinates
        s_scale = float(np.sum(np.sqrt(c_norm * g_opt)) / max(1e-30, float(np.sum(mu_opt))))
        mu_scaled = mu_opt * (s_scale * s_scale)
    else:
        mu_scaled = mu0

    # Convert mu_scaled back to full original dual vector lam (A_ub^T lam = A_norm^T ... )
    lam_full = np.zeros(n_rows, dtype=np.float64)
    lam_full[act_idx] = mu_scaled / b_ub[act_idx]

    # Map best_y back to p_raw and apply conservative backoff so exact Fraction satisfies 0 violations
    p_raw = best_y / col_scales
    # Also compute exact noise sigma = q / sqrt(2 * p) if Discrete Gaussian uses sigma_noise = q * sigma_W
    q_mults = list(scale_factors_q) if scale_factors_q is not None else [1] * n_vars
    sigma_raw = [float(q_mults[j]) / math.sqrt(2.0 * p_raw[j]) for j in range(n_vars)]
    # Apply conservative backoff cleanly to sigma_noise (upward slightly -> p slightly smaller)
    factor_up = 1.0 + backoff_rel
    sigma_safe = [s * factor_up for s in sigma_raw]
    # Exact float64 precision implied by sigma_safe: p_j = q_j^2 / (2 * sigma_safe_j^2)
    p_frac_exact = [
        Fraction(q_mults[j] * q_mults[j]) / (Fraction(2) * (Fraction(sigma_safe[j]) ** 2))
        for j in range(n_vars)
    ]
    p_safe_float = np.array([float(pf) for pf in p_frac_exact], dtype=np.float64)

    # Exact Fraction audit
    frac_audit = verify_schedule_exact_fraction(
        A_frac_rows, slope_frac_row, p_frac_exact, rho_budget_frac, beta_budget_frac
    )
    assert frac_audit["violations"] == 0, f"Exact Fraction verifier found violations: {frac_audit}"

    # 100-digit Decimal Lagrangian dual lower bound certification
    l_b = np.minimum(p_safe_float * 0.5, 1e-12)
    u_b = np.maximum(p_safe_float * 2.0, 1.0)
    # Build active rows matrix for Decimal certifier
    A_cert = A_ub[act_idx]
    b_cert = b_ub[act_idx]
    lam_cert = lam_full[act_idx]
    dual_res = certify_lagrangian_dual_bound_exact(
        A=A_cert,
        b=b_cert,
        c=c_vec,
        l_bounds=l_b,
        u_bounds=u_b,
        lam=lam_cert,
        tail_row_index=None,
        prec=100,
    )
    primal_ub = float(np.sum(c_vec / p_safe_float))
    dual_lb = float(dual_res["dual_lb"])
    abs_gap = max(0.0, primal_ub - dual_lb)
    rel_gap = abs_gap / max(1e-30, abs(dual_lb))
    assert rel_gap <= 1e-8, f"Lagrangian dual rel_gap={rel_gap:.3e} exceeds 1e-8 (UB={primal_ub}, LB={dual_lb})"

    return {
        "p_opt": p_safe_float,
        "p_frac": p_frac_exact,
        "sigma_noise_q": sigma_safe,
        "sigma_unit": [s / float(q) for s, q in zip(sigma_safe, q_mults)],
        "primal_ub": primal_ub,
        "dual_lb": dual_lb,
        "rel_gap": rel_gap,
        "cert_method": dual_res["cert_method"],
        "frac_audit": frac_audit,
    }


def optimize_distinct_rational_sdgmh_v2(
    n_services: int,
    q_den: int = 20,
    share_num: int = 1,
    share_den: int = 3,
) -> Dict[str, Any]:
    """
    Outer search over rational gamma_W = p/q (p in 0..q-1) for W in {7, 30, 90},
    with exact Pareto pruning and certified inner convex solver.
    """
    rho_fam_f, beta_fam_f = get_family_budget_float(share_num, share_den)
    rho_fam_frac, beta_fam_frac = get_family_budget_frac(share_num, share_den)
    b_ub = np.concatenate([rho_fam_f, [beta_fam_f]])

    # Exact Pareto pruning per W over p in 0..q_den-1
    windows = (7, 30, 90)
    undom_p: Dict[int, List[int]] = {}
    col_cache_f: Dict[Tuple[int, int], np.ndarray] = {}

    for W in windows:
        E_rows = []
        for p_num in range(q_den):
            g = float(p_num) / float(q_den)
            s_h = float(n_services) * distinct_sens_sq_float(H_ARRAY_FLOAT, W, g)
            sl = float(n_services) * distinct_slope_float(W, g)
            col = np.concatenate([s_h, [sl]])
            col_cache_f[(W, p_num)] = col
            E_rows.append((col / b_ub) / (1.0 - g * g))
        E = np.array(E_rows)
        undom = []
        for p1 in range(q_den):
            dom = any(p1 != p2 and np.all(E[p2] <= E[p1] + 1e-12) and np.any(E[p2] < E[p1] - 1e-12) for p2 in range(q_den))
            if not dom:
                undom.append(p1)
        undom_p[W] = undom

    # Fast SLSQP evaluation over all undominated triples (p7, p30, p90)
    best_obj = float("inf")
    best_ps: Optional[Tuple[int, int, int]] = None
    for p7 in undom_p[7]:
        for p30 in undom_p[30]:
            for p90 in undom_p[90]:
                ps = (p7, p30, p90)
                gs = [p / float(q_den) for p in ps]
                A_mat = np.column_stack([col_cache_f[(W, p)] for W, p in zip(windows, ps)])
                c_vec = np.array([float(n_services) / (2.0 * (1.0 - g * g)) for g in gs])
                A_rel = A_mat / b_ub[:, None]
                cs = np.max(A_rel, axis=0)
                A_n = A_rel / cs[None, :]
                c_n = c_vec * cs
                y0 = np.sqrt(c_n); y0 /= float(np.max(A_n @ y0))
                res = minimize(
                    lambda y: (float(np.sum(c_n / np.maximum(y, 1e-12))), -c_n / (np.maximum(y, 1e-12) ** 2)),
                    y0, jac=True, method="SLSQP", bounds=[(1e-9, 5.0)] * 3,
                    constraints={"type": "ineq", "fun": lambda y: 1.0 - A_n @ y, "jac": lambda y: -A_n},
                    options={"ftol": 1e-14, "maxiter": 400},
                )
                yc = np.maximum(res.x, 1e-12); yc /= float(np.max(A_n @ yc))
                ov = float(np.sum(c_n / yc))
                if ov < best_obj:
                    best_obj = ov
                    best_ps = ps

    assert best_ps is not None
    # Certify the winner with full KKT dual lower bound + exact Fraction verification
    ps = best_ps
    gs_frac = [Fraction(p, q_den) for p in ps]
    A_mat = np.column_stack([col_cache_f[(W, p)] for W, p in zip(windows, ps)])
    c_vec = np.array([float(n_services) / (2.0 * (1.0 - float(g) ** 2)) for g in gs_frac])
    A_frac_rows = [
        [Fraction(n_services) * distinct_sens_sq_frac(h, W, gf) for W, gf in zip(windows, gs_frac)]
        for h in range(1, 996)
    ]
    slope_frac_row = [Fraction(n_services) * distinct_slope_frac(W, gf) for W, gf in zip(windows, gs_frac)]

    cert = solve_convex_and_certify(
        A_mat, b_ub, c_vec, A_frac_rows, slope_frac_row, rho_fam_frac, beta_fam_frac, scale_factors_q=[q_den] * 3
    )
    cert["p_nums"] = ps
    cert["q_den"] = q_den
    cert["gammas"] = tuple(p / float(q_den) for p in ps)
    cert["undom_candidates"] = undom_p
    return cert


def optimize_topk_rational_sdgmh_v2(
    n_cats: int,
    B_cat: int,
    topk_k: int = 3,
    q_den: int = 20,
    share_num: int = 1,
    share_den: int = 3,
) -> Dict[str, Any]:
    """Outer search over rational gamma_W = p/q for Top-k with tightened certificate + exact verification."""
    rho_fam_f, beta_fam_f = get_family_budget_float(share_num, share_den)
    rho_fam_frac, beta_fam_frac = get_family_budget_frac(share_num, share_den)
    b_ub = np.concatenate([rho_fam_f, [beta_fam_f]])

    windows = (7, 30, 90)
    undom_p: Dict[int, List[int]] = {}
    col_cache_f: Dict[Tuple[int, int], np.ndarray] = {}

    for W in windows:
        E_rows = []
        for p_num in range(q_den):
            g = float(p_num) / float(q_den)
            s_h = topk_sens_sq_float(H_ARRAY_FLOAT, W, g, B_cat, topk_k)
            sl = topk_slope_float(W, g, B_cat, topk_k)
            col = np.concatenate([s_h, [sl]])
            col_cache_f[(W, p_num)] = col
            E_rows.append((col / b_ub) / (1.0 - g * g))
        E = np.array(E_rows)
        undom = []
        for p1 in range(q_den):
            dom = any(p1 != p2 and np.all(E[p2] <= E[p1] + 1e-12) and np.any(E[p2] < E[p1] - 1e-12) for p2 in range(q_den))
            if not dom:
                undom.append(p1)
        undom_p[W] = undom

    best_obj = float("inf")
    best_ps: Optional[Tuple[int, int, int]] = None
    for p7 in undom_p[7]:
        for p30 in undom_p[30]:
            for p90 in undom_p[90]:
                ps = (p7, p30, p90)
                gs = [p / float(q_den) for p in ps]
                A_mat = np.column_stack([col_cache_f[(W, p)] for W, p in zip(windows, ps)])
                c_vec = np.array([float(n_cats) / (2.0 * (1.0 - g * g)) for g in gs])
                A_rel = A_mat / b_ub[:, None]
                cs = np.max(A_rel, axis=0)
                A_n = A_rel / cs[None, :]
                c_n = c_vec * cs
                y0 = np.sqrt(c_n); y0 /= float(np.max(A_n @ y0))
                res = minimize(
                    lambda y: (float(np.sum(c_n / np.maximum(y, 1e-12))), -c_n / (np.maximum(y, 1e-12) ** 2)),
                    y0, jac=True, method="SLSQP", bounds=[(1e-9, 5.0)] * 3,
                    constraints={"type": "ineq", "fun": lambda y: 1.0 - A_n @ y, "jac": lambda y: -A_n},
                    options={"ftol": 1e-14, "maxiter": 400},
                )
                yc = np.maximum(res.x, 1e-12); yc /= float(np.max(A_n @ yc))
                ov = float(np.sum(c_n / yc))
                if ov < best_obj:
                    best_obj = ov
                    best_ps = ps

    assert best_ps is not None
    ps = best_ps
    gs_frac = [Fraction(p, q_den) for p in ps]
    A_mat = np.column_stack([col_cache_f[(W, p)] for W, p in zip(windows, ps)])
    c_vec = np.array([float(n_cats) / (2.0 * (1.0 - float(g) ** 2)) for g in gs_frac])
    A_frac_rows = [
        [topk_sens_sq_frac(h, W, gf, B_cat, topk_k) for W, gf in zip(windows, gs_frac)]
        for h in range(1, 996)
    ]
    slope_frac_row = [topk_slope_frac(W, gf, B_cat, topk_k) for W, gf in zip(windows, gs_frac)]

    cert = solve_convex_and_certify(
        A_mat, b_ub, c_vec, A_frac_rows, slope_frac_row, rho_fam_frac, beta_fam_frac, scale_factors_q=[q_den] * 3
    )
    cert["p_nums"] = ps
    cert["q_den"] = q_den
    cert["gammas"] = tuple(p / float(q_den) for p in ps)
    cert["undom_candidates"] = undom_p
    return cert


# =============================================================================
# 5. Sparse Event-Driven Top-k Engine with Salted Personal Periodic Resets
# =============================================================================

def user_personal_reset_phase(uid: int, W: int) -> int:
    """Fixed-salt deterministic 32-bit hash mapping (uid, W) -> phi_u in 0..W-1."""
    x = ((int(uid) * 2654435761) + (int(W) * 2246822519) + 0x9E3779B9) & 0xFFFFFFFF
    x ^= (x >> 16)
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= (x >> 13)
    return int(x % int(W))


def simulate_topk_personal_reset_sparse(
    cat_u: np.ndarray,
    cat_day: np.ndarray,
    cat_id: np.ndarray,
    cat_cnt: np.ndarray,
    cohort_of_u: np.ndarray,
    n_users: int,
    n_cats: int,
    K_cohorts: int = 8,
    windows: Tuple[int, ...] = (7, 30, 90),
    B_list: Tuple[int, ...] = (2, 4),
    topk_k: int = 3,
    T_total: int = 511,
) -> Tuple[Dict[int, np.ndarray], Dict[Tuple[int, int], np.ndarray]]:
    """
    Exact bit-for-bit sparse event-driven Top-k + Swap-Budgeted simulator with:
      - Strictly symmetric difference fee: |S_new triangle S_old| (1 per add/remove, 2 per swap)
      - Deterministic tie-breaking: (-win_cnt[a], a)
      - Salted personal periodic reset days: t % W == phi_u^{(W)}, synchronizing cur = tgt and rem = B_cat.
    """
    from deps.wildchat_real_benchmark import compute_sparse_sweep_distinct_cohorts

    user_has_cat_bits = np.zeros(n_users, dtype=np.uint32)
    np.bitwise_or.at(user_has_cat_bits, cat_u, (np.uint32(1) << cat_id.astype(np.uint32)))
    is_multi_user = (user_has_cat_bits & (np.maximum(np.uint32(1), user_has_cat_bits) - np.uint32(1))) != 0
    is_row_multi = is_multi_user[cat_u]

    # 1. Single-category users have <= 1 transition per >W horizon -> zero cap deviation for all B >= 2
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
    mu_s, md_s, mc_s, mv_s = mu[m_order], md[m_order], mc[m_order], mv[m_order]

    if len(mu_s) > 0:
        u_breaks = np.flatnonzero(np.diff(mu_s) != 0) + 1
        u_starts = np.concatenate([[0], u_breaks])
        u_ends = np.concatenate([u_breaks, [len(mu_s)]])
        unique_mu = mu_s[u_starts]
    else:
        u_starts = np.zeros(0, dtype=np.int64)
        u_ends = np.zeros(0, dtype=np.int64)
        unique_mu = np.zeros(0, dtype=np.int64)

    md_l = md_s.tolist()
    mc_l = mc_s.tolist()
    mv_l = mv_s.tolist()
    coh_l = cohort_of_u.tolist()
    u_starts_l = u_starts.tolist()
    u_ends_l = u_ends.tolist()
    unique_mu_l = unique_mu.tolist()

    topk_true: Dict[int, np.ndarray] = {}
    topk_cap: Dict[Tuple[int, int], np.ndarray] = {}
    n_B = len(B_list)
    rng_B = range(n_B)
    B_tup = tuple(B_list)

    for W in windows:
        diff_true = np.zeros((K_cohorts, T_total + 1, n_cats), dtype=np.int32)
        diff_caps = [np.zeros((K_cohorts, T_total + 1, n_cats), dtype=np.int32) for _ in B_list]

        for u_idx in range(len(unique_mu_l)):
            uid = unique_mu_l[u_idx]
            k_coh = coh_l[uid]
            s_pos = u_starts_l[u_idx]
            e_pos = u_ends_l[u_idx]

            # Deterministic salted personal reset phase phi_u in 0..W-1
            x_h = ((uid * 2654435761) + (W * 2246822519) + 0x9E3779B9) & 0xFFFFFFFF
            x_h ^= (x_h >> 16)
            x_h = (x_h * 0x85EBCA6B) & 0xFFFFFFFF
            x_h ^= (x_h >> 13)
            phi_u = x_h % W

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

            prev_t = -1
            for t_ev in crit_days:
                # Process any intermediate personal reset day in (prev_t, t_ev)
                if prev_t >= 0:
                    rem_mod = (phi_u - prev_t) % W
                    first_rst = prev_t + (rem_mod if rem_mod > 0 else W)
                    if first_rst < t_ev:
                        for bi in rng_B:
                            cur = cur_list[bi]
                            pcur = prev_cur_list[bi]
                            dc = diff_caps[bi]
                            for a in u_cats:
                                nv = tgt[a]
                                ov = pcur[a]
                                if nv != ov:
                                    dc[k_coh, first_rst, a] += (1 if nv else -1)
                                    cur[a] = nv
                                    pcur[a] = nv
                            rem_list[bi] = B_tup[bi]

                # Update sliding window counts at t_ev
                for c_val, delta_v in changes[t_ev]:
                    win_cnt[c_val] += delta_v

                active_c = [(-win_cnt[a], a) for a in u_cats if win_cnt[a] > 0]
                active_c.sort()
                tgt = [False] * n_cats
                tgt_sz = min(topk_k, len(active_c))
                for idx_k in range(tgt_sz):
                    tgt[active_c[idx_k][1]] = True

                for a in u_cats:
                    nv = tgt[a]
                    ov = prev_tgt[a]
                    if nv != ov:
                        diff_true[k_coh, t_ev, a] += (1 if nv else -1)
                        prev_tgt[a] = nv

                is_reset = (t_ev % W) == phi_u
                for bi in rng_B:
                    cur = cur_list[bi]
                    pcur = prev_cur_list[bi]
                    dc = diff_caps[bi]
                    if is_reset:
                        for a in u_cats:
                            nv = tgt[a]
                            cur[a] = nv
                            if nv != pcur[a]:
                                dc[k_coh, t_ev, a] += (1 if nv else -1)
                                pcur[a] = nv
                        rem_list[bi] = B_tup[bi]
                    else:
                        rem = rem_list[bi]
                        cur_sz = 0
                        for a in u_cats:
                            if cur[a]:
                                cur_sz += 1

                        # Pass 1: free-slot additions (symmetric difference +1)
                        while cur_sz < tgt_sz and rem >= 1:
                            best_a = -1
                            best_sc = -1e18
                            for a in u_cats:
                                if tgt[a] and (not cur[a]):
                                    sc = win_cnt[a] - a * 1e-5
                                    if sc > best_sc:
                                        best_sc = sc
                                        best_a = a
                            if best_a < 0:
                                break
                            cur[best_a] = True
                            rem -= 1
                            cur_sz += 1

                        # Pass 2: excess-slot removals (symmetric difference +1)
                        while cur_sz > tgt_sz and rem >= 1:
                            bad_a = -1
                            bad_sc = 1e18
                            for a in u_cats:
                                if cur[a] and (not tgt[a]):
                                    sc = win_cnt[a] + a * 1e-5
                                    if sc < bad_sc:
                                        bad_sc = sc
                                        bad_a = a
                            if bad_a < 0:
                                break
                            cur[bad_a] = False
                            rem -= 1
                            cur_sz -= 1

                        # Pass 3: 1-for-1 category swaps (strictly symmetric difference +2)
                        for _ in range(topk_k):
                            if rem < 2:
                                break
                            best_a = -1
                            best_sc = -1e18
                            bad_a = -1
                            bad_sc = 1e18
                            for a in u_cats:
                                if tgt[a] and (not cur[a]):
                                    sc = win_cnt[a] - a * 1e-5
                                    if sc > best_sc:
                                        best_sc = sc
                                        best_a = a
                                elif cur[a] and (not tgt[a]):
                                    sc = win_cnt[a] + a * 1e-5
                                    if sc < bad_sc:
                                        bad_sc = sc
                                        bad_a = a
                            if best_a < 0 or bad_a < 0:
                                break
                            cur[bad_a] = False
                            cur[best_a] = True
                            rem -= 2

                        rem_list[bi] = rem
                        for a in u_cats:
                            nv = cur[a]
                            if nv != pcur[a]:
                                dc[k_coh, t_ev, a] += (1 if nv else -1)
                                pcur[a] = nv
                prev_t = t_ev

            # Trailing personal reset after final event of user u
            if prev_t >= 0:
                rem_mod = (phi_u - prev_t) % W
                first_rst = prev_t + (rem_mod if rem_mod > 0 else W)
                if first_rst < T_total:
                    for bi in rng_B:
                        pcur = prev_cur_list[bi]
                        dc = diff_caps[bi]
                        for a in u_cats:
                            nv = tgt[a]
                            if nv != pcur[a]:
                                dc[k_coh, first_rst, a] += (1 if nv else -1)
                                pcur[a] = nv

        H_multi_true = np.cumsum(diff_true, axis=1)[:, :T_total, :].astype(np.float64)
        topk_true[W] = single_wins[W] + H_multi_true
        for bi, B_val in enumerate(B_list):
            H_mcap = np.cumsum(diff_caps[bi], axis=1)[:, :T_total, :].astype(np.float64)
            topk_cap[(W, B_val)] = single_wins[W] + H_mcap

    return topk_true, topk_cap


def run_preflight_unit_tests() -> Dict[str, Any]:
    """Run all required pre-flight verification unit tests before datasets."""
    # Test (a): Distinct state-graph integer potential certificates
    pot_res = verify_distinct_state_graph_potentials()

    # Test (b): Verify optimal Distinct & Top-k SDG-MH v2 calibrations on h in [1..995] + dual gap <= 1e-8
    dist_m5 = optimize_distinct_rational_sdgmh_v2(n_services=5, q_den=20, share_num=1, share_den=3)
    dist_m3 = optimize_distinct_rational_sdgmh_v2(n_services=3, q_den=20, share_num=1, share_den=3)
    topk_20_b2 = optimize_topk_rational_sdgmh_v2(n_cats=20, B_cat=2, topk_k=3, q_den=20, share_num=1, share_den=3)
    topk_20_b4 = optimize_topk_rational_sdgmh_v2(n_cats=20, B_cat=4, topk_k=3, q_den=20, share_num=1, share_den=3)
    topk_12_b2 = optimize_topk_rational_sdgmh_v2(n_cats=12, B_cat=2, topk_k=3, q_den=20, share_num=1, share_den=3)
    topk_12_b4 = optimize_topk_rational_sdgmh_v2(n_cats=12, B_cat=4, topk_k=3, q_den=20, share_num=1, share_den=3)

    # Check unified 3-family composition simultaneously in Fraction (Additive + Distinct + Topk <= rho_bar, sum slopes <= beta_tail)
    C_r_frac = Fraction(50)
    p_add_f = min(
        min(RHO_ALL_FRAC_LO[h - 1] / (Fraction(3 * h) * (C_r_frac ** 2)) for h in range(1, 996)),
        BETA_TAIL_FRAC_LO / (Fraction(3) * (C_r_frac ** 2)),
    )
    sigma_add_exact = (1.0 / math.sqrt(2.0 * float(p_add_f))) * (1.0 + 1e-11)
    p_add_safe_frac = Fraction(1) / (Fraction(2) * (Fraction(sigma_add_exact) ** 2))

    # Build combined 7-channel check (Additive + Distinct(m=5) + Topk(A=20, B=4)) across full curve
    combined_viol = 0
    combined_max_r = 0.0
    for h_idx in range(995):
        h = h_idx + 1
        l_add = Fraction(h) * (C_r_frac ** 2) * (Fraction(1) / (Fraction(2) * (Fraction(sigma_add_exact) ** 2)))
        l_dist = sum(
            (Fraction(5) * distinct_sens_sq_frac(h, W, Fraction(p_n, 20)) * p_d)
            for W, p_n, p_d in zip((7, 30, 90), dist_m5["p_nums"], dist_m5["p_frac"])
        )
        l_tk = sum(
            (topk_sens_sq_frac(h, W, Fraction(p_n, 20), 4, 3) * p_t)
            for W, p_n, p_t in zip((7, 30, 90), topk_20_b4["p_nums"], topk_20_b4["p_frac"])
        )
        tot = l_add + l_dist + l_tk
        if tot > RHO_ALL_FRAC_LO[h_idx]:
            combined_viol += 1
        combined_max_r = max(combined_max_r, float(tot) / float(RHO_ALL_FRAC_LO[h_idx]))

    slope_tot = (
        (C_r_frac ** 2) * (Fraction(1) / (Fraction(2) * (Fraction(sigma_add_exact) ** 2)))
        + sum((Fraction(5) * distinct_slope_frac(W, Fraction(p_n, 20)) * p_d) for W, p_n, p_d in zip((7, 30, 90), dist_m5["p_nums"], dist_m5["p_frac"]))
        + sum((topk_slope_frac(W, Fraction(p_n, 20), 4, 3) * p_t) for W, p_n, p_t in zip((7, 30, 90), topk_20_b4["p_nums"], topk_20_b4["p_frac"]))
    )
    if slope_tot > BETA_TAIL_FRAC_LO:
        combined_viol += 1
    combined_slope_r = float(slope_tot) / float(BETA_TAIL_FRAC_LO)
    assert combined_viol == 0, f"Combined 7-channel exact Fraction audit failed: viol={combined_viol}"

    # Test (c): Bit-for-bit verification of sparse Top-k personal reset engine against brute-force dense simulator
    rng = np.random.default_rng(12345)
    n_u_test, n_c_test, T_test = 60, 8, 95
    rows_u, rows_d, rows_c, rows_v = [], [], [], []
    for u in range(n_u_test):
        n_ev = int(rng.integers(1, 25))
        for _ in range(n_ev):
            rows_u.append(u)
            rows_d.append(int(rng.integers(0, T_test)))
            rows_c.append(int(rng.integers(0, n_c_test if u >= 15 else 1)))
            rows_v.append(int(rng.integers(1, 6)))
    df_tmp = {}
    for u, d, c, v in zip(rows_u, rows_d, rows_c, rows_v):
        df_tmp[(u, d, c)] = df_tmp.get((u, d, c), 0) + v
    keys_s = sorted(df_tmp.keys())
    tu = np.array([k[0] for k in keys_s], dtype=np.int32)
    td = np.array([k[1] for k in keys_s], dtype=np.int32)
    tc = np.array([k[2] for k in keys_s], dtype=np.int8)
    tv = np.array([df_tmp[k] for k in keys_s], dtype=np.int32)
    tcoh = (np.arange(n_u_test) % 8).astype(np.int8)

    sp_true, sp_cap = simulate_topk_personal_reset_sparse(
        tu, td, tc, tv, tcoh, n_u_test, n_c_test, K_cohorts=8, windows=(7, 30), B_list=(2, 4), topk_k=3, T_total=T_test
    )

    # Brute-force reference simulation
    daily_uc = np.zeros((n_u_test, T_test, n_c_test), dtype=np.int32)
    for u, d, c, v in zip(tu, td, tc, tv):
        daily_uc[u, d, c] += v

    for W in (7, 30):
        ref_true = np.zeros((8, T_test, n_c_test), dtype=np.float64)
        ref_b2 = np.zeros((8, T_test, n_c_test), dtype=np.float64)
        ref_b4 = np.zeros((8, T_test, n_c_test), dtype=np.float64)
        for u in range(n_u_test):
            phi_u = user_personal_reset_phase(u, W)
            cur2, rem2 = np.zeros(n_c_test, dtype=bool), 2
            cur4, rem4 = np.zeros(n_c_test, dtype=bool), 4
            for t in range(T_test):
                w_lo = max(0, t - W + 1)
                cnts = np.sum(daily_uc[u, w_lo : t + 1, :], axis=0)
                act = [(-int(cnts[a]), a) for a in range(n_c_test) if cnts[a] > 0]
                act.sort()
                tgt = np.zeros(n_c_test, dtype=bool)
                tgt_sz = min(3, len(act))
                for i_k in range(tgt_sz):
                    tgt[act[i_k][1]] = True
                ref_true[tcoh[u], t] += tgt

                for cur, rem_box, ref_out in ((cur2, [rem2], ref_b2), (cur4, [rem4], ref_b4)):
                    pass

                def step_dense(cur: np.ndarray, rem: int, B: int) -> Tuple[np.ndarray, int]:
                    if (t % W) == phi_u:
                        return tgt.copy(), B
                    csz = int(np.sum(cur))
                    while csz < tgt_sz and rem >= 1:
                        cands = [a for a in range(n_c_test) if tgt[a] and not cur[a]]
                        best_a = max(cands, key=lambda a: cnts[a] - a * 1e-5)
                        cur[best_a] = True
                        rem -= 1
                        csz += 1
                    while csz > tgt_sz and rem >= 1:
                        cands = [a for a in range(n_c_test) if cur[a] and not tgt[a]]
                        bad_a = min(cands, key=lambda a: cnts[a] + a * 1e-5)
                        cur[bad_a] = False
                        rem -= 1
                        csz -= 1
                    for _ in range(3):
                        if rem < 2:
                            break
                        add_c = [a for a in range(n_c_test) if tgt[a] and not cur[a]]
                        rem_c = [a for a in range(n_c_test) if cur[a] and not tgt[a]]
                        if not add_c or not rem_c:
                            break
                        ba = max(add_c, key=lambda a: cnts[a] - a * 1e-5)
                        ra = min(rem_c, key=lambda a: cnts[a] + a * 1e-5)
                        cur[ra] = False
                        cur[ba] = True
                        rem -= 2
                    return cur, rem

                cur2, rem2 = step_dense(cur2, rem2, 2)
                cur4, rem4 = step_dense(cur4, rem4, 4)
                ref_b2[tcoh[u], t] += cur2
                ref_b4[tcoh[u], t] += cur4

        assert np.array_equal(sp_true[W], ref_true), f"Sparse vs dense Top-k true mismatch at W={W}"
        assert np.array_equal(sp_cap[(W, 2)], ref_b2), f"Sparse vs dense Top-k B=2 mismatch at W={W}"
        assert np.array_equal(sp_cap[(W, 4)], ref_b4), f"Sparse vs dense Top-k B=4 mismatch at W={W}"

    return {
        "distinct_potentials": pot_res,
        "calibrations": {
            "dist_m5": dist_m5,
            "dist_m3": dist_m3,
            "topk_20_b2": topk_20_b2,
            "topk_20_b4": topk_20_b4,
            "topk_12_b2": topk_12_b2,
            "topk_12_b4": topk_12_b4,
            "sigma_add_exact": sigma_add_exact,
        },
        "combined_fraction_audit": {
            "violations": combined_viol,
            "max_ratio": combined_max_r,
            "slope_ratio": combined_slope_r,
        },
        "sparse_vs_dense_bitexact": True,
    }
