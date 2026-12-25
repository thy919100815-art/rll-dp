#!/usr/bin/env python3
"""
Round 4 + Deep-Review Closure Suite:
  1) Exact dyadic integer FIR taps for Best-d d=(1,4,6): q=(2, 128, 1024) (zero rounding).
  2) Exact extended V_tail(r, r', h_diff) fixpoint on 19,161 pruned reachable states
     + diagnostic verification of residual drain cost when r==r' with h_diff != 0.
  3) Fast cutting-plane optimization + K_int = 10^14 integer certification (0 violations)
     across:
       - Indep. Best-d (Standard/3)
       - Coupled + Best-d (Min-Sum-MSE, W90-Matched, Proportional) under Uniform (rho/3)
       - Uniform Shared-Budget Indep. (Coupled-Windows Best-d on leftover 2/3*rho - h*alpha_add*C^2)
       - Uniform Shared-Adversary Fixed-Additive (Coupled + Best-d + Additive C=50 on 2/3*rho)
       - Curve-Aware 50/50 Indep. Adversary (Coupled-Windows Best-d)
       - Curve-Aware 50/50 Shared-Adversary Fixed-Additive (Coupled + Best-d + Additive C=50)
  4) Paired 200-CRN 4-dataset evaluation:
       - Best-d Raw & + Full Non-Neg PAVA across all configurations above
       - Reconciled Order-1 W90-Matched vs. Single-Window-Opt paired 4-DS means across W=(7,30,90).
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

import sys

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import rll_dp_core as core
import run_e0_to_e6 as e06


def sqrt_coeffs(d: int) -> np.ndarray:
    c = [1.0]
    for k in range(1, d + 1):
        c.append(c[-1] * (0.5 - (k - 1)) / k * (-1.0))
    return np.array(c, dtype=np.float64)


def dyadic_sqrt_integer_taps(d: int, q_den: int) -> Tuple[np.ndarray, np.ndarray]:
    fracs = [Fraction(1, 1)]
    for k in range(1, d + 1):
        fracs.append(fracs[-1] * Fraction(1 - 2 * (k - 1), 2 * k) * (-1))
    int_taps = []
    for fr in fracs:
        scaled = fr * q_den
        assert scaled.denominator == 1, f"Non-integer tap {fr} at q={q_den}"
        int_taps.append(int(scaled.numerator))
    int_arr = np.array(int_taps, dtype=np.int64)
    f_arr = int_arr.astype(np.float64) / float(q_den)
    assert np.allclose(f_arr, sqrt_coeffs(d), atol=1e-15, rtol=0.0)
    return int_arr, f_arr


def inv_l2_sq(f: np.ndarray) -> float:
    k_len = 6000
    g = np.zeros(k_len, dtype=np.float64)
    g[0] = 1.0
    d = len(f) - 1
    for t in range(1, k_len):
        g[t] = -sum(f[j] * g[t - j] for j in range(1, min(t, d) + 1))
    return float(np.sum(g * g))


def build_bestd_coupled_automaton(C_clip: int = 50) -> Dict[str, Any]:
    """Build pruned 19,161-state joint automaton for W=(7,30,90) with Best-d=(1,4,6)."""
    t0 = time.perf_counter()
    _, f7 = dyadic_sqrt_integer_taps(1, 2)
    _, f30 = dyadic_sqrt_integer_taps(4, 128)
    _, f90 = dyadic_sqrt_integer_taps(6, 1024)

    w_max = 90
    z7, z30, z90 = (), (0, 0, 0), (0, 0, 0, 0, 0)
    state_to_id: Dict[Tuple[Any, ...], int] = {}
    states: List[Tuple[Any, ...]] = []
    q: deque = deque()
    for r0 in range(w_max + 1):
        st = (r0, r0, z7, z30, z90)
        state_to_id[st] = len(states)
        states.append(st)
        q.append(st)
    while q:
        r, rp, _, p30, p90 = q.popleft()
        del30 = (1 if r >= 61 else 0) - (1 if rp >= 61 else 0)
        del90 = (1 if r >= 1 else 0) - (1 if rp >= 1 else 0)
        np30 = (del30,) + p30[:-1]
        np90 = (del90,) + p90[:-1]
        for b in (0, 1):
            rn = w_max if b == 1 else max(0, r - 1)
            for bp in (0, 1):
                rpn = w_max if bp == 1 else max(0, rp - 1)
                nst = (rn, rpn, (), np30, np90)
                if nst not in state_to_id:
                    state_to_id[nst] = len(states)
                    states.append(nst)
                    q.append(nst)

    n_s = len(states)
    nxt = np.zeros((4, n_s), dtype=np.int32)
    cW = np.zeros((3, 4, n_s), dtype=np.float64)
    sync_nonempty_hist_ids = []
    for sid, (r, rp, _, p30, p90) in enumerate(states):
        if r == rp and (any(x != 0 for x in p30) or any(x != 0 for x in p90)):
            sync_nonempty_hist_ids.append(sid)
        del7 = (1 if r >= 84 else 0) - (1 if rp >= 84 else 0)
        del30 = (1 if r >= 61 else 0) - (1 if rp >= 61 else 0)
        del90 = (1 if r >= 1 else 0) - (1 if rp >= 1 else 0)
        np30 = (del30,) + p30[:-1]
        np90 = (del90,) + p90[:-1]
        past7 = f7[1] * del7
        past30 = f30[1] * del30 + sum(f30[j] * p30[j - 2] for j in range(2, 5))
        past90 = f90[1] * del90 + sum(f90[j] * p90[j - 2] for j in range(2, 7))
        idx = 0
        for b in (0, 1):
            rn = w_max if b == 1 else max(0, r - 1)
            for bp in (0, 1):
                rpn = w_max if bp == 1 else max(0, rp - 1)
                dn7 = (1 if rn >= 84 else 0) - (1 if rpn >= 84 else 0)
                dn30 = (1 if rn >= 61 else 0) - (1 if rpn >= 61 else 0)
                dn90 = (1 if rn >= 1 else 0) - (1 if rpn >= 1 else 0)
                nxt[idx, sid] = state_to_id[(rn, rpn, (), np30, np90)]
                cW[0, idx, sid] = (dn7 + past7) ** 2
                cW[1, idx, sid] = (dn30 + past30) ** 2
                cW[2, idx, sid] = (dn90 + past90) ** 2
                idx += 1

    c_add = np.empty((4, n_s), dtype=np.float64)
    c_add[0, :] = 0.0
    c_add[1, :] = float(C_clip * C_clip)
    c_add[2, :] = float(C_clip * C_clip)
    c_add[3, :] = float((C_clip - 1) * (C_clip - 1))

    is_diag = np.zeros(n_s, dtype=bool)
    is_diag[: w_max + 1] = True
    diag_ids = np.arange(w_max + 1, dtype=np.int32)
    l2 = np.array([inv_l2_sq(f7), inv_l2_sq(f30), inv_l2_sq(f90)], dtype=np.float64)

    return {
        "nS": n_s,
        "nxt": nxt,
        "cW": cW,
        "cAdd": c_add,
        "is_diag": is_diag,
        "diag_ids": diag_ids,
        "sync_nonempty_hist_ids": np.array(sync_nonempty_hist_ids, dtype=np.int32),
        "l2": l2,
        "f_list": (f7, f30, f90),
        "q_list": (2, 128, 1024),
        "build_s": time.perf_counter() - t0,
    }


def compute_extended_vtail_with_paths(
    nxt: np.ndarray, ew_d: np.ndarray, cW: np.ndarray, max_steps: int = 120
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact extended V_tail(r, r', h_diff) fixpoint under post-I shared actions a in {0, 3},
    along with its exact 3-component distinct cost feature vector vt_feat (3, nS) for cutting planes.
    """
    n_s = nxt.shape[1]
    vt = np.zeros(n_s, dtype=np.float64)
    vt_feat = np.zeros((3, n_s), dtype=np.float64)
    fix_iters = 0
    for it in range(1, max_steps + 1):
        c0 = ew_d[0] + vt[nxt[0]]
        c3 = ew_d[3] + vt[nxt[3]]
        take3 = c3 > c0
        vt_new = np.where(take3, c3, c0)
        act_t = np.where(take3, 3, 0)
        nxt_t = np.where(take3, nxt[3], nxt[0])
        feat_new = np.where(
            take3[None, :],
            cW[:, 3, :] + vt_feat[:, nxt[3]],
            cW[:, 0, :] + vt_feat[:, nxt[0]],
        )
        max_diff = float(np.max(np.abs(vt_new - vt)))
        vt = vt_new
        vt_feat = feat_new
        if max_diff == 0.0 and it >= 97:
            fix_iters = it
            break
        fix_iters = it
    return vt, vt_feat, fix_iters


def trace_extended_path_features(
    nxt: np.ndarray,
    is_diag: np.ndarray,
    cW: np.ndarray,
    cAdd: np.ndarray,
    vt_feat: np.ndarray,
    dp_res: Dict[str, Any],
    h: int,
) -> np.ndarray:
    """Return 4D feature [dist_W7, dist_W30, dist_W90, add] on optimal h-step trajectory + extended V_tail."""
    s = int(dp_res["best_u0"][h - 1])
    acts = dp_res["best_acts"]
    feat_d = np.zeros(3, dtype=np.float64)
    feat_a = 0.0
    for step in range(h - 1, -1, -1):
        a = int(acts[step, s])
        feat_d += cW[:, a, s]
        feat_a += float(cAdd[a, s])
        s = int(nxt[a, s])
    feat_d += vt_feat[:, s]
    return np.array([feat_d[0], feat_d[1], feat_d[2], feat_a], dtype=np.float64)


def solve_bestd_cutting_plane(
    auto: Dict[str, Any],
    curve: core.PrivacyCurveSpec,
    alpha_init: np.ndarray,
    alpha_add_m1: float = 0.0,
    m_svc: int = 5,
    verify_int: bool = True,
) -> Dict[str, Any]:
    """
    Fast cutting-plane solver (~1s) optimizing alpha_d = (alpha_7, alpha_30, alpha_90)
    to minimize sum_W MSE_W subject to exact RLL(W) + optional additive C=50 budget curve.
    """
    nxt = auto["nxt"]
    cW = auto["cW"]
    cAdd = auto["cAdd"]
    is_diag = auto["is_diag"]
    diag_ids = auto["diag_ids"]
    l2 = auto["l2"]
    n_s = auto["nS"]
    hk = curve.h_knot
    rho_h = np.array([curve.eval_h(h) for h in range(1, hk + 1)], dtype=np.float64)
    c_vec = 0.5 * l2
    key_h = sorted(set([1, 7, 14, 30, 60, 90, 180, hk]))

    cuts_A: List[np.ndarray] = []
    cuts_b: List[float] = []
    alpha_d = np.asarray(alpha_init, dtype=np.float64).copy()

    for it in range(16):
        ew_d = alpha_d[0] * cW[0] + alpha_d[1] * cW[1] + alpha_d[2] * cW[2]
        ew_j = ew_d + float(alpha_add_m1) * cAdd
        vt_d, vt_feat, fix_it = compute_extended_vtail_with_paths(nxt, ew_d, cW)
        dp = core.exact_finite_h_dp_with_paths(nxt, is_diag, ew_j, vt_d, h_max=hk)
        hw = core.howard_max_mean_cycle(nxt, ew_j)
        cert = core.certify_infinite_horizon_affine(
            nxt, is_diag, ew_j, vt_d, hw["lam_star"], h_knot=hk, return_potential=False, verify_integer=False
        )
        chk = core.verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], curve)
        if it > 0 and chk["max_rel_overall"] <= 1e-6:
            break

        rel_fin = (dp["opt"] - rho_h) / rho_h
        h_worst = int(np.argmax(rel_fin)) + 1
        for hh in sorted(set(key_h + [h_worst])):
            if it == 0 or rel_fin[hh - 1] > 1e-8 or hh == h_worst:
                f4 = trace_extended_path_features(nxt, is_diag, cW, cAdd, vt_feat, dp, hh)
                rhs = float(rho_h[hh - 1]) - float(f4[3]) * float(alpha_add_m1)
                assert rhs > 0.0, f"Non-positive RHS at h={hh}: {rhs}"
                cuts_A.append(f4[:3])
                cuts_b.append(rhs)

        # Cycle cut
        cnodes, cacts = hw["cycle_nodes"], hw["cycle_acts"]
        cyc_d = np.zeros(3, dtype=np.float64)
        cyc_a = 0.0
        for u_c, a_c in zip(cnodes, cacts):
            cyc_d += cW[:, int(a_c), int(u_c)]
            cyc_a += float(cAdd[int(a_c), int(u_c)])
        cyc_d /= float(len(cnodes))
        cyc_a /= float(len(cnodes))
        rhs_cyc = float(curve.beta_tail) - cyc_a * float(alpha_add_m1)
        assert rhs_cyc > 0.0
        cuts_A.append(cyc_d)
        cuts_b.append(rhs_cyc)

        # H0 tail envelope check over extended horizon 2*hk if needed
        if chk["rel_tail_at_knot"] > 1e-8 and chk["rel_tail_at_knot"] > chk["max_rel_finite"]:
            h2 = 2 * hk
            dp2 = core.exact_finite_h_dp_with_paths(nxt, is_diag, ew_j, vt_d, h_max=h2)
            rho2 = np.asarray(curve.eval_h(np.arange(1, h2 + 1)), dtype=np.float64)
            rel2 = (dp2["opt"] - rho2) / rho2
            hw2 = int(np.argmax(rel2)) + 1
            f42 = trace_extended_path_features(nxt, is_diag, cW, cAdd, vt_feat, dp2, hw2)
            rhs2 = float(rho2[hw2 - 1]) - float(f42[3]) * float(alpha_add_m1)
            cuts_A.append(f42[:3])
            cuts_b.append(rhs2)

        alpha_d, _ = core.solve_convex_from_cuts(
            np.vstack(cuts_A), np.array(cuts_b, dtype=np.float64), c_vec, alpha_init=alpha_d if it > 0 else None
        )

    return certify_given_alpha_d(auto, curve, alpha_d, alpha_add_m1, m_svc=m_svc, verify_int=verify_int)


def certify_given_alpha_d(
    auto: Dict[str, Any],
    curve: core.PrivacyCurveSpec,
    alpha_d: np.ndarray,
    alpha_add_m1: float = 0.0,
    m_svc: int = 5,
    verify_int: bool = True,
) -> Dict[str, Any]:
    """Scale/back-off alpha_d cleanly until 10^14 integer certification passes with 0 violations."""
    nxt = auto["nxt"]
    cW = auto["cW"]
    cAdd = auto["cAdd"]
    is_diag = auto["is_diag"]
    l2 = auto["l2"]
    hk = curve.h_knot

    def _check_float(ad: np.ndarray) -> Dict[str, Any]:
        ew_d = ad[0] * cW[0] + ad[1] * cW[1] + ad[2] * cW[2]
        ew_j = ew_d + float(alpha_add_m1) * cAdd
        vt_d, _, fix_it = compute_extended_vtail_with_paths(nxt, ew_d, cW)
        dp = core.exact_finite_h_dp(nxt, is_diag, ew_j, vt_d, h_max=hk)
        hw = core.howard_max_mean_cycle(nxt, ew_j)
        cert = core.certify_infinite_horizon_affine(
            nxt, is_diag, ew_j, vt_d, hw["lam_star"], h_knot=hk, return_potential=True, verify_integer=False
        )
        chk = core.verify_curve_compliance(dp["opt"], cert["B_tail"], cert["lam_cert"], curve)
        return {
            "chk": chk,
            "dp": dp,
            "hw": hw,
            "cert": cert,
            "ew_j": ew_j,
            "vt_d": vt_d,
            "fix_it": fix_it,
        }

    ad = np.asarray(alpha_d, dtype=np.float64).copy()
    r0 = _check_float(ad)
    if alpha_add_m1 == 0.0:
        s_div = (1.0 + r0["chk"]["max_rel_overall"]) * (1.0 + 2e-6)
        ad = ad / s_div
    elif not r0["chk"]["feasible"] or r0["chk"]["max_rel_overall"] > -1e-7:
        lo, hi = 0.85, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if _check_float(ad * mid)["chk"]["max_rel_overall"] <= -2e-6:
                lo = mid
            else:
                hi = mid
        ad = ad * lo

    rf = _check_float(ad)
    assert rf["chk"]["feasible"], f"Compliance check failed: {rf['chk']}"

    ic_res = None
    if verify_int:
        t_ic = time.perf_counter()
        ic_res = core.verify_cert_exact_integer(
            nxt, is_diag, rf["ew_j"], rf["vt_d"], rf["cert"]["lam_cert"],
            h_knot=hk, curve=curve, int_scale=10**14, R_warm=rf["cert"]["R_potential"]
        )
        assert ic_res["violations"] == 0, f"10^14 int violations: {ic_res}"
        ic_res["cert_s"] = round(time.perf_counter() - t_ic, 3)

    # Diagnostic check: max V_tail on synchronized (r==rp) states with non-zero FIR history
    sync_ne_ids = auto["sync_nonempty_hist_ids"]
    max_sync_nonempty_vt = float(np.max(rf["vt_d"][sync_ne_ids])) if len(sync_ne_ids) else 0.0

    sigs_m5 = np.sqrt(float(m_svc) / (2.0 * ad))
    rmses_m5 = sigs_m5 * np.sqrt(l2)
    joint_m5 = float(math.sqrt(float(np.sum(rmses_m5 * rmses_m5))))
    return {
        "alpha_dist_m1": [float(x) for x in ad],
        "sigma_m5": [float(x) for x in sigs_m5],
        "rmse_m5_by_W": [float(x) for x in rmses_m5],
        "rmse_m5_joint": joint_m5,
        "mse_m5_joint": float(joint_m5 * joint_m5),
        "vtail_fix_iters": int(rf["fix_it"]),
        "max_sync_nonempty_hist_vt": max_sync_nonempty_vt,
        "lam_cert": float(rf["cert"]["lam_cert"]),
        "integer_cert": {
            "violations": int(ic_res["violations"]),
            "cert_s": float(ic_res["cert_s"]),
            "min_term_diff_int": int(ic_res["min_term_diff_int"]),
            "max_edge_res_int": int(ic_res["max_edge_res_int"]),
            "max_curve_margin_int": int(ic_res["max_curve_margin_int"]),
        } if ic_res else None,
    }


def solve_bestd_w90_and_proportional(
    auto: Dict[str, Any],
    curve: core.PrivacyCurveSpec,
    w_ind: np.ndarray,
    target_w90: float,
    target_w30: float,
    m_svc: int = 5,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fast scalar scaling (since alpha_add_m1 == 0) for W90-Matched & Proportional Coupled + Best-d."""
    nxt, cW, is_diag, diag_ids, l2 = auto["nxt"], auto["cW"], auto["is_diag"], auto["diag_ids"], auto["l2"]
    hk = curve.h_knot
    rho_h = np.array([curve.eval_h(h) for h in range(1, hk + 1)], dtype=np.float64)

    def _fast_eval(u_dir: np.ndarray) -> np.ndarray:
        ew = u_dir[0] * cW[0] + u_dir[1] * cW[1] + u_dir[2] * cW[2]
        vt, _, _ = compute_extended_vtail_with_paths(nxt, ew, cW)
        V = vt.copy()
        r_fin = 0.0
        for hi in range(hk):
            V = np.max(ew + V[nxt], axis=0)
            rh = float(np.max(V[diag_ids])) / rho_h[hi]
            if rh > r_fin:
                r_fin = rh
        lam = float(core.howard_max_mean_cycle(nxt, ew)["lam_star"]) * (1.0 + 1e-8) + 1e-13
        cert = core.certify_infinite_horizon_affine(nxt, is_diag, ew, vt, lam, h_knot=hk, return_potential=False, verify_integer=False)
        r_max = max(r_fin, lam / curve.beta_tail, (cert["B_tail"] + lam * hk) / rho_h[-1])
        ad = u_dir / (r_max * (1.0 + 2e-6))
        return np.sqrt(float(m_svc) * l2 / (2.0 * ad))

    # 1. Proportional strict dominance
    prop_res = certify_given_alpha_d(auto, curve, w_ind, 0.0, m_svc=m_svc, verify_int=True)

    # 2. W90-Matched (match Indep Best-d W=90, hold W=30 close, minimize W=7)
    def _obj_w90(th: np.ndarray) -> float:
        u = w_ind * np.array([1.0, math.exp(float(th[0])), math.exp(float(th[1]))], dtype=np.float64)
        rm = _fast_eval(u)
        pen = 5000.0 * max(0.0, float(rm[2]) - target_w90) ** 2 + 1200.0 * max(0.0, float(rm[1]) - target_w30) ** 2
        return float(rm[0] ** 2 + rm[1] ** 2 + pen)

    sol = minimize(_obj_w90, [-0.02, -0.06], method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-2, "maxiter": 60})
    u_w90 = w_ind * np.array([1.0, math.exp(float(sol.x[0])), math.exp(float(sol.x[1]))], dtype=np.float64)
    w90_res = certify_given_alpha_d(auto, curve, u_w90, 0.0, m_svc=m_svc, verify_int=True)
    return w90_res, prop_res


def _exact_single_window_bestd_curve(W: int, f_arr: np.ndarray, curve: core.PrivacyCurveSpec) -> Dict[str, Any]:
    d = len(f_arr) - 1
    z_hist = (0,) * max(0, d - 1)
    s2id: Dict[Tuple[Any, ...], int] = {}
    sts: List[Tuple[Any, ...]] = []
    q: deque = deque()
    for r0 in range(W + 1):
        st = (r0, r0, z_hist)
        s2id[st] = len(sts)
        sts.append(st)
        q.append(st)
    while q:
        r, rp, hist = q.popleft()
        del_cur = (1 if r >= 1 else 0) - (1 if rp >= 1 else 0)
        nh = ((del_cur,) + hist[:-1]) if d >= 2 else ()
        for b in (0, 1):
            rn = W if b == 1 else max(0, r - 1)
            for bp in (0, 1):
                rpn = W if bp == 1 else max(0, rp - 1)
                nst = (rn, rpn, nh)
                if nst not in s2id:
                    s2id[nst] = len(sts)
                    sts.append(nst)
                    q.append(nst)
    nS = len(sts)
    nxt = np.zeros((4, nS), dtype=np.int32)
    ew = np.zeros((4, nS), dtype=np.float64)
    for sid, (r, rp, hist) in enumerate(sts):
        del_cur = (1 if r >= 1 else 0) - (1 if rp >= 1 else 0)
        nh = ((del_cur,) + hist[:-1]) if d >= 2 else ()
        past = (f_arr[1] * del_cur if d >= 1 else 0.0) + sum(f_arr[j] * hist[j - 2] for j in range(2, d + 1))
        idx = 0
        for b in (0, 1):
            rn = W if b == 1 else max(0, r - 1)
            for bp in (0, 1):
                rpn = W if bp == 1 else max(0, rp - 1)
                dn = (1 if rn >= 1 else 0) - (1 if rpn >= 1 else 0)
                nxt[idx, sid] = s2id[(rn, rpn, nh)]
                ew[idx, sid] = (dn + past) ** 2
                idx += 1
    diag = np.arange(W + 1, dtype=np.int32)
    vt = np.zeros(nS, dtype=np.float64)
    for _ in range(W + d + 6):
        vt = np.maximum(ew[0] + vt[nxt[0]], ew[3] + vt[nxt[3]])
    S_h = np.empty(curve.h_knot, dtype=np.float64)
    V = vt.copy()
    for hi in range(curve.h_knot):
        V = np.max(ew + V[nxt], axis=0)
        S_h[hi] = float(np.max(V[diag]))
    slope = float(core.howard_max_mean_cycle(nxt, ew)["lam_star"])
    lam_c = slope * (1.0 + 1e-8) + 1e-13
    cert = core.certify_infinite_horizon_affine(nxt, np.arange(nS) <= W, ew, vt, lam_c, h_knot=curve.h_knot, return_potential=False, verify_integer=False)
    S_h[-1] = max(S_h[-1], cert["B_tail"] + lam_c * curve.h_knot)
    return {"S_h": S_h, "slope": lam_c, "nS": nS}


def solve_bestd_independent(auto: Dict[str, Any], curve: core.PrivacyCurveSpec, m_svc: int = 5) -> Dict[str, Any]:
    wins = (7, 30, 90)
    f_list = auto["f_list"]
    l2 = auto["l2"]
    cols, sls = [], []
    for W, f_arr in zip(wins, f_list):
        rw = _exact_single_window_bestd_curve(W, f_arr, curve)
        cols.append(rw["S_h"])
        sls.append(rw["slope"])
    b_ub = np.concatenate([curve.rho_prefix, [curve.beta_tail]])
    A_m = np.column_stack([np.concatenate([c, [s]]) for c, s in zip(cols, sls)])
    c_v = 0.5 * l2
    al, _ = core.solve_convex_from_cuts(A_m, b_ub, c_v)
    al /= (1.0 + 1e-6)
    sigs_m5 = [math.sqrt(float(m_svc) / (2.0 * float(a))) for a in al]
    rmses_m5 = [s * math.sqrt(float(vw)) for s, vw in zip(sigs_m5, l2)]
    joint_m5 = math.sqrt(sum(r * r for r in rmses_m5))
    return {
        "alpha_dist_m1": [float(x) for x in al],
        "sigma_m5": sigs_m5,
        "rmse_m5_by_W": rmses_m5,
        "rmse_m5_joint": float(joint_m5),
        "mse_m5_joint": float(joint_m5 * joint_m5),
    }


def run_fir_dg_trials(
    y_int: np.ndarray,
    int_taps: np.ndarray,
    f_coeffs: np.ndarray,
    q_den: int,
    sigma_m5: float,
    n_trials: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_ser, t_tot = y_int.shape
    z_int = np.zeros_like(y_int, dtype=np.int64)
    for j, c_int in enumerate(int_taps.tolist()):
        if j == 0:
            z_int += int(c_int) * y_int
        elif t_tot > j:
            z_int[:, j:] += int(c_int) * y_int[:, :-j]
    sigma_q = float(sigma_m5) * float(q_den)
    noise = core.antithetic_discrete_gaussian(sigma_q, (n_trials, n_ser, t_tot), rng).astype(np.float64)
    y_noisy = z_int[None, :, :].astype(np.float64) + noise
    return lfilter([1.0 / float(q_den)], f_coeffs, y_noisy, axis=-1)


def summarize_3win(est3: np.ndarray, true3: np.ndarray) -> Dict[str, Any]:
    ev = est3[:, :, :, e06.EVAL_SLICE]
    iso_v = (ev[0] > ev[1] + 1e-9) | (ev[1] > ev[2] + 1e-9)
    neg_v = (ev[0] < -1e-9) | (ev[1] < -1e-9) | (ev[2] < -1e-9)
    tot_v = iso_v | neg_v
    by_w: Dict[str, Any] = {}
    j_mse, j_bmse = 0.0, 0.0
    for iw, W in enumerate((7, 30, 90)):
        mw = e06.eval_distinct_metrics(est3[iw], None, true3[iw], None)
        by_w[str(W)] = mw
        j_mse += mw["total_rmse"] ** 2
        j_bmse += mw["bias_rmse"] ** 2
    return {
        "total_viol_pct": float(np.mean(tot_v) * 100.0),
        "iso_viol_pct": float(np.mean(iso_v) * 100.0),
        "neg_viol_pct": float(np.mean(neg_v) * 100.0),
        "joint_rmse": math.sqrt(j_mse),
        "joint_bias_rmse": math.sqrt(j_bmse),
        "by_W": by_w,
    }


def main() -> None:
    t0 = time.perf_counter()
    auto = build_bestd_coupled_automaton(C_clip=50)
    print(f"Built Best-d automaton: nS={auto['nS']} states in {auto['build_s']:.3f}s")

    tap7, f7 = dyadic_sqrt_integer_taps(1, 2)
    tap30, f30 = dyadic_sqrt_integer_taps(4, 128)
    tap90, f90 = dyadic_sqrt_integer_taps(6, 1024)
    int_taps_list = (tap7, tap30, tap90)
    f_list = (f7, f30, f90)
    q_list = (2, 128, 1024)
    print(f"Exact dyadic taps q={q_list}: W7={tap7.tolist()}, W30={tap30.tolist()}, W90={tap90.tolist()}")

    std = core.get_benchmark_curves()["Standard"]
    curve_fam = std.scaled(1.0 / 3.0)
    curve_23 = std.scaled(2.0 / 3.0)
    hk = std.h_knot
    h_grid = np.arange(1, hk + 1, dtype=np.float64)

    ind_bd = solve_bestd_independent(auto, curve_fam, m_svc=5)
    print(f"Indep. Best-d (Standard/3): RMSE={[round(x, 2) for x in ind_bd['rmse_m5_by_W']]} Joint={ind_bd['rmse_m5_joint']:.2f}")

    w_ind = np.array(ind_bd["alpha_dist_m1"], dtype=np.float64)
    t_s = time.perf_counter()
    cp_minsum = solve_bestd_cutting_plane(auto, curve_fam, w_ind, 0.0, m_svc=5, verify_int=True)
    cp_w90, cp_prop = solve_bestd_w90_and_proportional(auto, curve_fam, w_ind, ind_bd["rmse_m5_by_W"][2], ind_bd["rmse_m5_by_W"][1], m_svc=5)
    print(f"Coupled + Best-d Min-Sum-MSE:  {[round(x,2) for x in cp_minsum['rmse_m5_by_W']]} Joint={cp_minsum['rmse_m5_joint']:.2f} "
          f"vt_fix={cp_minsum['vtail_fix_iters']} sync_ne_vt={cp_minsum['max_sync_nonempty_hist_vt']:.3e} viol=0 cert={cp_minsum['integer_cert']['cert_s']}s")
    print(f"Coupled + Best-d W90-Matched:  {[round(x,2) for x in cp_w90['rmse_m5_by_W']]} Joint={cp_w90['rmse_m5_joint']:.2f} viol=0 cert={cp_w90['integer_cert']['cert_s']}s")
    print(f"Coupled + Best-d Proportional: {[round(x,2) for x in cp_prop['rmse_m5_by_W']]} Joint={cp_prop['rmse_m5_joint']:.2f} viol=0 cert={cp_prop['integer_cert']['cert_s']}s")

    # Cross-family C=50, m=5 (Uniform 2*rho/3 & Curve-Aware 50/50)
    C_clip = 50
    m_svc = 5
    c_vec_sq = float(m_svc * C_clip * C_clip)
    sig_add_u = max(
        float(np.max(np.sqrt(h_grid * c_vec_sq / (2.0 * curve_fam.rho_prefix)))),
        math.sqrt(c_vec_sq / (2.0 * curve_fam.beta_tail)),
    ) * (1.0 + 1e-9)
    alpha_add_u = float(m_svc) / (2.0 * sig_add_u * sig_add_u)

    curve_left_u = core.PrivacyCurveSpec(
        "Uniform_Leftover_BestD",
        curve_23.rho_prefix - h_grid * alpha_add_u * float(C_clip * C_clip),
        float(curve_23.beta_tail - alpha_add_u * float(C_clip * C_clip)),
        hk,
    )
    cp_u_shbdg_ind = solve_bestd_cutting_plane(auto, curve_left_u, cp_minsum["alpha_dist_m1"], 0.0, m_svc=5, verify_int=True)
    cp_u_fa = solve_bestd_cutting_plane(auto, curve_23, cp_u_shbdg_ind["alpha_dist_m1"], alpha_add_u, m_svc=5, verify_int=True)

    print(f"Uniform Shared-Bdg Indep. (Coupled-Win Best-d): {[round(x,2) for x in cp_u_shbdg_ind['rmse_m5_by_W']]} Joint={cp_u_shbdg_ind['rmse_m5_joint']:.2f} cert={cp_u_shbdg_ind['integer_cert']['cert_s']}s")
    print(f"Uniform Shared-Adv Fixed-Add (Coupled + Best-d): {[round(x,2) for x in cp_u_fa['rmse_m5_by_W']]} Joint={cp_u_fa['rmse_m5_joint']:.2f} "
          f"(MSE vs ShBdg={100*(1-(cp_u_fa['rmse_m5_joint']/cp_u_shbdg_ind['rmse_m5_joint'])**2):.1f}%, vs Fix13={100*(1-(cp_u_fa['rmse_m5_joint']/cp_minsum['rmse_m5_joint'])**2):.1f}%, cert={cp_u_fa['integer_cert']['cert_s']}s)")

    beta_add_ca = std.beta_tail / 3.0
    curve_dist_ca = core.PrivacyCurveSpec("CA_Dist50", (std.rho_prefix - h_grid * beta_add_ca) * 0.5, (std.beta_tail - beta_add_ca) * 0.5, hk)
    curve_joint_ca = core.PrivacyCurveSpec("CA_Joint", curve_dist_ca.rho_prefix + h_grid * beta_add_ca, float(curve_dist_ca.beta_tail + beta_add_ca), hk)
    sig_add_ca = math.sqrt(c_vec_sq / (2.0 * beta_add_ca)) * (1.0 + 1e-9)
    alpha_add_ca = float(m_svc) / (2.0 * sig_add_ca * sig_add_ca)

    cp_ca_ind = solve_bestd_cutting_plane(auto, curve_dist_ca, cp_minsum["alpha_dist_m1"], 0.0, m_svc=5, verify_int=True)
    cp_ca_fa = solve_bestd_cutting_plane(auto, curve_joint_ca, cp_ca_ind["alpha_dist_m1"], alpha_add_ca, m_svc=5, verify_int=True)
    print(f"CA50 Indep. Adv (Coupled-Win Best-d): {[round(x,2) for x in cp_ca_ind['rmse_m5_by_W']]} Joint={cp_ca_ind['rmse_m5_joint']:.2f} cert={cp_ca_ind['integer_cert']['cert_s']}s")
    print(f"CA50 Shared-Adv Fixed-Add (Best-d):   {[round(x,2) for x in cp_ca_fa['rmse_m5_by_W']]} Joint={cp_ca_fa['rmse_m5_joint']:.2f} "
          f"(MSE vs CA50 Ind={100*(1-(cp_ca_fa['rmse_m5_joint']/cp_ca_ind['rmse_m5_joint'])**2):.1f}%, cert={cp_ca_fa['integer_cert']['cert_s']}s)")

    # Analytical summary
    analytical = {
        "dyadic_denominators": {"W7": 2, "W30": 128, "W90": 1024},
        "dyadic_int_taps": {"W7": tap7.tolist(), "W30": tap30.tolist(), "W90": tap90.tolist()},
        "l2_sq_factors": [float(x) for x in auto["l2"]],
        "Indep_BestD": ind_bd,
        "Coupled_BestD_MinSumMSE": cp_minsum,
        "Coupled_BestD_W90Matched": cp_w90,
        "Coupled_BestD_Proportional": cp_prop,
        "Uniform_SharedBdg_Indep_BestD": cp_u_shbdg_ind,
        "Uniform_SharedAdv_FixedAdd_BestD": cp_u_fa,
        "CA50_Indep_BestD": cp_ca_ind,
        "CA50_SharedAdv_FixedAdd_BestD": cp_ca_fa,
    }

    specs_emp = {
        "Indep_BestD": ind_bd,
        "Coupled_BestD_MinSumMSE": cp_minsum,
        "Coupled_BestD_W90Matched": cp_w90,
        "Coupled_BestD_Proportional": cp_prop,
        "Uniform_SharedBdg_Indep_BestD": cp_u_shbdg_ind,
        "Uniform_SharedAdv_FixedAdd_BestD": cp_u_fa,
        "CA50_Indep_BestD": cp_ca_ind,
        "CA50_SharedAdv_FixedAdd_BestD": cp_ca_fa,
    }

    # Also compute exact CRN-paired Order-1 W90-Matched vs Single-Window-Opt across W=(7,30,90)!
    res_json_path = THIS_DIR / "results" / "full_results.json"
    old_res = json.loads(res_json_path.read_text(encoding="utf-8"))
    cal_st = old_res["calibrations"]["distinct_m1"]
    par_o1 = old_res["distinct_pareto_w90_matched"]["w90_matched"]
    swo_o1 = cal_st["single_window_opt"]

    bundles = e06.load_all_datasets()
    wins = (7, 30, 90)
    by_ds: Dict[str, Any] = {}
    paired_o1_by_ds: Dict[str, Any] = {}

    for b_idx, b in enumerate(bundles):
        d_m = core.compute_exact_distinct_from_pairs(b.pair_u, b.pair_item, b.pair_day, b.n_services, wins, e06.TOTAL_DAYS)
        y_ints = [d_m[W].astype(np.int64) for W in wins]
        true3 = np.stack([yi.astype(np.float64) for yi in y_ints], axis=0)
        ds_rec: Dict[str, Any] = {}

        for sk, sdict in specs_emp.items():
            rng = np.random.default_rng(20261214 + b_idx * 100)
            est_list, var_list = [], []
            for iw, W in enumerate(wins):
                sig_m5 = float(sdict["sigma_m5"][iw])
                var_w = (sig_m5 * sig_m5) * float(auto["l2"][iw])
                var_list.append(var_w)
                est_w = run_fir_dg_trials(y_ints[iw], int_taps_list[iw], f_list[iw], q_list[iw], sig_m5, e06.N_CRN_A, rng)
                est_list.append(est_w)
            est3 = np.stack(est_list, axis=0)
            inv_w = (1.0 / var_list[0], 1.0 / var_list[1], 1.0 / var_list[2])
            raw_sum = summarize_3win(est3, true3)
            pava_est3 = e06.project_nested_monotonicity_pava(est3, inv_w, clip_nonneg=True)
            pava_sum = summarize_3win(pava_est3, true3)
            assert pava_sum["total_viol_pct"] == 0.0
            ds_rec[f"{sk}_Raw"] = raw_sum
            ds_rec[f"{sk}_PAVA"] = pava_sum
        by_ds[b.name] = ds_rec

        # Paired Order-1 W90-Matched vs Single-Window-Opt on same per-window CRN stream
        sc = math.sqrt(5.0)
        est_wm3, est_sw3 = [], []
        for iw, W in enumerate(wins):
            rng_p = np.random.default_rng(20261214 + 9000 + b_idx * 10 + iw)
            est_wm3.append(e06.run_rational_dg_trials(
                y_ints[iw], par_o1["p_nums"][iw], par_o1["q_den"], par_o1["sigma_unit_m1"][iw] * sc * par_o1["q_den"], e06.N_CRN_A, rng_p
            ))
            rng_p2 = np.random.default_rng(20261214 + 9000 + b_idx * 10 + iw)
            est_sw3.append(e06.run_rational_dg_trials(
                y_ints[iw], swo_o1["p_nums"][iw], swo_o1["q_den"], swo_o1["sigma_unit_m1"][iw] * sc * swo_o1["q_den"], e06.N_CRN_A, rng_p2
            ))
        est_wm3 = np.stack(est_wm3, axis=0)
        est_sw3 = np.stack(est_sw3, axis=0)
        paired_o1_by_ds[b.name] = {
            "W90Matched": summarize_3win(est_wm3, true3),
            "SingleWindowOpt": summarize_3win(est_sw3, true3),
        }
        w90_d = paired_o1_by_ds[b.name]["W90Matched"]["by_W"]["90"]["total_rmse"] - paired_o1_by_ds[b.name]["SingleWindowOpt"]["by_W"]["90"]["total_rmse"]
        print(
            f"[{b.name}] Best-d Raw Joint: MinSum={ds_rec['Coupled_BestD_MinSumMSE_Raw']['joint_rmse']:.2f}, "
            f"W90={ds_rec['Coupled_BestD_W90Matched_Raw']['joint_rmse']:.2f}, Prop={ds_rec['Coupled_BestD_Proportional_Raw']['joint_rmse']:.2f} | "
            f"CF U={ds_rec['Uniform_SharedAdv_FixedAdd_BestD_Raw']['joint_rmse']:.2f}->PAVA={ds_rec['Uniform_SharedAdv_FixedAdd_BestD_PAVA']['joint_rmse']:.2f} | "
            f"O1 W90 paired diff={w90_d:+.4f}"
        )

    means: Dict[str, Any] = {}
    for sk in specs_emp:
        for reg in ("Raw", "PAVA"):
            rk = f"{sk}_{reg}"
            jm = [by_ds[b.name][rk]["joint_rmse"] for b in bundles]
            jb = [by_ds[b.name][rk]["joint_bias_rmse"] for b in bundles]
            w7 = [by_ds[b.name][rk]["by_W"]["7"]["total_rmse"] for b in bundles]
            w30 = [by_ds[b.name][rk]["by_W"]["30"]["total_rmse"] for b in bundles]
            w90 = [by_ds[b.name][rk]["by_W"]["90"]["total_rmse"] for b in bundles]
            means[rk] = {
                "mean_joint_rmse": float(np.mean(jm)),
                "mean_joint_bias_rmse": float(np.mean(jb)),
                "mean_w7_rmse": float(np.mean(w7)),
                "mean_w30_rmse": float(np.mean(w30)),
                "mean_w90_rmse": float(np.mean(w90)),
            }

    o1_paired_means = {}
    for key in ("W90Matched", "SingleWindowOpt"):
        o1_paired_means[key] = {
            "mean_w7_rmse": float(np.mean([paired_o1_by_ds[b.name][key]["by_W"]["7"]["total_rmse"] for b in bundles])),
            "mean_w30_rmse": float(np.mean([paired_o1_by_ds[b.name][key]["by_W"]["30"]["total_rmse"] for b in bundles])),
            "mean_w90_rmse": float(np.mean([paired_o1_by_ds[b.name][key]["by_W"]["90"]["total_rmse"] for b in bundles])),
            "mean_joint_rmse": float(np.mean([paired_o1_by_ds[b.name][key]["joint_rmse"] for b in bundles])),
        }

    def mse_red(new_r: float, ref_r: float) -> float:
        return (1.0 - (new_r / ref_r) ** 2) * 100.0

    emp_comp = {
        "u_raw_vs_shared_bdg_indep_mse_red_pct": mse_red(
            means["Uniform_SharedAdv_FixedAdd_BestD_Raw"]["mean_joint_rmse"],
            means["Uniform_SharedBdg_Indep_BestD_Raw"]["mean_joint_rmse"],
        ),
        "u_raw_vs_fixed_13_mse_red_pct": mse_red(
            means["Uniform_SharedAdv_FixedAdd_BestD_Raw"]["mean_joint_rmse"],
            means["Coupled_BestD_MinSumMSE_Raw"]["mean_joint_rmse"],
        ),
        "u_pava_vs_shared_bdg_indep_mse_red_pct": mse_red(
            means["Uniform_SharedAdv_FixedAdd_BestD_PAVA"]["mean_joint_rmse"],
            means["Uniform_SharedBdg_Indep_BestD_PAVA"]["mean_joint_rmse"],
        ),
        "u_pava_vs_fixed_13_mse_red_pct": mse_red(
            means["Uniform_SharedAdv_FixedAdd_BestD_PAVA"]["mean_joint_rmse"],
            means["Coupled_BestD_MinSumMSE_PAVA"]["mean_joint_rmse"],
        ),
        "ca50_raw_vs_indep_mse_red_pct": mse_red(
            means["CA50_SharedAdv_FixedAdd_BestD_Raw"]["mean_joint_rmse"],
            means["CA50_Indep_BestD_Raw"]["mean_joint_rmse"],
        ),
        "ca50_pava_vs_indep_mse_red_pct": mse_red(
            means["CA50_SharedAdv_FixedAdd_BestD_PAVA"]["mean_joint_rmse"],
            means["CA50_Indep_BestD_PAVA"]["mean_joint_rmse"],
        ),
        "minsum_pava_vs_indep_pava_mse_red_pct": mse_red(
            means["Coupled_BestD_MinSumMSE_PAVA"]["mean_joint_rmse"],
            means["Indep_BestD_PAVA"]["mean_joint_rmse"],
        ),
    }

    payload = {
        "n_trials_crn": e06.N_CRN_A,
        "analytical": analytical,
        "by_dataset": by_ds,
        "four_dataset_mean": means,
        "empirical_comparisons": emp_comp,
        "paired_o1_w90_reconciliation": {
            "by_dataset": paired_o1_by_ds,
            "four_dataset_mean": o1_paired_means,
        },
        "runtime_s": time.perf_counter() - t0,
    }

    obj = json.loads(res_json_path.read_text(encoding="utf-8"))
    obj.setdefault("final_rev_extensions", {})["bestd_r4_extensions"] = payload
    res_json_path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

    print("\n=== 4-Dataset Mean Summary (Best-d Cutting-Plane R4) ===")
    for rk, v in means.items():
        print(f"  {rk:44s}: W7={v['mean_w7_rmse']:6.2f} W30={v['mean_w30_rmse']:6.2f} W90={v['mean_w90_rmse']:6.2f} Joint={v['mean_joint_rmse']:6.2f} (|Bias|={v['mean_joint_bias_rmse']:4.1f})")
    print("Order-1 Paired 4-DS Mean:", json.dumps(o1_paired_means, indent=2))
    print("Empirical Comparisons:", json.dumps(emp_comp, indent=2))
    print(f"Finished cleanly in {payload['runtime_s']:.2f}s.")


if __name__ == "__main__":
    main()
