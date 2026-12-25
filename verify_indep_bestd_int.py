#!/usr/bin/env python3
"""
Exact K_int = 10^14 Howard Integer Certification for Independent Best-d d=(1,4,6).
Builds each isolated window automaton W in {7 (d=1), 30 (d=4), 90 (d=6)} using exact
dyadic integer taps q=(2, 128, 1024), certifies each window graph in pure upward-rounded
10^14 integer arithmetic via Howard potentials, and verifies that the sum of the three
conservative integer curves obeys the downward-floored Standard/3 privacy curve and
tail slope with zero violations across h in [1, 365] and all h >= 365.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import rll_dp_core as core  # noqa: E402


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
    return int_arr, f_arr


def build_isolated_bestd_graph(W: int, f_arr: np.ndarray) -> Dict[str, Any]:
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
    ew_unit = np.zeros((4, nS), dtype=np.float64)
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
                ew_unit[idx, sid] = (dn + past) ** 2
                idx += 1
    is_diag = np.arange(nS) <= W
    return {"W": W, "d": d, "nS": nS, "nxt": nxt, "ew_unit": ew_unit, "is_diag": is_diag}


def run_indep_bestd_integer_cert(
    alpha_dist_m1: List[float],
    curve_fam: core.PrivacyCurveSpec,
    int_scale: int = 10**14,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    specs = [(7, 1, 2), (30, 4, 128), (90, 6, 1024)]
    hk = curve_fam.h_knot

    per_w: Dict[str, Any] = {}
    sum_opt_int = [0] * hk
    sum_lam_int = 0
    sum_knot_env_int = 0

    for (W, d, q_den), a_w in zip(specs, alpha_dist_m1):
        _, f_arr = dyadic_sqrt_integer_taps(d, q_den)
        g = build_isolated_bestd_graph(W, f_arr)
        nxt = g["nxt"]
        is_diag = g["is_diag"]
        ew = float(a_w) * g["ew_unit"]

        vt = np.zeros(g["nS"], dtype=np.float64)
        for _ in range(W + d + 10):
            vt = np.maximum(ew[0] + vt[nxt[0]], ew[3] + vt[nxt[3]])

        hw = core.howard_max_mean_cycle(nxt, ew)
        lam_c = float(hw["lam_star"]) * (1.0 + 1e-8) + 1e-13
        cert = core.certify_infinite_horizon_affine(
            nxt, is_diag, ew, vt, lam_c, h_knot=hk, return_potential=True, verify_integer=False
        )

        t_w = time.perf_counter()
        A, N = nxt.shape
        nxt_l = nxt.tolist()
        w_int = [[math.ceil(float(ew[a, u]) * int_scale) for u in range(N)] for a in range(A)]
        vt_int = [math.ceil(float(vt[u]) * int_scale) for u in range(N)]
        lam_int = math.ceil(float(lam_c) * int_scale) + max(100, int(1e-11 * int_scale))
        R_warm = cert["R_potential"]
        R_int = [max(vt_int[u], math.ceil(float(R_warm[u]) * int_scale)) for u in range(N)]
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
            raise AssertionError(f"Window W={W} integer Bellman did not converge")

        min_term_diff_int = min(R_int[u] - vt_int[u] for u in range(N))
        assert min_term_diff_int >= 0
        max_edge_res_int = max(
            w_int[a][u] - lam_int - R_int[u] + R_int[nxt_l[a][u]]
            for a in range(A)
            for u in range(N)
        )
        assert max_edge_res_int <= 0

        w_i64 = np.array(w_int, dtype=np.int64)
        J_i64 = np.array(vt_int, dtype=np.int64)
        K_i64 = np.array(R_int, dtype=np.int64)
        opt_int: List[int] = []
        for _ in range(hk):
            J_i64 = np.max(w_i64 + J_i64[nxt], axis=0)
            K_i64 = np.max((w_i64 - lam_int) + K_i64[nxt], axis=0)
            opt_int.append(int(np.max(J_i64[is_diag])))
        B_tail_int = int(np.max(K_i64[is_diag]))

        for hi in range(hk):
            sum_opt_int[hi] += opt_int[hi]
        sum_lam_int += lam_int
        sum_knot_env_int += B_tail_int + hk * lam_int

        per_w[f"W{W}"] = {
            "W": W,
            "d": d,
            "q_den": q_den,
            "nS": int(N),
            "lam_int": int(lam_int),
            "B_tail_int": int(B_tail_int),
            "min_term_diff_int": int(min_term_diff_int),
            "max_edge_res_int": int(max_edge_res_int),
            "relax_iters_int": it_r + 1,
            "cert_s": round(time.perf_counter() - t_w, 3),
        }

    rho_floor = [math.floor(float(x) * int_scale) for x in curve_fam.rho_prefix[:hk]]
    beta_floor = math.floor(float(curve_fam.beta_tail) * int_scale)

    violations = 0
    max_curve_margin_int = None
    for hi in range(hk):
        diff = sum_opt_int[hi] - rho_floor[hi]
        if diff > 0:
            violations += 1
        if max_curve_margin_int is None or diff > max_curve_margin_int:
            max_curve_margin_int = diff
    knot_env_diff = sum_knot_env_int - rho_floor[hk - 1]
    slope_diff = sum_lam_int - beta_floor
    if knot_env_diff > 0:
        violations += 1
    if slope_diff > 0:
        violations += 1
    max_curve_margin_int = max(int(max_curve_margin_int), knot_env_diff, slope_diff)
    assert violations == 0, f"Indep Best-d integer violations={violations}, margin={max_curve_margin_int}"

    total_s = round(time.perf_counter() - t0, 3)
    return {
        "int_scale": int_scale,
        "violations": int(violations),
        "cert_s": float(total_s),
        "sum_lam_int": int(sum_lam_int),
        "beta_floor_int": int(beta_floor),
        "slope_slack_int": int(beta_floor - sum_lam_int),
        "knot_env_slack_int": int(rho_floor[hk - 1] - sum_knot_env_int),
        "max_curve_margin_int": int(max_curve_margin_int),
        "min_curve_slack_int": int(-max_curve_margin_int),
        "nS_by_W": {k: per_w[k]["nS"] for k in per_w},
        "total_nS": sum(per_w[k]["nS"] for k in per_w),
        "by_window": per_w,
    }


def main() -> None:
    res_path = THIS_DIR / "results" / "full_results.json"
    primary = json.loads(res_path.read_text(encoding="utf-8"))
    ind = primary["final_rev_extensions"]["bestd_r4_extensions"]["analytical"]["Indep_BestD"]
    alpha_dist_m1 = ind["alpha_dist_m1"]

    std = core.get_benchmark_curves()["Standard"]
    curve_fam = std.scaled(1.0 / 3.0)

    res = run_indep_bestd_integer_cert(alpha_dist_m1, curve_fam, int_scale=10**14)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
