#!/usr/bin/env python3
"""
Second-round mathematical review supplementary checks:
  1) Curve-Aware 50/50 point p/q=(10,15,17)/20 + 6.04M-state sparse (0,1,7) neighborhood check.
  2) Uniform Shared-Budget, Independent Adversary middle baseline:
       B_D(h) = (2/3)*rho_bar(h) - h*(beta_tail/3) for h >= 1,
     with pure-integer K_int=10^14 certification and 3-layer MSE attribution.
Updates full_results.json and cert_bundle.json in place.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import rll_dp_core as rdp  # noqa: E402


def run_checks() -> None:
    t0 = time.perf_counter()
    results_path = EVAL_DIR / "results" / "full_results.json"
    cert_path = EVAL_DIR / "results" / "cert_bundle.json"
    res = json.loads(results_path.read_text(encoding="utf-8"))
    cb = json.loads(cert_path.read_text(encoding="utf-8"))

    curve_std = rdp.get_benchmark_curves()["Standard"]
    hk = curve_std.h_knot
    h_grid = np.arange(1, hk + 1, dtype=np.float64)
    beta_add = curve_std.beta_tail / 3.0
    curve_dist_ca = rdp.PrivacyCurveSpec(
        "CA_Dist_50",
        (curve_std.rho_prefix - h_grid * beta_add) * 0.5,
        (curve_std.beta_tail - beta_add) * 0.5,
        hk,
    )
    g90 = rdp.build_rll_joint_graph(90)

    # -------------------------------------------------------------------------
    # 1) Reviewer Order-1 point p/q=(10,15,17)/20 + 6.04M Sparse neighborhood
    # -------------------------------------------------------------------------
    print("=== [1] Checking CA50 Reviewer Point (10,15,17)/20 & 6M Sparse Neighborhood ===")
    rev_p = (10, 15, 17)
    rev_gs = [p / 20.0 for p in rev_p]
    ev_o1 = rdp.evaluate_joint_multiwindow_gamma(g90, (7, 30, 90), rev_gs, curve_dist_ca)
    al_o1 = np.asarray(ev_o1["alpha_m1"], dtype=np.float64)
    comp_o1 = rdp.compute_edge_components_first_order(g90, (7, 30, 90), rev_gs, n_services=1)
    w_o1 = np.tensordot(al_o1, comp_o1, axes=(0, 0))
    vt_o1 = rdp.compute_tail_value(g90, w_o1)
    hw_o1 = rdp.howard_max_mean_cycle(g90["nxt"], w_o1)
    ic_o1 = rdp.verify_cert_exact_integer(
        g90["nxt"], g90["is_diag"], w_o1, vt_o1, hw_o1["lam_star"],
        h_knot=hk, curve=curve_dist_ca, int_scale=10**14, R_warm=None
    )
    assert ic_o1["violations"] == 0, f"Order-1 (10,15,17)/20 int cert failed: {ic_o1}"
    o1_rev_rmse_m5 = math.sqrt(5.0 * ev_o1["mse_m1_sum"])
    o1_rev_by_w = [r * math.sqrt(5.0) for r in ev_o1["rmse_m1_by_W"]]
    print(f"  Order-1 (10,15,17)/20: Joint={o1_rev_rmse_m5:.4f}, byW={[round(x,3) for x in o1_rev_by_w]}, int_viol={ic_o1['violations']}")

    rev_cands = [
        (-10, 0, 15, 17),
        (-10, 1, 15, 17),
        (-10, -1, 15, 17),
        (-11, 1, 15, 17),
        (-9, 1, 15, 17),
    ]
    with rdp.CoupledSparseCppWorker() as worker:
        sp_rev = rdp.optimize_coupled_sparse_6m_cpp(
            curve_dist_ca, rev_cands, q_den=20, m_svc=5, max_cp_iters=10, worker=worker
        )
    w_rev = sp_rev["winner"]
    assert w_rev["cert_details"]["integer_cert"]["violations"] == 0
    sp_rev_rmse_m5 = float(w_rev["rmse_m5_joint"])
    gain_vs_rev_o1_var_pct = 100.0 * (1.0 - (sp_rev_rmse_m5 / o1_rev_rmse_m5) ** 2)
    print(
        f"  6M Sparse CA50 Reviewer Neighborhood Winner: p={w_rev['p_nums']}/20 Joint={sp_rev_rmse_m5:.4f} "
        f"(vs (10,15,17)/20 {o1_rev_rmse_m5:.4f}: {gain_vs_rev_o1_var_pct:+.3f}% var), int_viol=0"
    )
    for c in sp_rev["candidates"]:
        print(f"    cand {c['p_nums']}/20 -> Joint={c['rmse_m5_joint']:.4f}, byW={[round(x,2) for x in c['rmse_m5_by_W']]}")

    ca_rev_pack = {
        "order1_reviewer_point": {
            "p_nums": list(rev_p),
            "q_den": 20,
            "gammas": rev_gs,
            "alpha_m1": [float(x) for x in al_o1],
            "sigma_m5": [math.sqrt(5.0) / math.sqrt(2.0 * float(a)) for a in al_o1],
            "rmse_m5_by_W": o1_rev_by_w,
            "rmse_m5_joint": o1_rev_rmse_m5,
            "lam_star": float(hw_o1["lam_star"]),
            "integer_cert": {k: v for k, v in ic_o1.items() if k != "R_int"},
        },
        "sparse6m_neighborhood": sp_rev,
        "vs_reviewer_order1_var_red_pct": float(gain_vs_rev_o1_var_pct),
    }

    # -------------------------------------------------------------------------
    # 2) Uniform Shared-Budget, Independent Adversary Middle Baseline
    # -------------------------------------------------------------------------
    print("\n=== [2] Solving Uniform Shared-Budget, Indep. Adversary (B_D = 2*rho/3 - h*beta_tail/3) ===")
    bd_prefix = (2.0 / 3.0) * curve_std.rho_prefix - h_grid * beta_add
    bd_tail = (2.0 / 3.0) * curve_std.beta_tail - beta_add
    assert np.all(bd_prefix > 0.0) and bd_tail > 0.0
    assert np.all(np.diff(bd_prefix) > 0.0), "B_D(h) should remain strictly increasing"
    curve_BD = rdp.PrivacyCurveSpec("Uniform_SharedBdg_IndepAdv", bd_prefix, float(bd_tail), hk)

    opt_bd = rdp.optimize_distinct_canonical(curve_BD, q_den=20, windows=(7, 30, 90), graph_max=g90)
    best_mid = opt_bd["rll_dp_shared"]
    best_mid_ps = tuple(best_mid["p_nums"])
    print(f"  optimize_distinct_canonical on B_D: p={best_mid_ps}/20, Joint(m=5)={math.sqrt(5.0 * best_mid['mse_m1_sum']):.4f}")

    # Exhaustive check around neighborhood + (10..13, 14..17, 16..18)
    for p7 in range(9, 14):
        for p30 in range(14, 18):
            for p90 in range(15, 19):
                tup = (p7, p30, p90)
                cand = rdp.evaluate_joint_multiwindow_gamma(g90, (7, 30, 90), [p / 20.0 for p in tup], curve_BD)
                if cand["mse_m1_sum"] < best_mid["mse_m1_sum"] - 1e-12:
                    cand["p_nums"] = list(tup)
                    cand["q_den"] = 20
                    best_mid = cand
                    best_mid_ps = tup
                    print(f"  Better rational grid point on B_D: p={tup}/20, Joint(m=5)={math.sqrt(5.0 * best_mid['mse_m1_sum']):.4f}")

    al_mid = np.asarray(best_mid["alpha_m1"], dtype=np.float64)
    gs_mid = [p / 20.0 for p in best_mid_ps]
    comp_mid = rdp.compute_edge_components_first_order(g90, (7, 30, 90), gs_mid, n_services=1)
    w_mid = np.tensordot(al_mid, comp_mid, axes=(0, 0))
    vt_mid = rdp.compute_tail_value(g90, w_mid)
    hw_mid = rdp.howard_max_mean_cycle(g90["nxt"], w_mid)
    ic_mid = rdp.verify_cert_exact_integer(
        g90["nxt"], g90["is_diag"], w_mid, vt_mid, hw_mid["lam_star"],
        h_knot=hk, curve=curve_BD, int_scale=10**14, R_warm=None
    )
    assert ic_mid["violations"] == 0, f"B_D int cert failed: {ic_mid}"

    # Verify strict integer budget sum: cost_D_int(h) + ceil(K_int * h * beta_add) <= floor(K_int * 2/3 * rho_bar(h))
    S = 10**14
    worst_sum_slack_int = None
    # Check using B_D exact curve int check + explicit sum slack at all h=1..365 and slope
    sig_add_m5 = float(res["phase1_breakthroughs"]["distinct_additive_shared_adversary"]["Static"]["C=50"]["independent_baseline"]["add_sigma_m5"])
    c_add_vec_sq = 5.0 * (50.0 ** 2)
    add_step_rho = c_add_vec_sq / (2.0 * (sig_add_m5 ** 2))
    assert add_step_rho <= beta_add + 1e-15
    for h_i in range(1, hk + 1):
        bdg_23_int = math.floor(float((2.0 / 3.0) * curve_std.rho_prefix[h_i - 1]) * S)
        cost_add_int = math.ceil(float(h_i * add_step_rho) * S)
        # cost_D_int bounded by floor(B_D * S) + ic_mid["max_curve_margin_int"] (which is <= 0)
        bdg_BD_int = math.floor(float(curve_BD.rho_prefix[h_i - 1]) * S)
        # Re-verify direct combined slack >= 0: floor(B_D * S) + ceil(h * add * S) <= floor(2/3 * rho * S)
        slack_h = bdg_23_int - (bdg_BD_int + int(ic_mid["max_curve_margin_int"]) + cost_add_int)
        if worst_sum_slack_int is None or slack_h < worst_sum_slack_int:
            worst_sum_slack_int = slack_h
    assert worst_sum_slack_int is not None and worst_sum_slack_int >= 0, f"Sum slack violated: {worst_sum_slack_int}"
    slope_slack_int = math.floor((2.0 / 3.0) * curve_std.beta_tail * S) - (int(ic_mid["lam_int"]) + math.ceil(add_step_rho * S))
    assert slope_slack_int >= 0, f"Slope sum slack violated: {slope_slack_int}"

    mid_rmse_m5 = math.sqrt(5.0 * float(best_mid["mse_m1_sum"]))
    mid_by_w = [float(r) * math.sqrt(5.0) for r in best_mid["rmse_m1_by_W"]]
    da_st_50 = res["phase1_breakthroughs"]["distinct_additive_shared_adversary"]["Static"]["C=50"]
    ind_rmse = float(da_st_50["independent_baseline"]["dist_rmse_m5_joint"])
    fa_rmse = float(da_st_50["fixed_additive"]["dist_metrics"]["rmse_m5_joint"])

    realloc_mse_red_pct = 100.0 * (1.0 - (mid_rmse_m5 / ind_rmse) ** 2)
    pure_sa_mse_red_pct = 100.0 * (1.0 - (fa_rmse / mid_rmse_m5) ** 2)
    total_mse_red_pct = 100.0 * (1.0 - (fa_rmse / ind_rmse) ** 2)

    mid_pack = {
        "p_nums": list(best_mid_ps),
        "q_den": 20,
        "gammas": gs_mid,
        "alpha_m1": [float(x) for x in al_mid],
        "sigma_m5": [math.sqrt(5.0) / math.sqrt(2.0 * float(a)) for a in al_mid],
        "rmse_m5_by_W": mid_by_w,
        "rmse_m5_joint": mid_rmse_m5,
        "lam_star": float(hw_mid["lam_star"]),
        "integer_cert": {k: v for k, v in ic_mid.items() if k != "R_int"},
        "combined_2over3_min_slack_int": int(worst_sum_slack_int),
        "combined_2over3_slope_slack_int": int(slope_slack_int),
        "reallocation_mse_red_vs_fixed_shares_pct": float(realloc_mse_red_pct),
        "pure_shared_adversary_mse_red_vs_mid_pct": float(pure_sa_mse_red_pct),
        "total_mse_red_vs_fixed_shares_pct": float(total_mse_red_pct),
    }

    print(
        f"  3-Layer Static Attribution:\n"
        f"    (1) Uniform Indep (Fixed Shares):      {ind_rmse:.2f}\n"
        f"    (2) Uniform Shared-Bdg, Indep. Adv.:   {mid_rmse_m5:.2f} (-{realloc_mse_red_pct:.2f}% MSE reallocation vs 1)\n"
        f"    (3) Uniform Shared-Adv (Fixed-Add):    {fa_rmse:.2f} (-{pure_sa_mse_red_pct:.2f}% pure shared-adv MSE vs 2; -{total_mse_red_pct:.2f}% total vs 1)\n"
        f"    min_slack_2over3={worst_sum_slack_int}, slope_slack={slope_slack_int}, int_viol=0"
    )

    # Persist into full_results.json and cert_bundle.json
    res["phase1_breakthroughs"]["coupled_sparse017_6m"]["ca50_reviewer_neighborhood_check"] = ca_rev_pack
    res["phase1_breakthroughs"]["distinct_additive_shared_adversary"]["Static"]["shared_budget_indep_adversary"] = mid_pack

    cb["phase1_breakthroughs"]["coupled_sparse017_6m"]["ca50_reviewer_neighborhood_check"] = ca_rev_pack
    cb["phase1_breakthroughs"]["distinct_additive_shared_adversary"]["Static"]["shared_budget_indep_adversary"] = mid_pack

    results_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    cert_path.write_text(json.dumps(cb, indent=2), encoding="utf-8")
    print(f"\nSaved updates to {results_path.name} and {cert_path.name} in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    run_checks()
