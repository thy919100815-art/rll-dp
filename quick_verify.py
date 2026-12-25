#!/usr/bin/env python3
"""
Fast (< 60s) offline self-verification for the RLL-DP PVLDB Artifact.

Verifies without requiring large external raw datasets:
  1) Exact 8,281-state RLL product automaton, Howard max-mean cycle, and
     K_int = 10^14 pure-integer DP/Bellman certificates for Distinct (Equal-MSE,
     W90-Matched, Curve-Aware 50/50), Top-k full-period [1..995] integer audit,
     and Cross-Family Distinct + Additive (exhaustive 9-pair brute-force check
     plus live C=50 Uniform & Curve-Aware 50/50 integer certification).
  2) Native C++17 6.04M-state sparse (0,1,7) solver cross-validation against Python
     plus live K_int = 10^14 integer certification of the 6,036,849-state winner.
  3) Native C++17 streaming engine crash-recovery self-test verifying atomic
     temp+fsync+rename checkpoints, CRC64-ECMA integrity, idempotent log replay,
     91-day warmup gating, and parameterized W90-Matched PAVA weights.
  4) Regeneration of paper tables and standalone vector figures from bundled JSONs.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Any

import numpy as np

ARTIFACT_DIR = Path(__file__).resolve().parent
if str(ARTIFACT_DIR) not in sys.path:
    sys.path.insert(0, str(ARTIFACT_DIR))

import rll_dp_core as rdp  # noqa: E402


def _banner(idx: int, title: str) -> None:
    print(f"\n[{idx}/4] {title}")


def check_integer_certificates(cb: Dict[str, Any]) -> None:
    _banner(1, "Verifying 8,281-state automaton, Top-k [1..995], & Distinct+Additive integer certificates")
    t0 = time.perf_counter()
    curves = rdp.get_benchmark_curves()
    curve_std = curves["Standard"]
    hk = curve_std.h_knot

    curve_std_13 = rdp.PrivacyCurveSpec(
        "Standard_1over3", curve_std.rho_prefix / 3.0, curve_std.beta_tail / 3.0, hk
    )
    # Curve-Aware 50/50 split: Additive takes tight linear h * (beta_tail/3);
    # remaining prefix & tail are split 50/50 between Distinct and Top-k.
    h_grid = np.arange(1, hk + 1, dtype=np.float64)
    beta_add = curve_std.beta_tail / 3.0
    rho_add_vec = h_grid * beta_add
    rho_rem_vec = curve_std.rho_prefix - rho_add_vec
    beta_rem = curve_std.beta_tail - beta_add
    curve_ca_half = rdp.PrivacyCurveSpec(
        "Standard_CA5050_Half", 0.50 * rho_rem_vec, 0.50 * beta_rem, hk
    )

    g90 = rdp.build_rll_joint_graph(90)
    assert g90["N"] == 8281, f"Expected 8,281 product states, got {g90['N']}"

    # 1a. Distinct Uniform (Equal-MSE & W90-Matched) + Curve-Aware 50/50
    for name, row_key, c_spec in [
        ("Distinct Equal-MSE", "RLL-DP Coupled (Equal-MSE)", curve_std_13),
        ("Distinct W90-Matched", "RLL-DP Coupled (W90-Matched)", curve_std_13),
        ("Distinct Curve-Aware 50/50", "RLL-DP Coupled (Curve-Aware 50/50)", curve_ca_half),
    ]:
        row = cb["rows_full_precision"][row_key]
        w_e = rdp.compute_edge_weights_first_order(g90, (7, 30, 90), row["gammas"], row["alpha_m1"], n_services=1)
        vt = rdp.compute_tail_value(g90, w_e)
        hw = rdp.howard_max_mean_cycle(g90["nxt"], w_e)
        ic = rdp.verify_cert_exact_integer(
            g90["nxt"], g90["is_diag"], w_e, vt, hw["lam_star"],
            h_knot=hk, curve=c_spec, int_scale=10**14, R_warm=None
        )
        assert ic["violations"] == 0, f"{name} integer violations={ic['violations']}"
        print(
            f"  OK {name:<28s} | RMSE_m5={row['rmse_m5_joint']:.2f} | "
            f"edge_res_int={ic['max_edge_res_int']} | viol={ic['violations']}"
        )

    # 1b. Top-k full-period [1..995] integer check (Static & Curve-Aware 50/50)
    tk_b4 = cb["topk_common_bound_certificate"]["B4"]
    tk_b4_ca = cb["topk_common_bound_certificate"]["B4_curve_aware_50_50"]
    p_tk_st = rdp.verify_topk_full_period_integer(
        curve_std_13, B_cat=4, topk_k=3, gammas=tk_b4["gammas"], sigma_unit=tk_b4["sigma_unit"], windows=(7, 30, 90)
    )
    p_tk_ca = rdp.verify_topk_full_period_integer(
        curve_ca_half, B_cat=4, topk_k=3, gammas=tk_b4_ca["gammas"], sigma_unit=tk_b4_ca["sigma_unit"], windows=(7, 30, 90)
    )
    assert p_tk_st["violations_1_to_H_end"] == 0 and p_tk_ca["violations_1_to_H_end"] == 0
    u_ca = cb["curve_aware_allocation_certificates"]["utilization_comparison"]
    assert all(u_ca[k]["curve_aware"]["margin_int"] >= 0 for k in ("h=1", "h=2", "h=7", "h=30", "h=90", "h=365", "tail_slope"))
    print(
        f"  OK Top-k B_cat=4 full-period 1..995 | Static slack=+{p_tk_st['min_slack_1_to_H_end_int']:,} | "
        f"CA 50/50 slack=+{p_tk_ca['min_slack_1_to_H_end_int']:,} | viol=0/0"
    )

    # 1c. Cross-Family Distinct + Additive exhaustive 9-pair brute-force check & C=50 integer cert
    bf = rdp.verify_joint_dist_add_bruteforce()
    assert bf["verified"] and bf["max_abs_err"] <= 1e-12
    da_st = cb["phase1_breakthroughs"]["distinct_additive_shared_adversary"]["Static"]["C=50"]["fixed_additive"]
    assert da_st["integer_cert"]["violations"] == 0
    # Live re-verify Distinct+Additive C=50 Static point on 8,281-state graph
    comp_d, comp_a, comp_j = rdp.compute_distinct_additive_components(g90, (7, 30, 90), da_st["gammas"], 50)
    al_d = np.asarray(da_st["alpha_dist_m1"], dtype=np.float64)
    al_j = np.concatenate([al_d, [float(da_st["alpha_add_m1"])]])
    w_d = np.tensordot(al_d, comp_d, axes=(0, 0))
    w_j = np.tensordot(al_j, comp_j, axes=(0, 0))
    vt_d = rdp.compute_tail_value(g90, w_d)
    hw_j = rdp.howard_max_mean_cycle(g90["nxt"], w_j)
    curve_j_static = rdp.PrivacyCurveSpec("Joint_Static_2over3", (2.0 / 3.0) * curve_std.rho_prefix, (2.0 / 3.0) * curve_std.beta_tail, hk)
    ic_da = rdp.verify_cert_exact_integer(
        g90["nxt"], g90["is_diag"], w_j, vt_d, hw_j["lam_star"],
        h_knot=hk, curve=curve_j_static, int_scale=10**14, R_warm=None
    )
    assert ic_da["violations"] == 0, f"Dist+Add integer violations={ic_da['violations']}"
    print(
        f"  OK Dist+Add 9-pair brute-force max_abs_err={bf['max_abs_err']:.2e} | "
        f"Live C=50 RMSE={da_st['dist_metrics']['rmse_m5_joint']:.2f} | edge_res_int={ic_da['max_edge_res_int']} | viol=0 "
        f"({time.perf_counter()-t0:.2f}s)"
    )

    # 1d. Strict RLL(W) Markov spectral lower-bound self-check (zero illegal transitions, Parseval verified)
    fr = json.loads((ARTIFACT_DIR / "results" / "full_results.json").read_text(encoding="utf-8"))
    curve_1w = rdp.PrivacyCurveSpec("Standard_1over9", curve_std.rho_prefix / 9.0, curve_std.beta_tail / 9.0, hk)
    lb7 = rdp.solve_lti_spectral_lower_bound(7, curve_1w.beta_tail, n_omega=2048)
    lb30 = rdp.solve_lti_spectral_lower_bound(30, curve_1w.beta_tail, n_omega=2048)
    assert lb7["strict_rll_verified"] and lb30["strict_rll_verified"]
    ref7 = fr["e4_ablation_spectrum"]["w7_spectrum"]["lti_lb"]["dual_rmse_lb"]
    ref30 = fr["e4_ablation_spectrum"]["w30_spectrum"]["lti_lb"]["dual_rmse_lb"]
    assert abs(lb7["dual_rmse_lb"] - ref7) < 1e-6 and abs(lb30["dual_rmse_lb"] - ref30) < 1e-6
    print(
        f"  OK Strict RLL(W) spectral LB | W=7 RMSE>={lb7['dual_rmse_lb']:.2f} (M={lb7['n_adversaries']}) | "
        f"W=30 RMSE>={lb30['dual_rmse_lb']:.2f} (M={lb30['n_adversaries']}) | verified=True"
    )


def check_cpp_sparse_6m(cb: Dict[str, Any]) -> None:
    _banner(2, "Verifying C++17 6,036,849-state sparse (0,1,7) solver vs Python & integer certificate")
    exe = ARTIFACT_DIR / ("coupled_sparse_solver.exe" if sys.platform == "win32" else "coupled_sparse_solver")
    assert exe.exists(), f"Missing {exe}; run 'make' first."

    cv = rdp.cross_validate_coupled_sparse_cpp()
    assert cv["verified"]
    assert cv["test1_max_rel_dp_err"] <= 1e-11 and cv["test2_max_rel_dp_err"] <= 1e-11
    print(
        f"  OK Cross-validation vs Python | W=7 err={cv['test1_max_rel_dp_err']:.2e} | "
        f"W=90 6.04M err={cv['test2_max_rel_dp_err']:.2e} (lam err={cv['test2_lam_star_err']:.2e})"
    )

    sp_w = cb["phase1_breakthroughs"]["coupled_sparse017_6m"]["Static"]["winner"]
    curve_std = rdp.get_benchmark_curves()["Standard"]
    curve_13 = rdp.PrivacyCurveSpec("Standard_1over3", curve_std.rho_prefix / 3.0, curve_std.beta_tail / 3.0, curve_std.h_knot)
    with rdp.CoupledSparseCppWorker() as worker:
        res = worker.certify_point(
            90, sp_w["a1"], sp_w["a7"], sp_w["g30"], sp_w["g90"],
            sp_w["alpha_m1"][0], sp_w["alpha_m1"][1], sp_w["alpha_m1"][2], curve_13
        )
    ic = res["integer_cert"]
    assert res["n_states_total"] == 6036849 and res["n_states_reachable"] == 20041
    assert ic["violations"] == 0
    print(
        f"  OK Live 6.04M CERTIFY p/q={sp_w['p_nums']}/20 | reachable={res['n_states_reachable']:,}/{res['n_states_total']:,} | "
        f"time={res['runtime_total_s']:.2f}s | RSS={res['peak_rss_mb']:.1f} MB | viol=0"
    )


def check_cpp_crash_recovery() -> None:
    _banner(3, "Verifying C++17 streaming engine atomic CRC64-ECMA checkpoint, 91d warmup gate & crash replay")
    exe = ARTIFACT_DIR / ("rll_streaming_engine.exe" if sys.platform == "win32" else "rll_streaming_engine")
    assert exe.exists(), f"Missing {exe}; run 'make' first."

    for label, extra in [
        ("Default Equal-MSE PAVA", []),
        ("Custom W90-Matched PAVA", ["--pava-weights", "0.0000786,0.0000937,0.0000988"]),
    ]:
        out = subprocess.check_output(
            [str(exe), "--mode", "crash_self_test", "--threads", "8", *extra],
            cwd=str(ARTIFACT_DIR),
            text=True,
        ).strip()
        rec = json.loads(out.splitlines()[-1])
        assert rec["warmup_days"] == 91 and rec["warmup_gated"] is True
        assert rec["crc64_ecma_match"] is True and rec["bit_exact"] is True
        assert rec["idempotent_skipped_days"] == 3
        print(
            f"  OK {label:<24s} | warmup={rec['warmup_days']}d gated={rec['warmup_gated']} | "
            f"skipped_days={rec['idempotent_skipped_days']} | crc64_ecma={rec['crc64_ecma_match']} | bit_exact={rec['bit_exact']}"
        )


def check_paper_assets() -> None:
    _banner(4, "Regenerating paper tables and vector figures via paper_assets/build_paper_assets.py")
    t0 = time.perf_counter()
    subprocess.check_call([sys.executable, str(ARTIFACT_DIR / "paper_assets" / "build_paper_assets.py")], cwd=str(ARTIFACT_DIR))
    print(f"  OK Tables & standalone figures regenerated in {time.perf_counter()-t0:.2f}s")


def main() -> None:
    t_start = time.perf_counter()
    cb_path = ARTIFACT_DIR / "results" / "cert_bundle.json"
    cb = json.loads(cb_path.read_text(encoding="utf-8"))

    check_integer_certificates(cb)
    check_cpp_sparse_6m(cb)
    check_cpp_crash_recovery()
    check_paper_assets()

    print(f"\nALL QUICK VERIFICATION CHECKS PASSED in {time.perf_counter()-t_start:.2f}s.")


if __name__ == "__main__":
    main()
