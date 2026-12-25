#!/usr/bin/env python3
"""
End-to-end 4-dataset 200-CRN evaluation for Cross-Family Coupled operating points
(Table 3: Uniform Fixed-Additive 127.04 & Curve-Aware 50/50 Fixed-Additive 142.93,
alongside Shared-Budget Indep. 138.74, Curve-Aware Indep. 148.91, and Uniform Fixed 1/3 173.37),
both Raw and + Full Non-Neg PAVA.
Saves results into results/full_results.json (portable artifact version).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import sys

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_e0_to_e6 as e06
import rll_dp_core as rdp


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
    res_json = THIS_DIR / "results" / "full_results.json"
    cert_json = THIS_DIR / "results" / "cert_bundle.json"
    res = json.loads(res_json.read_text(encoding="utf-8"))
    cb = json.loads(cert_json.read_text(encoding="utf-8"))

    da = res["phase1_breakthroughs"]["distinct_additive_shared_adversary"]
    ca_indep = res["phase1_breakthroughs"]["coupled_sparse017_6m"]["ca50_reviewer_neighborhood_check"]["order1_reviewer_point"]

    eq_fixed_third = cb["rows_full_precision"]["RLL-DP Coupled (Equal-MSE)"]
    sh_bdg_indep = da["Static"]["shared_budget_indep_adversary"]
    u_fixed_add = da["Static"]["C=50"]["fixed_additive"]
    ca_fixed_add = da["CurveAware_50_50"]["C=50"]["fixed_additive"]

    policies = {
        "Uniform_Fixed_OneThird": {
            "label": "Uniform Cross-Win Only (Fixed 1/3)",
            "p_nums": [11, 15, 17],
            "q_den": 20,
            "sigma_m5": eq_fixed_third["sigma_m5"],
            "analytical_joint": eq_fixed_third["rmse_m5_joint"],
        },
        "Uniform_SharedBdg_Indep": {
            "label": "Uniform Shared-Budget Indep.",
            "p_nums": sh_bdg_indep["p_nums"],
            "q_den": sh_bdg_indep["q_den"],
            "sigma_m5": sh_bdg_indep["sigma_m5"],
            "analytical_joint": sh_bdg_indep["rmse_m5_joint"],
        },
        "Uniform_SharedAdv_FixedAdd": {
            "label": "Uniform Shared-Adv. (Fixed-Additive)",
            "p_nums": u_fixed_add["p_nums"],
            "q_den": 20,
            "sigma_m5": u_fixed_add["dist_metrics"]["sigma_m5"],
            "analytical_joint": u_fixed_add["dist_metrics"]["rmse_m5_joint"],
        },
        "CA50_Indep": {
            "label": "Curve-Aware 50/50 Indep. Adversary",
            "p_nums": ca_indep["p_nums"],
            "q_den": ca_indep["q_den"],
            "sigma_m5": ca_indep["sigma_m5"],
            "analytical_joint": ca_indep["rmse_m5_joint"],
        },
        "CA50_SharedAdv_FixedAdd": {
            "label": "Curve-Aware 50/50 Shared-Adv. (Fixed-Additive)",
            "p_nums": ca_fixed_add["p_nums"],
            "q_den": 20,
            "sigma_m5": ca_fixed_add["dist_metrics"]["sigma_m5"],
            "analytical_joint": ca_fixed_add["dist_metrics"]["rmse_m5_joint"],
        },
    }

    bundles = e06.load_all_datasets()
    wins = (7, 30, 90)
    by_ds: Dict[str, Any] = {}

    for b_idx, b in enumerate(bundles):
        assert b.n_services == 5, f"Unexpected n_services={b.n_services}"
        d_m = rdp.compute_exact_distinct_from_pairs(b.pair_u, b.pair_item, b.pair_day, b.n_services, wins, e06.TOTAL_DAYS)
        y_ints = [d_m[W].astype(np.int64) for W in wins]
        true3 = np.stack([yi.astype(np.float64) for yi in y_ints], axis=0)
        ds_rec: Dict[str, Any] = {}

        for p_idx, (pk, spec) in enumerate(policies.items()):
            # Use common CRN seed per dataset so policy pairs share identical RNG draws per window
            rng = np.random.default_rng(20261208 + b_idx * 100)
            est_list, var_list = [], []
            qd = int(spec["q_den"])
            for iw, W in enumerate(wins):
                pn = int(spec["p_nums"][iw])
                gw = pn / float(qd)
                sig_u = float(spec["sigma_m5"][iw])
                var_s = (sig_u * sig_u) / max(1e-12, 1.0 - gw * gw)
                var_list.append(var_s)
                est_w = e06.run_rational_dg_trials(y_ints[iw], pn, qd, sig_u * qd, e06.N_CRN_A, rng)
                est_list.append(est_w)
            est3 = np.stack(est_list, axis=0)
            inv_w = (1.0 / var_list[0], 1.0 / var_list[1], 1.0 / var_list[2])
            raw_sum = summarize_3win(est3, true3)
            pava_est3 = e06.project_nested_monotonicity_pava(est3, inv_w, clip_nonneg=True)
            pava_sum = summarize_3win(pava_est3, true3)
            assert pava_sum["total_viol_pct"] == 0.0, f"Post-PAVA violation on {b.name} {pk}"
            ds_rec[f"{pk}_Raw"] = raw_sum
            ds_rec[f"{pk}_PAVA"] = pava_sum
        by_ds[b.name] = ds_rec
        print(
            f"[{b.name}] Raw: U_Fix13={ds_rec['Uniform_Fixed_OneThird_Raw']['joint_rmse']:.2f}, "
            f"U_ShBdg={ds_rec['Uniform_SharedBdg_Indep_Raw']['joint_rmse']:.2f}, "
            f"U_Coupled={ds_rec['Uniform_SharedAdv_FixedAdd_Raw']['joint_rmse']:.2f} | "
            f"PAVA: U_Coupled={ds_rec['Uniform_SharedAdv_FixedAdd_PAVA']['joint_rmse']:.2f} (bias={ds_rec['Uniform_SharedAdv_FixedAdd_PAVA']['joint_bias_rmse']:.1f}) | "
            f"CA_Ind={ds_rec['CA50_Indep_Raw']['joint_rmse']:.2f} -> CA_Coupled Raw={ds_rec['CA50_SharedAdv_FixedAdd_Raw']['joint_rmse']:.2f}, "
            f"PAVA={ds_rec['CA50_SharedAdv_FixedAdd_PAVA']['joint_rmse']:.2f} (bias={ds_rec['CA50_SharedAdv_FixedAdd_PAVA']['joint_bias_rmse']:.1f})"
        )

    means: Dict[str, Any] = {}
    for pk in policies:
        for reg in ("Raw", "PAVA"):
            rk = f"{pk}_{reg}"
            jm = [by_ds[b.name][rk]["joint_rmse"] for b in bundles]
            jb = [by_ds[b.name][rk]["joint_bias_rmse"] for b in bundles]
            w30 = [by_ds[b.name][rk]["by_W"]["30"]["total_rmse"] for b in bundles]
            w7 = [by_ds[b.name][rk]["by_W"]["7"]["total_rmse"] for b in bundles]
            w90 = [by_ds[b.name][rk]["by_W"]["90"]["total_rmse"] for b in bundles]
            means[rk] = {
                "mean_joint_rmse": float(np.mean(jm)),
                "mean_joint_bias_rmse": float(np.mean(jb)),
                "mean_w7_rmse": float(np.mean(w7)),
                "mean_w30_rmse": float(np.mean(w30)),
                "mean_w90_rmse": float(np.mean(w90)),
            }

    # Exact empirical MSE reduction comparisons
    def mse_red(new_rmse: float, ref_rmse: float) -> float:
        return (1.0 - (new_rmse / ref_rmse) ** 2) * 100.0

    comparisons = {
        "uniform_raw_vs_shared_budget_mse_red_pct": mse_red(
            means["Uniform_SharedAdv_FixedAdd_Raw"]["mean_joint_rmse"],
            means["Uniform_SharedBdg_Indep_Raw"]["mean_joint_rmse"],
        ),
        "uniform_raw_vs_fixed_onethird_mse_red_pct": mse_red(
            means["Uniform_SharedAdv_FixedAdd_Raw"]["mean_joint_rmse"],
            means["Uniform_Fixed_OneThird_Raw"]["mean_joint_rmse"],
        ),
        "uniform_pava_vs_shared_budget_pava_mse_red_pct": mse_red(
            means["Uniform_SharedAdv_FixedAdd_PAVA"]["mean_joint_rmse"],
            means["Uniform_SharedBdg_Indep_PAVA"]["mean_joint_rmse"],
        ),
        "uniform_pava_vs_fixed_onethird_pava_mse_red_pct": mse_red(
            means["Uniform_SharedAdv_FixedAdd_PAVA"]["mean_joint_rmse"],
            means["Uniform_Fixed_OneThird_PAVA"]["mean_joint_rmse"],
        ),
        "ca50_raw_vs_ca50_indep_mse_red_pct": mse_red(
            means["CA50_SharedAdv_FixedAdd_Raw"]["mean_joint_rmse"],
            means["CA50_Indep_Raw"]["mean_joint_rmse"],
        ),
        "ca50_pava_vs_ca50_indep_pava_mse_red_pct": mse_red(
            means["CA50_SharedAdv_FixedAdd_PAVA"]["mean_joint_rmse"],
            means["CA50_Indep_PAVA"]["mean_joint_rmse"],
        ),
    }

    payload = {
        "n_trials_crn": e06.N_CRN_A,
        "policies": policies,
        "by_dataset": by_ds,
        "four_dataset_mean": means,
        "comparisons": comparisons,
        "runtime_s": time.perf_counter() - t0,
    }

    obj = json.loads(res_json.read_text(encoding="utf-8"))
    obj.setdefault("final_rev_extensions", {})["cross_family_empirical_4ds"] = payload
    res_json.write_text(json.dumps(obj, indent=2), encoding="utf-8")

    print("\n=== 4-Dataset Mean Cross-Family Empirical Results ===")
    for rk, vals in means.items():
        print(f"  {rk:42s}: Joint={vals['mean_joint_rmse']:.2f} (|Bias|={vals['mean_joint_bias_rmse']:.1f}), W30={vals['mean_w30_rmse']:.2f}")
    print("Comparisons:", json.dumps(comparisons, indent=2))
    print(f"Done in {payload['runtime_s']:.2f}s.")


if __name__ == "__main__":
    main()
