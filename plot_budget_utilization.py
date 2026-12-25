#!/usr/bin/env python3
"""
Standalone generator for Figure `fig_budget_utilization.pdf`:
Compares exact finite-span budget utilization (h in [1, 365]) of Distinct S_dist(h),
Additive S_add(h), their independent sum S_dist(h) + S_add(h), and coupled
Shared-Adversary cost S_joint(h) against the shared contract curve rho_shared(h)
across Uniform (2*rho/3) and Curve-Aware 50/50 for both Order-1 and Best-d.
"""
from __future__ import annotations

import json
import sys
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARTIFACT_DIR = Path(__file__).resolve().parent
if str(ARTIFACT_DIR) not in sys.path:
    sys.path.insert(0, str(ARTIFACT_DIR))

import rll_dp_core as core  # noqa: E402

NAVY = "#1F4E79"
TEAL = "#0F766E"
TERRACOTTA = "#C2410C"
AMBER = "#B45309"
CHARCOAL = "#1E293B"
SLATE = "#475569"
GRID_COL = "#E2E8F0"
TIGHT_SHADE = "#CBD5E1"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.85,
    "font.size": 8.6,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
})


def dyadic_sqrt_integer_taps(d: int, q_den: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact dyadic integer taps and normalized FIR filter coefficients for (1 - z^-1)^(1/2) truncated to d."""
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


def build_bestd_coupled_automaton(C_clip: int = 50) -> Dict[str, Any]:
    """Build pruned 19,161-state joint automaton for W=(7,30,90) with Best-d=(1,4,6)."""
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
    for sid, (r, rp, _, p30, p90) in enumerate(states):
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
    return {"nS": n_s, "nxt": nxt, "cW": cW, "cAdd": c_add, "is_diag": is_diag}


def compute_extended_vtail(nxt: np.ndarray, ew_d: np.ndarray, max_steps: int = 120) -> np.ndarray:
    """Compute exact post-I tail drain fixpoint over shared actions {0, 3}."""
    vt = np.zeros(nxt.shape[1], dtype=np.float64)
    for it in range(1, max_steps + 1):
        vt_new = np.maximum(ew_d[0] + vt[nxt[0]], ew_d[3] + vt[nxt[3]])
        max_diff = float(np.max(np.abs(vt_new - vt)))
        vt = vt_new
        if max_diff == 0.0 and it >= 97:
            break
    return vt


def contiguous_spans(indices_1based: np.ndarray) -> List[Tuple[int, int]]:
    """Group sorted 1-based integers into closed [start, end] spans."""
    if len(indices_1based) == 0:
        return []
    spans: List[Tuple[int, int]] = []
    start = prev = int(indices_1based[0])
    for val in indices_1based[1:]:
        v = int(val)
        if v == prev + 1:
            prev = v
        else:
            spans.append((start, prev))
            start = prev = v
    spans.append((start, prev))
    return spans


def fmt_spans(spans: List[Tuple[int, int]]) -> str:
    parts = [f"{a}" if a == b else f"[{a},{b}]" for a, b in spans]
    return ", ".join(parts)


def eval_order1_profile(
    g90: Dict[str, Any], rec: Dict[str, Any], rho_curve: np.ndarray, h_grid: np.ndarray
) -> Dict[str, Any]:
    al_d = np.asarray(rec["alpha_dist_m1"], dtype=np.float64)
    al_a = float(rec["alpha_add_m1"])
    comp_d, _, comp_j = core.compute_distinct_additive_components(g90, (7, 30, 90), rec["gammas"], 50)
    w_d = np.tensordot(al_d, comp_d, axes=(0, 0))
    w_j = np.tensordot(np.concatenate([al_d, [al_a]]), comp_j, axes=(0, 0))
    vt_d = core.compute_tail_value(g90, w_d)
    hk = len(h_grid)
    S_dist = core.exact_finite_h_dp(g90["nxt"], g90["is_diag"], w_d, vt_d, h_max=hk)["opt"]
    S_joint = core.exact_finite_h_dp(g90["nxt"], g90["is_diag"], w_j, vt_d, h_max=hk)["opt"]
    S_add = h_grid * al_a * 2500.0
    return {
        "u_dist": 100.0 * S_dist / rho_curve,
        "u_add": 100.0 * S_add / rho_curve,
        "u_sum": 100.0 * (S_dist + S_add) / rho_curve,
        "u_joint": 100.0 * S_joint / rho_curve,
        "joint_rmse": float(rec["dist_metrics"]["rmse_m5_joint"]),
    }


def eval_bestd_profile(
    auto: Dict[str, Any], rec: Dict[str, Any], al_a: float, rho_curve: np.ndarray, h_grid: np.ndarray
) -> Dict[str, Any]:
    al_d = np.asarray(rec["alpha_dist_m1"], dtype=np.float64)
    nxt, cW, cAdd, is_diag = auto["nxt"], auto["cW"], auto["cAdd"], auto["is_diag"]
    w_d = al_d[0] * cW[0] + al_d[1] * cW[1] + al_d[2] * cW[2]
    w_j = w_d + float(al_a) * cAdd
    vt_d = compute_extended_vtail(nxt, w_d)
    hk = len(h_grid)
    S_dist = core.exact_finite_h_dp(nxt, is_diag, w_d, vt_d, h_max=hk)["opt"]
    S_joint = core.exact_finite_h_dp(nxt, is_diag, w_j, vt_d, h_max=hk)["opt"]
    S_add = h_grid * float(al_a) * 2500.0
    return {
        "u_dist": 100.0 * S_dist / rho_curve,
        "u_add": 100.0 * S_add / rho_curve,
        "u_sum": 100.0 * (S_dist + S_add) / rho_curve,
        "u_joint": 100.0 * S_joint / rho_curve,
        "joint_rmse": float(rec["rmse_m5_joint"]),
    }


def main() -> None:
    res = json.loads((ARTIFACT_DIR / "results" / "full_results.json").read_text(encoding="utf-8"))
    da = res["phase1_breakthroughs"]["distinct_additive_shared_adversary"]
    b4 = res["final_rev_extensions"]["bestd_r4_extensions"]["analytical"]

    std = core.get_benchmark_curves()["Standard"]
    hk = std.h_knot
    h_grid = np.arange(1, hk + 1, dtype=np.float64)

    rho_u = (2.0 / 3.0) * std.rho_prefix
    beta_add_ca = std.beta_tail / 3.0
    rho_ca = 0.5 * (std.rho_prefix + h_grid * beta_add_ca)

    g90 = core.build_rll_joint_graph(90)
    auto = build_bestd_coupled_automaton(C_clip=50)

    al_add_u = float(da["Static"]["C=50"]["fixed_additive"]["alpha_add_m1"])
    al_add_ca = float(da["CurveAware_50_50"]["C=50"]["fixed_additive"]["alpha_add_m1"])

    panels = [
        ("(a) Uniform ($2\\bar{\\rho}/3$): Order-1", eval_order1_profile(g90, da["Static"]["C=50"]["fixed_additive"], rho_u, h_grid)),
        ("(b) Uniform ($2\\bar{\\rho}/3$): Best-$d$", eval_bestd_profile(auto, b4["Uniform_SharedAdv_FixedAdd_BestD"], al_add_u, rho_u, h_grid)),
        ("(c) Curve-Aware 50/50: Order-1", eval_order1_profile(g90, da["CurveAware_50_50"]["C=50"]["fixed_additive"], rho_ca, h_grid)),
        ("(d) Curve-Aware 50/50: Best-$d$", eval_bestd_profile(auto, b4["CA50_SharedAdv_FixedAdd_BestD"], al_add_ca, rho_ca, h_grid)),
    ]

    for title, p in panels:
        assert float(np.max(p["u_joint"])) <= 100.01, f"Contract exceeded in {title}: {np.max(p['u_joint'])}"

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 5.45), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.14, "hspace": 0.25})
    xticks = [1, 7, 15, 30, 60, 90, 180, 365]

    for idx, (ax, (title, p)) in enumerate(zip(axes.flat, panels)):
        tight_idx = np.where(p["u_joint"] >= 99.0)[0] + 1
        spans = contiguous_spans(tight_idx)
        for a, b in spans:
            if a == b:
                ax.axvspan(max(1.0, a - 0.18), a + 0.18, color=TIGHT_SHADE, alpha=0.55, zorder=0)
            else:
                ax.axvspan(a, b, color=TIGHT_SHADE, alpha=0.55, zorder=0,
                           label=r"Binding span ($\geq 99\%$)" if (idx == 0 and a > 1) else None)

        ax.axhline(100.0, color=CHARCOAL, lw=1.05, ls=":", zorder=1,
                   label="100% Contract Limit" if idx == 0 else None)
        ax.plot(h_grid, p["u_sum"], color=TERRACOTTA, lw=1.6, ls="--", zorder=3,
                label=r"Indep. Sum $(S_{\mathrm{dist}}+S_{\mathrm{add}})/\bar{\rho}$" if idx == 0 else None)
        ax.plot(h_grid, p["u_joint"], color=NAVY, lw=2.0, zorder=4,
                label=r"Coupled $S_{\mathrm{joint}}/\bar{\rho}$" if idx == 0 else None)
        ax.plot(h_grid, p["u_dist"], color=TEAL, lw=1.55, zorder=3,
                label=r"Distinct $S_{\mathrm{dist}}/\bar{\rho}$" if idx == 0 else None)
        ax.plot(h_grid, p["u_add"], color=AMBER, lw=1.55, ls="-.", zorder=3,
                label=r"Additive $S_{\mathrm{add}}/\bar{\rho}$" if idx == 0 else None)
        ax.fill_between(h_grid, p["u_joint"], p["u_sum"], where=p["u_sum"] > p["u_joint"],
                        color=TERRACOTTA, alpha=0.14, zorder=2,
                        label="Coupling slack" if idx == 0 else None)

        ax.set_xscale("log")
        ax.set_xlim(1, 365)
        ax.set_ylim(0, 132)
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(x) for x in xticks])
        ax.grid(True, axis="y", color=GRID_COL, lw=0.75, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(f"{title}  (RMSE {p['joint_rmse']:.2f})", pad=6)

        slack_med_long = p["u_sum"][29:] - p["u_joint"][29:]
        s_lo, s_hi = float(np.min(slack_med_long)), float(np.max(slack_med_long))
        h1_pct = float(p["u_joint"][0])
        h30_add = float(p["u_add"][29])
        h365_add = float(p["u_add"][364])
        note = (
            f"Binding h: {fmt_spans(spans)}\n"
            f"h=1: {h1_pct:.1f}% | Add h=30..365: {h30_add:.0f}%-{h365_add:.0f}%\n"
            f"Slack (h>=30): {s_lo:.1f}-{s_hi:.1f} pp"
        )
        ax.text(
            0.03, 0.24 if idx == 1 else 0.24, note,
            transform=ax.transAxes, ha="left", va="center", fontsize=7.2, color=CHARCOAL,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8, alpha=0.95),
            zorder=5,
        )

    for ax in axes[1, :]:
        ax.set_xlabel("Replacement Span $h$ (Days, Log Scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Shared Contract Utilization (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
        ncol=3, frameon=False, fontsize=8.0, columnspacing=1.5, handlelength=2.2
    )
    fig.subplots_adjust(top=0.85, bottom=0.10, left=0.07, right=0.985)

    out_pdf = ARTIFACT_DIR / "paper_assets" / "fig_budget_utilization.pdf"
    out_png = ARTIFACT_DIR / "paper_assets" / "_previews" / "fig_budget_utilization.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")
    for title, p in panels:
        sp = contiguous_spans(np.where(p["u_joint"] >= 99.0)[0] + 1)
        sk = p["u_sum"][29:] - p["u_joint"][29:]
        print(f"  {title}: tight={fmt_spans(sp)}, h=1:{p['u_joint'][0]:.1f}%, add30..365:{p['u_add'][29]:.1f}%..{p['u_add'][364]:.1f}%, slack_ge30:{sk.min():.1f}..{sk.max():.1f}pp")


if __name__ == "__main__":
    main()
