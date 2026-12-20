"""
exp_sensitivity_reliability.py
==============================
Extended evaluation suite for IEEE Transactions on Computers (IEEE TC):
  1. Sensitivity sweeps: WDM channels W, Beam width B, pulse width tau_p, alpha, SOA tau_c.
  2. Large-N AWP scalability (N=52, 100, 200, 500) with synthetic EUC_2D instances.
  3. Monte Carlo reliability & error budget verification (10,000 trials per point)
     + 200-instance extreme jitter stress test (1-shot vs. 3-shot self-verification).
  4. Generates tc_fig4_sensitivity.png, tc_fig5_reliability_mc.png, and tc_sim_summary_ext.txt.
"""

import math
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from sson_core import (
    TSPLIB_INSTANCES,
    ArchPPASpecs,
    build_tsplib_matrix,
    cpu_held_karp_dp,
    evaluate_sson_ppa,
    gpu_h100_roofline_estimate,
    make_synthetic_euc2d,
    nn_plus_2opt_cost,
    run_sson_physical,
)


def run_sensitivity_and_scalability(summary: List[str]) -> Dict:
    summary.append("=== 1. WDM Channel (W) Sensitivity ===")
    W_vals = [4, 8, 16, 32, 64]
    u16_lat, u16_edp = [], []
    b52_lat, b52_edp = [], []
    for w in W_vals:
        specs = ArchPPASpecs(W_wdm=w)
        p16 = evaluate_sson_ppa(16, beam_width=None, ppa=specs)
        p52 = evaluate_sson_ppa(52, beam_width=512, ppa=specs)
        u16_lat.append(p16["latency_us"])
        u16_edp.append(p16["edp_js"])
        b52_lat.append(p52["latency_us"])
        b52_edp.append(p52["edp_js"])
        summary.append(
            f"  W={w:2d}: ulysses16 Lat={p16['latency_us']:.3f} us, EDP={p16['edp_js']:.2e} J.s | "
            f"berlin52(B=512) Lat={p52['latency_us']:.3f} us, EDP={p52['edp_js']:.2e} J.s"
        )

    summary.append("\n=== 2. Beam Width (B) Sensitivity ===")
    B_vals = [64, 128, 256, 512, 1024, 2048]
    W_u22 = build_tsplib_matrix("ulysses22")
    W_b52 = build_tsplib_matrix("berlin52")
    W_r100 = make_synthetic_euc2d(100, seed=2026)
    r100_ref = nn_plus_2opt_cost(W_r100)

    u22_gaps, u22_2opt_gaps, u22_lats = [], [], []
    b52_gaps, b52_2opt_gaps, b52_lats = [], [], []
    r100_2opt_gaps, r100_lats = [], []

    for b in B_vals:
        s_u22 = run_sson_physical(W_u22, beam_width=b, shots=1, apply_2opt_refine=False)
        s_u22_r = run_sson_physical(W_u22, beam_width=b, shots=1, apply_2opt_refine=True)
        p_u22 = evaluate_sson_ppa(22, beam_width=b, ppa=ArchPPASpecs())
        g_u22 = 100.0 * (s_u22["cost"] - TSPLIB_INSTANCES["ulysses22"]["opt"]) / TSPLIB_INSTANCES["ulysses22"]["opt"]
        g_u22_r = 100.0 * (s_u22_r["cost"] - TSPLIB_INSTANCES["ulysses22"]["opt"]) / TSPLIB_INSTANCES["ulysses22"]["opt"]
        u22_gaps.append(g_u22)
        u22_2opt_gaps.append(g_u22_r)
        u22_lats.append(p_u22["latency_us"])

        s_b52 = run_sson_physical(W_b52, beam_width=b, shots=1, apply_2opt_refine=False)
        s_b52_r = run_sson_physical(W_b52, beam_width=b, shots=1, apply_2opt_refine=True)
        p_b52 = evaluate_sson_ppa(52, beam_width=b, ppa=ArchPPASpecs())
        g_b52 = 100.0 * (s_b52["cost"] - TSPLIB_INSTANCES["berlin52"]["opt"]) / TSPLIB_INSTANCES["berlin52"]["opt"]
        g_b52_r = 100.0 * (s_b52_r["cost"] - TSPLIB_INSTANCES["berlin52"]["opt"]) / TSPLIB_INSTANCES["berlin52"]["opt"]
        b52_gaps.append(g_b52)
        b52_2opt_gaps.append(g_b52_r)
        b52_lats.append(p_b52["latency_us"])

        s_r100_r = run_sson_physical(W_r100, beam_width=b, shots=1, apply_2opt_refine=True)
        p_r100 = evaluate_sson_ppa(100, beam_width=b, ppa=ArchPPASpecs())
        g_r100_r = 100.0 * (s_r100_r["cost"] - r100_ref) / r100_ref
        r100_2opt_gaps.append(g_r100_r)
        r100_lats.append(p_r100["latency_us"])

        summary.append(
            f"  B={b:4d}: ulysses22={g_u22:5.2f}% (+2opt {g_u22_r:5.2f}%, {p_u22['latency_us']:.2f} us) | "
            f"berlin52={g_b52:5.2f}% (+2opt {g_b52_r:5.2f}%, {p_b52['latency_us']:.2f} us) | "
            f"rand100(+2opt vs NN+2opt)={g_r100_r:+5.2f}% ({p_r100['latency_us']:.2f} us)"
        )

    summary.append("\n=== 3. Physical Parameter Sensitivity (tau_p, alpha, tau_c) ===")
    for tau_p in [2.0, 4.0, 6.0, 8.0]:
        sir_db = 10.0 * math.log10(max(1.0, math.exp(4.0 * (6.0 / tau_p))))
        summary.append(f"  tau_p={tau_p:.1f} ps -> O-WTA Gate Margin/SIR proxy={sir_db:.2f} dB")
    for alpha in [5.0, 10.0, 15.0, 20.0]:
        p_swap_1 = 0.5 * math.erfc((alpha * 1.0) / (2.0 * math.sqrt(16) * 0.45))
        summary.append(f"  alpha={alpha:4.1f} ps/u -> P_swap(k=16, dw=1)={p_swap_1:.2e}")
    for tau_c in [20.0, 35.0, 50.0, 80.0]:
        res = math.exp(-2000.0 / tau_c)
        fmax_ghz = 1.0 / (5.0 * tau_c * 1e-3)
        summary.append(f"  tau_c={tau_c:4.1f} ps -> Residual(2ns)={res:.2e}, Max-Frame-Rate(5*tau_c)={fmax_ghz:.2f} GHz")

    summary.append("\n=== 4. Large-N AWP Scalability (B=512, W=16) ===")
    for N_big in [52, 100, 200, 500]:
        ppa_big = evaluate_sson_ppa(N_big, beam_width=512, ppa=ArchPPASpecs())
        h100_big = gpu_h100_roofline_estimate(N_big, beam_width=512)
        edp_gain = h100_big["h100_edp_js"] / ppa_big["edp_js"]
        summary.append(
            f"  N={N_big:3d}: SSON Lat={ppa_big['latency_us']:.2f} us, Area={ppa_big['area_mm2']:.1f} mm2, "
            f"Power={ppa_big['power_w']:.2f} W, SRAM_peak={ppa_big['sram_kb']:.1f} KB | "
            f"H100 Lat={h100_big['h100_latency_us']:.2f} us, EDP Gain vs H100={edp_gain:.2e}x"
        )

    return {
        "W_vals": W_vals, "u16_lat": u16_lat, "u16_edp": u16_edp, "b52_lat": b52_lat, "b52_edp": b52_edp,
        "B_vals": B_vals, "u22_gaps": u22_gaps, "u22_2opt_gaps": u22_2opt_gaps, "u22_lats": u22_lats,
        "b52_gaps": b52_gaps, "b52_2opt_gaps": b52_2opt_gaps, "b52_lats": b52_lats,
        "r100_2opt_gaps": r100_2opt_gaps, "r100_lats": r100_lats,
    }


def run_reliability_monte_carlo(summary: List[str]) -> Dict:
    summary.append("\n=== 5. Reliability & Error Budget Monte Carlo (10,000 trials) ===")
    rng = np.random.default_rng(202612)
    sigma_hop = 0.40
    sigma_th = 0.20
    sigma_eff = math.sqrt(sigma_hop ** 2 + sigma_th ** 2)
    alpha = 10.0
    n_trials = 10000

    k_vals = [2, 4, 8, 12, 16, 20]
    mc_results = {}
    for dw in [1.0, 2.0, 5.0]:
        sim_rates, bound_rates = [], []
        for k in k_vals:
            t1 = rng.normal(0.0, math.sqrt(k) * sigma_eff, size=n_trials)
            t2 = alpha * dw + rng.normal(0.0, math.sqrt(k) * sigma_eff, size=n_trials)
            p_sim = float(np.mean(t2 <= t1))
            p_bnd = 0.5 * math.erfc((alpha * dw) / (2.0 * math.sqrt(k) * sigma_eff))
            sim_rates.append(p_sim)
            bound_rates.append(p_bnd)
        mc_results[dw] = (sim_rates, bound_rates)
        summary.append(
            f"  dw={dw:.0f} (alpha*dw={alpha*dw:.0f} ps): k=16 P_sim={sim_rates[4]:.2e}, P_bound={bound_rates[4]:.2e}; "
            f"k=20 P_sim={sim_rates[5]:.2e}, P_bound={bound_rates[5]:.2e}"
        )

    sigma_stress_vals = [0.45, 1.0, 1.5, 2.0, 2.5]
    rec_1shot, rec_3shot = [], []
    n_inst = 200
    for sig in sigma_stress_vals:
        ok1, ok3 = 0, 0
        for idx in range(n_inst):
            W_rnd = rng.integers(10, 50, size=(8, 8)).astype(float)
            np.fill_diagonal(W_rnd, 0.0)
            exact_cost = cpu_held_karp_dp(W_rnd, beam_width=None, measure_ram=False)["cost"]
            r1 = run_sson_physical(W_rnd, beam_width=None, sigma_eff_ps=sig, shots=1, seed=1000 + idx)
            r3 = run_sson_physical(W_rnd, beam_width=None, sigma_eff_ps=sig, shots=3, seed=2000 + idx)
            if abs(r1["cost"] - exact_cost) < 1e-6:
                ok1 += 1
            if abs(r3["cost"] - exact_cost) < 1e-6:
                ok3 += 1
        p1 = 100.0 * ok1 / n_inst
        p3 = 100.0 * ok3 / n_inst
        rec_1shot.append(p1)
        rec_3shot.append(p3)
        summary.append(
            f"  Stress N=8 (200 instances) sigma_eff={sig:.2f} ps: 1-shot={p1:.1f}%, 3-shot={p3:.1f}%"
        )

    return {
        "k_vals": k_vals,
        "mc_results": mc_results,
        "sigma_stress_vals": sigma_stress_vals,
        "rec_1shot": rec_1shot,
        "rec_3shot": rec_3shot,
    }


def plot_figures(sens: Dict, mc: Dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=160)

    ax1.loglog(sens["W_vals"], sens["u16_lat"], "o-", color="#1f77b4", lw=2.0, label="ulysses16 (Exact) Latency")
    ax1.loglog(sens["W_vals"], sens["b52_lat"], "s--", color="#ff7f0e", lw=2.0, label="berlin52 (B=512) Latency")
    ax1.set_xlabel("WDM Channel Count $W$")
    ax1.set_ylabel("Execution Latency ($\\mu$s)")
    ax1.set_title("(a) WDM Parallelism Sensitivity")
    ax1.set_xticks(sens["W_vals"])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.grid(True, which="both", ls=":", alpha=0.6)
    ax1.legend(fontsize=8)

    ax2.semilogx(sens["B_vals"], sens["u22_gaps"], "o--", color="#1f77b4", label="ulysses22 (SSON raw)")
    ax2.semilogx(sens["B_vals"], sens["u22_2opt_gaps"], "o-", color="#1f77b4", lw=2.0, label="ulysses22 (+2-opt)")
    ax2.semilogx(sens["B_vals"], sens["b52_gaps"], "s--", color="#d62728", label="berlin52 (SSON raw)")
    ax2.semilogx(sens["B_vals"], sens["b52_2opt_gaps"], "s-", color="#d62728", lw=2.0, label="berlin52 (+2-opt)")
    ax2.set_xlabel("AWP Beam Width $B$")
    ax2.set_ylabel("Optimality Gap vs. BKS (%)")
    ax2.set_title("(b) Beam Width $B$ vs. Solution Quality")
    ax2.set_xticks(sens["B_vals"])
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.grid(True, which="both", ls=":", alpha=0.6)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("tc_fig4_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=160)

    k_vals = mc["k_vals"]
    sim1, bnd1 = mc["mc_results"][1.0]
    ax1.semilogy(k_vals, [max(x, 1e-6) for x in bnd1], "k--", lw=1.8, label=r"Analytical Bound ($\Delta w=1$)")
    ax1.semilogy(k_vals, [max(x, 1e-6) for x in sim1], "o-", color="#d62728", lw=1.8, label=r"Monte Carlo ($\Delta w=1$, $10^4$ trials)")
    ax1.set_xlabel("DP Layer Depth $k$ (Hops)")
    ax1.set_ylabel("Single-Competition Swap Prob. $P_{\\mathrm{swap}}$")
    ax1.set_title("(a) Sublinear Jitter Error Bound ($\\sigma_{\\mathrm{eff}}=0.45$ ps)")
    ax1.set_ylim(1e-6, 1e-1)
    ax1.grid(True, which="both", ls=":", alpha=0.6)
    ax1.legend(fontsize=8)

    ax2.plot(mc["sigma_stress_vals"], mc["rec_1shot"], "o--", color="#ff7f0e", lw=1.8, label="1-Shot SSON")
    ax2.plot(mc["sigma_stress_vals"], mc["rec_3shot"], "s-", color="#2ca02c", lw=2.0, label="3-Shot Self-Verified SSON")
    ax2.set_xlabel("Per-Hop Effective Jitter $\\sigma_{\\mathrm{eff}}$ (ps)")
    ax2.set_ylabel("Exact Tour Recovery Rate (%)")
    ax2.set_title("(b) Stress-Test Recovery ($N=8$, 200 Random Instances)")
    ax2.set_ylim(75, 102)
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("tc_fig5_reliability_mc.png", bbox_inches="tight")
    plt.close(fig)


def main():
    summary: List[str] = []
    sens = run_sensitivity_and_scalability(summary)
    mc = run_reliability_monte_carlo(summary)
    plot_figures(sens, mc)

    out = "\n".join(summary)
    with open("tc_sim_summary_ext.txt", "w", encoding="utf-8") as f:
        f.write(out + "\n")
    print(out)
    print("\nSaved tc_fig4_sensitivity.png, tc_fig5_reliability_mc.png, tc_sim_summary_ext.txt")


if __name__ == "__main__":
    main()
