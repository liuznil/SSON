"""
exp_baseline_ppa.py
===================
Baseline Evaluation Suite for IEEE Transactions on Computers (IEEE TC):
  1. TSPLIB95 benchmarks: burma14 (GEO), ulysses16 (GEO), ulysses22 (GEO), berlin52 (EUC_2D).
  2. Opto-Electronic Hybrid PPA Model (Si3N4 / TFLN / SOA-MZI / 28nm CMOS).
  3. Python-dict CPU Held-Karp / Beam-DP + NVIDIA H100 Roofline Model.
  4. Generates tc_fig1_ppa_breakdown.png, tc_fig2_tsplib_accuracy.png,
     tc_fig3_speedup_edp.png, and tc_sim_summary.txt.
"""

import matplotlib.pyplot as plt
import numpy as np

from sson_core import (
    TSPLIB_INSTANCES,
    ArchPPASpecs,
    build_tsplib_matrix,
    cpu_held_karp_dp,
    evaluate_sson_ppa,
    gpu_h100_roofline_estimate,
    run_sson_physical,
)


def main():
    ppa_specs = ArchPPASpecs()
    summary = ["=== IEEE TC Architecture & TSPLIB Simulation Summary ==="]

    print("Running Benchmark A: TSPLIB Standard Instances + CPU DP Comparison...")
    tsplib_results = []
    for name in ["burma14", "ulysses16", "ulysses22", "berlin52"]:
        W = build_tsplib_matrix(name)
        N = W.shape[0]
        bks = TSPLIB_INSTANCES[name]["opt"]

        if N <= 16:
            cpu_res = cpu_held_karp_dp(W, beam_width=None)
            sson_res = run_sson_physical(W, beam_width=None, shots=3, apply_2opt_refine=False)
            sson_ppa = evaluate_sson_ppa(N, beam_width=None, ppa=ppa_specs)
            h100_res = gpu_h100_roofline_estimate(N, beam_width=None)
            mode = "Exact"
            sson_ref_cost = sson_res["cost"]
        else:
            cpu_res = cpu_held_karp_dp(W, beam_width=512)
            sson_res = run_sson_physical(W, beam_width=512, shots=1, apply_2opt_refine=False)
            sson_ref = run_sson_physical(W, beam_width=512, shots=1, apply_2opt_refine=True)
            sson_ppa = evaluate_sson_ppa(N, beam_width=512, ppa=ppa_specs)
            h100_res = gpu_h100_roofline_estimate(N, beam_width=512)
            mode = "AWP (B=512)"
            sson_ref_cost = sson_ref["cost"]

        cpu_power_w = 65.0
        cpu_energy_uj = cpu_power_w * (cpu_res["cpu_time_ms"] * 1e-3) * 1e6
        cpu_edp = (cpu_energy_uj * 1e-6) * (cpu_res["cpu_time_ms"] * 1e-3)

        gap_sson = 100.0 * (sson_res["cost"] - bks) / bks
        gap_ref = 100.0 * (sson_ref_cost - bks) / bks
        speedup_cpu = (cpu_res["cpu_time_ms"] * 1000.0) / sson_ppa["latency_us"]
        edp_gain_cpu = cpu_edp / sson_ppa["edp_js"]
        edp_gain_h100 = h100_res["h100_edp_js"] / sson_ppa["edp_js"]

        tsplib_results.append({
            "name": name, "N": N, "mode": mode, "bks": bks,
            "sson_cost": sson_res["cost"], "gap_sson": gap_sson,
            "sson_ref_cost": sson_ref_cost, "gap_ref": gap_ref,
        })
        summary.append(
            f"[TSPLIB {name:9s} | N={N:2d} | {mode:11s}] Opt={bks} | "
            f"SSON={sson_res['cost']:.0f} (Gap={gap_sson:.2f}%), SSON+2opt={sson_ref_cost:.0f} (Gap={gap_ref:.2f}%) | "
            f"CPU={cpu_res['cpu_time_ms']:.2f} ms ({cpu_res['peak_ram_mb']:.2f} MB) vs SSON={sson_ppa['latency_us']:.2f} us "
            f"(Speedup={speedup_cpu:.1f}x) | SSON Area={sson_ppa['area_mm2']:.1f} mm2, Power={sson_ppa['power_w']:.2f} W, "
            f"EDP Gain vs CPU={edp_gain_cpu:.2e}x, vs H100={edp_gain_h100:.2f}x"
        )

    print("Running Benchmark B: Exact DP Scaling (N=8..18)...")
    rng = np.random.default_rng(2026)
    N_scale = [8, 10, 12, 14, 16, 18]
    cpu_lat_us, h100_lat_us, sson_lat_us = [], [], []
    cpu_edp_l, h100_edp_l, sson_edp_l = [], [], []

    for n in N_scale:
        W_rnd = rng.integers(10, 100, size=(n, n)).astype(float)
        np.fill_diagonal(W_rnd, 0.0)
        c_res = cpu_held_karp_dp(W_rnd, beam_width=None)
        s_ppa = evaluate_sson_ppa(n, beam_width=None, ppa=ppa_specs)
        g_res = gpu_h100_roofline_estimate(n, beam_width=None)

        c_lat_s = c_res["cpu_time_ms"] * 1e-3
        cpu_lat_us.append(c_res["cpu_time_ms"] * 1000.0)
        h100_lat_us.append(g_res["h100_latency_us"])
        sson_lat_us.append(s_ppa["latency_us"])
        cpu_edp_l.append((65.0 * c_lat_s) * c_lat_s)
        h100_edp_l.append(g_res["h100_edp_js"])
        sson_edp_l.append(s_ppa["edp_js"])

    summary.append(
        f"[Scaling N=18 Exact] CPU={cpu_lat_us[-1]/1e3:.2f} ms, H100(Roofline)={h100_lat_us[-1]:.2f} us, "
        f"SSON={sson_lat_us[-1]:.2f} us | EDP: CPU={cpu_edp_l[-1]:.2e}, H100={h100_edp_l[-1]:.2e}, SSON={sson_edp_l[-1]:.2e} J.s"
    )

    # Fig 1: PPA Breakdown
    N_ppa = [8, 14, 16, 22, 32, 52]
    ppa_list = [
        evaluate_sson_ppa(n, beam_width=(None if n <= 16 else 512), ppa=ppa_specs)
        for n in N_ppa
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=160)
    x = np.arange(len(N_ppa))
    a_del = [p["area_delay_mm2"] for p in ppa_list]
    a_tfln = [p["area_tfln_mm2"] for p in ppa_list]
    a_owta = [p["area_owta_mm2"] for p in ppa_list]
    a_cmos = [p["area_cmos_mm2"] for p in ppa_list]

    ax1.bar(x, a_del, label="$\\mathrm{Si_3N_4}$ Delay Matrix", color="#1f77b4")
    ax1.bar(x, a_tfln, bottom=a_del, label="TFLN Switches/Masks", color="#ff7f0e")
    b2 = np.array(a_del) + np.array(a_tfln)
    ax1.bar(x, a_owta, bottom=b2, label="SOA-MZI O-WTA Nodes", color="#2ca02c")
    b3 = b2 + np.array(a_owta)
    ax1.bar(x, a_cmos, bottom=b3, label="28nm CMOS SRAM/Ctrl", color="#9467bd")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"N={n}" for n in N_ppa])
    ax1.set_ylabel("Silicon/Photonic Footprint ($\\mathrm{mm^2}$)")
    ax1.set_title("(a) Hybrid Chiplet Area Breakdown")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", ls=":", alpha=0.6)

    p_soa = [p["p_soa_w"] for p in ppa_list]
    p_las = [ppa_specs.p_laser_total_w for _ in ppa_list]
    p_tr = [p["p_trim_w"] + p["p_tfln_w"] for p in ppa_list]
    p_cm = [p["p_cmos_w"] for p in ppa_list]

    ax2.bar(x, p_soa, label="SOA-MZI Bias", color="#2ca02c")
    ax2.bar(x, p_las, bottom=p_soa, label="Comb Laser WPE", color="#d62728")
    pb2 = np.array(p_soa) + np.array(p_las)
    ax2.bar(x, p_tr, bottom=pb2, label="TFLN Dyn. + Trim", color="#ff7f0e")
    pb3 = pb2 + np.array(p_tr)
    ax2.bar(x, p_cm, bottom=pb3, label="CMOS SRAM/Ctrl", color="#9467bd")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"N={n}" for n in N_ppa])
    ax2.set_ylabel("Total Power Dissipation (W)")
    ax2.set_title("(b) System Power Breakdown")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", ls=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig("tc_fig1_ppa_breakdown.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: TSPLIB Accuracy
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    names = [f"{r['name']}\n(N={r['N']})" for r in tsplib_results]
    gaps_raw = [r["gap_sson"] for r in tsplib_results]
    gaps_ref = [r["gap_ref"] for r in tsplib_results]
    x_t = np.arange(len(names))
    w = 0.34
    bars_raw = ax.bar(x_t - w / 2, gaps_raw, width=w, label="SSON Photonic Core Only", color="#1f77b4")
    bars_ref = ax.bar(x_t + w / 2, gaps_ref, width=w, label="SSON + Lightweight CMOS 2-opt", color="#2ca02c")
    for bars in (bars_raw, bars_ref):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.35,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1f2937",
            )
    ax.set_ylim(0, max(max(gaps_raw), max(gaps_ref)) + 2.6)
    ax.set_xticks(x_t)
    ax.set_xticklabels(names)
    ax.set_ylabel("Optimality Gap vs. TSPLIB BKS (%)")
    ax.set_title("Standard TSPLIB Benchmark Accuracy (GEO & EUC_2D)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", ls=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig("tc_fig2_tsplib_accuracy.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3 (v1): CPU vs H100 vs SSON
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    ax1.semilogy(N_scale, cpu_lat_us, "o--", color="#d62728", label="CPU Held-Karp DP (Measured)")
    ax1.semilogy(N_scale, h100_lat_us, "^-.", color="#ff7f0e", label="NVIDIA H100 (HBM3 Roofline)")
    ax1.semilogy(N_scale, sson_lat_us, "s-", color="#1f77b4", lw=2.0, label="SSON Photonic Core ($W=16$)")
    ax1.set_xlabel("Number of Cities $N$")
    ax1.set_ylabel("Execution Latency ($\\mu$s)")
    ax1.set_title("(a) Exact DP Wall-Clock Latency")
    ax1.grid(True, which="both", ls=":", alpha=0.6)
    ax1.legend(fontsize=8)

    ax2.semilogy(N_scale, cpu_edp_l, "o--", color="#d62728", label="CPU (65 W)")
    ax2.semilogy(N_scale, h100_edp_l, "^-.", color="#ff7f0e", label="NVIDIA H100 (350 W Roofline)")
    ax2.semilogy(N_scale, sson_edp_l, "s-", color="#2ca02c", lw=2.0, label="SSON Photonic (~4 W)")
    ax2.set_xlabel("Number of Cities $N$")
    ax2.set_ylabel("Energy-Delay Product (J$\\cdot$s)")
    ax2.set_title("(b) Energy-Delay Product (EDP) Comparison")
    ax2.grid(True, which="both", ls=":", alpha=0.6)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("tc_fig3_speedup_edp.png", bbox_inches="tight")
    plt.close(fig)

    out_txt = "\n".join(summary)
    with open("tc_sim_summary.txt", "w", encoding="utf-8") as f:
        f.write(out_txt + "\n")
    print("\n" + out_txt)
    print("\nSaved tc_fig1_ppa_breakdown.png, tc_fig2_tsplib_accuracy.png, tc_fig3_speedup_edp.png, tc_sim_summary.txt")


if __name__ == "__main__":
    main()
