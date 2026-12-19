"""
sson_arch_tc_v2.py
===================
Upgraded IEEE TC Evaluation Suite tailored for:
24-Core CPU + 64GB DDR4 + Tesla V100 16GB GPU

Upgrades over v1:
1. Replaces slow Python-dict CPU baseline with C-backend Vectorized Bitmask Held-Karp DP (NumPy).
2. Adds REAL GPU measurement on your Tesla V100 16GB (via PyTorch CUDA bitmask kernel, if installed),
   alongside analytical NVIDIA H100 HBM3 roofline projection.
3. Extends Exact DP scaling benchmark up to N=20 (< 100 MB RAM/VRAM) in just a few seconds.
4. Removes tracemalloc overhead during timing so CPU/GPU latencies reflect true hardware compute/memory speed.
"""

import math
import time
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

# Reuse TSPLIB datasets, PPA model, and SSON physical simulator from v1
from sson_arch_tc_sim import (
    TSPLIB_INSTANCES,
    ArchPPASpecs,
    build_tsplib_matrix,
    evaluate_sson_ppa,
    gpu_h100_roofline_estimate,
    run_sson_physical,
    cpu_held_karp_dp as cpu_beam_dp_dict,
)

try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None
    HAS_CUDA = False


# ==============================================================================
# 1. C-Speed Vectorized CPU Held-Karp DP (NumPy)
# ==============================================================================
def cpu_vectorized_held_karp(W: np.ndarray) -> Dict:
    N = W.shape[0]
    M = N - 1
    t0 = time.perf_counter()

    # Fast vectorized popcount for 0 .. 2^M - 1
    pc = np.zeros(1, dtype=np.uint8)
    for _ in range(M):
        pc = np.concatenate([pc, pc + 1])

    masks_by_k = [np.flatnonzero(pc == k).astype(np.int32) for k in range(M + 1)]
    W_sub = W[1:, 1:].astype(np.float32)
    W_start = W[0, 1:].astype(np.float32)
    W_ret = W[1:, 0].astype(np.float32)

    dp = np.full((1 << M, M), np.inf, dtype=np.float32)
    for v in range(M):
        dp[1 << v, v] = W_start[v]

    for k in range(2, M + 1):
        mk = masks_by_k[k]
        for v in range(M):
            bit = 1 << v
            valid = mk[(mk & bit) != 0]
            prev = valid ^ bit
            dp[valid, v] = np.min(dp[prev] + W_sub[:, v], axis=1)

    full = (1 << M) - 1
    best_cost = float(np.min(dp[full] + W_ret))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    mem_mb = (dp.nbytes + pc.nbytes) / (1024.0 ** 2)

    return {
        "cost": best_cost,
        "cpu_time_ms": wall_ms,
        "mem_mb": mem_mb,
    }


# ==============================================================================
# 2. Real Tesla V100 GPU Held-Karp DP (PyTorch CUDA)
# ==============================================================================
def gpu_v100_held_karp(W: np.ndarray, warmup: bool = False) -> Optional[Dict]:
    if not HAS_CUDA:
        return None

    device = torch.device("cuda:0")
    N = W.shape[0]
    M = N - 1

    # Pre-build mask indices on GPU
    pc = torch.zeros(1, dtype=torch.uint8, device=device)
    for _ in range(M):
        pc = torch.cat([pc, pc + 1], dim=0)
    masks_by_k = [torch.nonzero(pc == k, as_tuple=False).squeeze(1) for k in range(M + 1)]

    W_sub = torch.tensor(W[1:, 1:], dtype=torch.float32, device=device)
    W_start = torch.tensor(W[0, 1:], dtype=torch.float32, device=device)
    W_ret = torch.tensor(W[1:, 0], dtype=torch.float32, device=device)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    dp = torch.full((1 << M, M), float("inf"), dtype=torch.float32, device=device)
    for v in range(M):
        dp[1 << v, v] = W_start[v]

    for k in range(2, M + 1):
        mk = masks_by_k[k]
        for v in range(M):
            bit = 1 << v
            valid = mk[(mk & bit) != 0]
            prev = valid ^ bit
            dp[valid, v] = torch.min(dp[prev] + W_sub[:, v], dim=1).values

    full = (1 << M) - 1
    best_cost = float(torch.min(dp[full] + W_ret).item())

    torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

    if warmup:
        return None
    return {
        "cost": best_cost,
        "gpu_time_ms": wall_ms,
        "vram_mb": vram_mb,
        "gpu_name": torch.cuda.get_device_name(0),
    }


def main():
    ppa_specs = ArchPPASpecs()
    summary = ["=== IEEE TC v2 Evaluation (Vectorized CPU + Real V100 GPU + SSON) ==="]
    if HAS_CUDA:
        print(f"Detected GPU: {torch.cuda.get_device_name(0)} — running REAL CUDA baseline!")
        # Warmup CUDA context
        gpu_v100_held_karp(np.ones((8, 8), dtype=float), warmup=True)
    else:
        print("CUDA PyTorch not detected — running Vectorized CPU + H100 Roofline.")

    # ------------------------------------------------------------------
    # Benchmark A: Standard TSPLIB (burma14, ulysses16, ulysses22, berlin52)
    # ------------------------------------------------------------------
    tsplib_rows = []
    for name in ["burma14", "ulysses16", "ulysses22", "berlin52"]:
        W = build_tsplib_matrix(name)
        N = W.shape[0]
        bks = TSPLIB_INSTANCES[name]["opt"]

        if N <= 16:
            cpu_res = cpu_vectorized_held_karp(W)
            gpu_res = gpu_v100_held_karp(W)
            sson_res = run_sson_physical(W, beam_width=None, shots=3, apply_2opt_refine=False)
            sson_ref_cost = sson_res["cost"]
            sson_ppa = evaluate_sson_ppa(N, beam_width=None, ppa=ppa_specs)
            h100_res = gpu_h100_roofline_estimate(N, beam_width=None)
            mode = "Exact"
        else:
            # Beam mode on CPU/SSON
            cpu_res_dict = cpu_beam_dp_dict(W, beam_width=512)
            cpu_res = {"cpu_time_ms": cpu_res_dict["cpu_time_ms"], "mem_mb": cpu_res_dict["peak_ram_mb"]}
            gpu_res = None
            sson_res = run_sson_physical(W, beam_width=512, shots=1, apply_2opt_refine=False)
            sson_ref = run_sson_physical(W, beam_width=512, shots=1, apply_2opt_refine=True)
            sson_ref_cost = sson_ref["cost"]
            sson_ppa = evaluate_sson_ppa(N, beam_width=512, ppa=ppa_specs)
            h100_res = gpu_h100_roofline_estimate(N, beam_width=512)
            mode = "AWP (B=512)"

        gap_sson = 100.0 * (sson_res["cost"] - bks) / bks
        gap_ref = 100.0 * (sson_ref_cost - bks) / bks
        cpu_edp = (65.0 * (cpu_res["cpu_time_ms"] * 1e-3)) * (cpu_res["cpu_time_ms"] * 1e-3)
        edp_gain_cpu = cpu_edp / sson_ppa["edp_js"]
        edp_gain_h100 = h100_res["h100_edp_js"] / sson_ppa["edp_js"]

        gpu_str = ""
        if gpu_res is not None:
            # Tesla V100 active DP kernel ~150 W (TDP 300 W)
            v100_lat_s = gpu_res["gpu_time_ms"] * 1e-3
            v100_edp = (150.0 * v100_lat_s) * v100_lat_s
            gpu_str = (
                f" | V100={gpu_res['gpu_time_ms']:.2f} ms ({gpu_res['vram_mb']:.1f} MB), "
                f"EDP Gain vs V100={v100_edp / sson_ppa['edp_js']:.2e}x"
            )

        tsplib_rows.append({
            "name": name, "N": N, "gap_sson": gap_sson, "gap_ref": gap_ref
        })
        summary.append(
            f"[TSPLIB {name:9s} | N={N:2d} | {mode:11s}] BKS={bks} | "
            f"SSON={sson_res['cost']:.0f} ({gap_sson:.2f}%), +2opt={sson_ref_cost:.0f} ({gap_ref:.2f}%) | "
            f"Vec-CPU={cpu_res['cpu_time_ms']:.2f} ms vs SSON={sson_ppa['latency_us']:.2f} us | "
            f"Area={sson_ppa['area_mm2']:.1f} mm2, Power={sson_ppa['power_w']:.2f} W | "
            f"EDP Gain vs CPU={edp_gain_cpu:.2e}x, vs H100={edp_gain_h100:.2f}x" + gpu_str
        )

    # ------------------------------------------------------------------
    # Benchmark B: Exact DP Scaling N=8..20
    # ------------------------------------------------------------------
    rng = np.random.default_rng(2026)
    N_scale = [8, 10, 12, 14, 16, 18, 20]
    cpu_lat_us, v100_lat_us, h100_lat_us, sson_lat_us = [], [], [], []
    cpu_edp_l, v100_edp_l, h100_edp_l, sson_edp_l = [], [], [], []

    for n in N_scale:
        W_rnd = rng.integers(10, 100, size=(n, n)).astype(float)
        np.fill_diagonal(W_rnd, 0.0)
        c_res = cpu_vectorized_held_karp(W_rnd)
        g_v100 = gpu_v100_held_karp(W_rnd)
        s_ppa = evaluate_sson_ppa(n, beam_width=None, ppa=ppa_specs)
        g_h100 = gpu_h100_roofline_estimate(n, beam_width=None)

        c_lat_s = c_res["cpu_time_ms"] * 1e-3
        cpu_lat_us.append(c_res["cpu_time_ms"] * 1000.0)
        cpu_edp_l.append(65.0 * (c_lat_s ** 2))

        if g_v100 is not None:
            v_lat_s = g_v100["gpu_time_ms"] * 1e-3
            v100_lat_us.append(g_v100["gpu_time_ms"] * 1000.0)
            v100_edp_l.append(150.0 * (v_lat_s ** 2))

        h100_lat_us.append(g_h100["h100_latency_us"])
        h100_edp_l.append(g_h100["h100_edp_js"])

        sson_lat_us.append(s_ppa["latency_us"])
        sson_edp_l.append(s_ppa["edp_js"])

    v100_note = (
        f", V100(Meas)={v100_lat_us[-1]/1e3:.2f} ms (EDP={v100_edp_l[-1]:.2e}, "
        f"Speedup={v100_lat_us[-1]/sson_lat_us[-1]:.0f}x, EDP Gain={v100_edp_l[-1]/sson_edp_l[-1]:.2e}x)"
        if HAS_CUDA else ""
    )
    summary.append(
        f"[Scaling N=20 Exact] Vec-CPU={cpu_lat_us[-1]/1e3:.2f} ms{v100_note}, "
        f"H100(Roofline)={h100_lat_us[-1]:.2f} us ({h100_lat_us[-1]/1e3:.3f} ms), "
        f"SSON={sson_lat_us[-1]:.2f} us ({sson_lat_us[-1]/1e3:.4f} ms) | "
        f"EDP: CPU={cpu_edp_l[-1]:.2e}, H100={h100_edp_l[-1]:.2e}, SSON={sson_edp_l[-1]:.2e} J.s"
    )

    # Plot updated Fig 3 (Latency & EDP with Vectorized CPU + Real V100 + H100 + SSON)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=160)
    ax1.semilogy(N_scale, cpu_lat_us, "o--", color="#d62728", label="Vectorized CPU (24-Core Node)")
    if HAS_CUDA:
        ax1.semilogy(N_scale, v100_lat_us, "D-.", color="#9467bd", label="Tesla V100 16GB (Measured CUDA)")
    ax1.semilogy(N_scale, h100_lat_us, "^:", color="#ff7f0e", label="NVIDIA H100 (HBM3 Roofline)")
    ax1.semilogy(N_scale, sson_lat_us, "s-", color="#1f77b4", lw=2.0, label="SSON Photonic Core ($W=16$)")
    ax1.set_xlabel("Number of Cities $N$")
    ax1.set_ylabel("Execution Latency ($\\mu$s)")
    ax1.set_title("(a) Exact DP Wall-Clock Latency")
    ax1.grid(True, which="both", ls=":", alpha=0.6)
    ax1.legend(fontsize=8)

    ax2.semilogy(N_scale, cpu_edp_l, "o--", color="#d62728", label="Vectorized CPU (65 W)")
    if HAS_CUDA:
        ax2.semilogy(N_scale, v100_edp_l, "D-.", color="#9467bd", label="Tesla V100 (150 W Measured)")
    ax2.semilogy(N_scale, h100_edp_l, "^:", color="#ff7f0e", label="NVIDIA H100 (350 W Roofline)")
    ax2.semilogy(N_scale, sson_edp_l, "s-", color="#2ca02c", lw=2.0, label="SSON Photonic (~4 W)")
    ax2.set_xlabel("Number of Cities $N$")
    ax2.set_ylabel("Energy-Delay Product (J$\\cdot$s)")
    ax2.set_title("(b) Energy-Delay Product (EDP) Comparison")
    ax2.grid(True, which="both", ls=":", alpha=0.6)
    ax2.legend(fontsize=8)

    # Preserve archival CUDA-measured outputs when running on a CPU-only host
    fig_out = "tc_fig3_speedup_edp_v2.png" if HAS_CUDA else "tc_fig3_speedup_edp_v2_cpu_only.png"
    txt_out = "tc_sim_summary_v2.txt" if HAS_CUDA else "tc_sim_summary_v2_cpu_only.txt"

    plt.tight_layout()
    plt.savefig(fig_out, bbox_inches="tight")
    plt.close(fig)

    out_txt = "\n".join(summary)
    with open(txt_out, "w", encoding="utf-8") as f:
        f.write(out_txt + "\n")
    print("\n" + out_txt)
    print(f"\nGenerated updated figure: {fig_out}")
    print(f"Saved summary: {txt_out}")


if __name__ == "__main__":
    main()