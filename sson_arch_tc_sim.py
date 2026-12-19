"""
sson_arch_tc_sim.py
===================
Computer Architecture Evaluation Suite for IEEE Transactions on Computers (IEEE TC):
1. Embedded Standard TSPLIB Benchmarks: burma14 (GEO), ulysses16 (GEO), ulysses22 (GEO), berlin52 (EUC_2D).
2. Opto-Electronic Hybrid PPA Model (Power, Performance, Area) calibrated to Si3N4/TFLN/SOA/28nm-CMOS.
3. CPU Native Held-Karp / Beam-DP Empirical Benchmarking + NVIDIA A100/H100 Memory-Bound Roofline Model.
4. Generates Publication-Quality Figures & Auto-Summary Report (tc_sim_summary.txt).
"""

import math
import time
import tracemalloc
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


# ==============================================================================
# 1. Exact Verbatim TSPLIB95 Standard Benchmarks
# ==============================================================================
TSPLIB_INSTANCES = {
    "burma14": {
        "type": "GEO",
        "opt": 3323,
        "coords": [
            (16.47, 96.10), (16.47, 94.44), (20.09, 92.54), (22.39, 93.37),
            (25.23, 97.24), (22.00, 96.05), (20.47, 97.02), (17.20, 96.29),
            (16.30, 97.38), (14.05, 98.12), (16.53, 97.38), (21.52, 95.59),
            (19.41, 97.13), (20.09, 94.55),
        ],
    },
    "ulysses16": {
        "type": "GEO",
        "opt": 6859,
        "coords": [
            (38.24, 20.42), (39.57, 26.15), (40.56, 25.32), (36.26, 23.12),
            (33.48, 10.54), (37.56, 12.19), (38.42, 13.11), (37.52, 20.44),
            (41.23, 9.10), (41.17, 13.05), (36.08, -5.21), (38.47, 15.13),
            (38.15, 15.35), (37.51, 15.17), (35.49, 14.32), (39.36, 19.56),
        ],
    },
    "ulysses22": {
        "type": "GEO",
        "opt": 7013,
        "coords": [
            (38.24, 20.42), (39.57, 26.15), (40.56, 25.32), (36.26, 23.12),
            (33.48, 10.54), (37.56, 12.19), (38.42, 13.11), (37.52, 20.44),
            (41.23, 9.10), (41.17, 13.05), (36.08, -5.21), (38.47, 15.13),
            (38.15, 15.35), (37.51, 15.17), (35.49, 14.32), (39.36, 19.56),
            (38.09, 24.36), (36.09, 23.00), (40.44, 13.57), (40.33, 14.15),
            (40.37, 14.23), (37.57, 22.56),
        ],
    },
    "berlin52": {
        "type": "EUC_2D",
        "opt": 7542,
        "coords": [
            (565.0, 575.0), (25.0, 185.0), (345.0, 750.0), (945.0, 685.0),
            (845.0, 655.0), (880.0, 660.0), (25.0, 230.0), (525.0, 1000.0),
            (580.0, 1175.0), (650.0, 1130.0), (1605.0, 620.0), (1220.0, 580.0),
            (1465.0, 200.0), (1530.0, 5.0), (845.0, 680.0), (725.0, 370.0),
            (145.0, 665.0), (415.0, 635.0), (510.0, 875.0), (560.0, 365.0),
            (300.0, 465.0), (520.0, 585.0), (480.0, 415.0), (835.0, 625.0),
            (975.0, 580.0), (1215.0, 245.0), (1320.0, 315.0), (1250.0, 400.0),
            (660.0, 180.0), (410.0, 250.0), (420.0, 555.0), (575.0, 665.0),
            (1150.0, 1160.0), (700.0, 580.0), (685.0, 595.0), (685.0, 610.0),
            (770.0, 610.0), (795.0, 645.0), (720.0, 635.0), (760.0, 650.0),
            (475.0, 960.0), (95.0, 260.0), (875.0, 920.0), (700.0, 500.0),
            (555.0, 815.0), (830.0, 485.0), (1170.0, 65.0), (830.0, 610.0),
            (605.0, 625.0), (595.0, 360.0), (1340.0, 725.0), (1740.0, 245.0),
        ],
    },
}


def build_tsplib_matrix(name: str) -> np.ndarray:
    inst = TSPLIB_INSTANCES[name]
    coords = inst["coords"]
    N = len(coords)
    W = np.zeros((N, N), dtype=float)
    if inst["type"] == "GEO":
        PI = 3.141592
        RRR = 6378.388

        def to_rad(val):
            deg = int(val)  # truncates toward zero per TSPLIB95 spec
            minute = val - deg
            return PI * (deg + 5.0 * minute / 3.0) / 180.0

        lat = [to_rad(c[0]) for c in coords]
        lon = [to_rad(c[1]) for c in coords]
        for i in range(N):
            for j in range(i + 1, N):
                q1 = math.cos(lon[i] - lon[j])
                q2 = math.cos(lat[i] - lat[j])
                q3 = math.cos(lat[i] + lat[j])
                dij = int(RRR * math.acos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0)
                W[i, j] = W[j, i] = float(dij)
    elif inst["type"] == "EUC_2D":
        for i in range(N):
            for j in range(i + 1, N):
                dx = coords[i][0] - coords[j][0]
                dy = coords[i][1] - coords[j][1]
                dij = int(math.sqrt(dx * dx + dy * dy) + 0.5)
                W[i, j] = W[j, i] = float(dij)
    return W


# ==============================================================================
# 2. Architectural PPA (Power, Performance, Area) Model
# ==============================================================================
@dataclass
class ArchPPASpecs:
    W_wdm: int = 16
    T_frame_ns: float = 2.0
    # Photonic Areas (mm^2)
    area_delay_edge_mm2: float = 0.15       # Compact multimode Si3N4 spiral delay unit
    area_tfln_gate_mm2: float = 0.20        # TFLN MZM switch / mask gate
    area_owta_node_mm2: float = 0.85        # InP-on-Si SOA-MZI + AWG + PD receiver
    # Power (W)
    p_soa_node_w: float = 0.20              # Dual-arm SOA-MZI DC bias per OPN
    p_laser_total_w: float = 0.50           # Shared comb/pulsed laser wall-plug power
    p_delay_trim_edge_w: float = 0.0005     # Static phase trim per edge (0.5 mW)
    e_tfln_switch_pj: float = 0.45          # Dynamic TFLN modulation energy per transition
    p_cmos_ctrl_w: float = 0.08             # 28nm CMOS scheduler FSM + SRAM + TIA


def evaluate_sson_ppa(N: int, beam_width: Optional[int], ppa: ArchPPASpecs) -> Dict:
    n_edges = N * (N - 1)
    max_states_layer = max(math.comb(N - 1, k) for k in range(1, N))
    eff_states_layer = min(max_states_layer, beam_width) if beam_width else max_states_layer
    n_frames_slot_mapper = max(1, math.ceil(eff_states_layer / ppa.W_wdm))
    b_stages = max(1, math.ceil(math.log2(n_frames_slot_mapper + 1)))

    # Area breakdown (mm^2)
    a_delay = n_edges * ppa.area_delay_edge_mm2
    a_tfln = (n_edges + N * b_stages) * ppa.area_tfln_gate_mm2
    a_owta = N * ppa.area_owta_node_mm2
    # 28nm CMOS Predecessor SRAM:
    # - Peak single-layer register file: B_max * N * ceil(log2 N) bits (~0.003 mm^2 per KB)
    # - Full multi-layer backtracking table (reported for completeness):
    #   sum_{k=1}^{N-1} min(k * C(N-1, k), B) * ceil(log2 N) bits
    bits_per_pred = math.ceil(math.log2(max(N, 2)))
    sram_bits = eff_states_layer * N * bits_per_pred
    sram_kb = sram_bits / 8192.0
    full_pred_entries = sum(
        min(k * math.comb(N - 1, k), beam_width) if beam_width else k * math.comb(N - 1, k)
        for k in range(1, N)
    )
    sram_full_kb = (full_pred_entries * bits_per_pred) / 8192.0
    a_cmos = 0.5 + 0.003 * sram_kb
    total_area_mm2 = a_delay + a_tfln + a_owta + a_cmos

    # Latency (Performance)
    total_frames = sum(
        math.ceil((min(math.comb(N - 1, k), beam_width) if beam_width else math.comb(N - 1, k)) / ppa.W_wdm)
        for k in range(1, N)
    )
    latency_s = total_frames * (ppa.T_frame_ns * 1e-9)

    # Power breakdown (W)
    p_soa = N * ppa.p_soa_node_w
    p_trim = n_edges * ppa.p_delay_trim_edge_w
    # Average switching rate at 1/T_frame = 500 MHz across N active branches
    f_frame_hz = 1.0 / (ppa.T_frame_ns * 1e-9)
    p_tfln_dyn = (N * (N - 1 + b_stages)) * (ppa.e_tfln_switch_pj * 1e-12) * f_frame_hz
    p_cmos = ppa.p_cmos_ctrl_w + 0.0002 * sram_kb
    total_power_w = p_soa + ppa.p_laser_total_w + p_trim + p_tfln_dyn + p_cmos

    energy_j = total_power_w * latency_s
    edp_js = energy_j * latency_s
    return {
        "N": N,
        "area_mm2": total_area_mm2,
        "area_delay_mm2": a_delay,
        "area_tfln_mm2": a_tfln,
        "area_owta_mm2": a_owta,
        "area_cmos_mm2": a_cmos,
        "sram_kb": sram_kb,
        "sram_full_kb": sram_full_kb,
        "power_w": total_power_w,
        "p_soa_w": p_soa,
        "p_trim_w": p_trim,
        "p_tfln_w": p_tfln_dyn,
        "p_cmos_w": p_cmos,
        "latency_us": latency_s * 1e6,
        "energy_uj": energy_j * 1e6,
        "edp_js": edp_js,
        "total_frames": total_frames,
    }


# ==============================================================================
# 3. Electronic Baselines: Empirical CPU DP & GPU H100/A100 Roofline
# ==============================================================================
def cpu_held_karp_dp(W: np.ndarray, beam_width: Optional[int] = None) -> Dict:
    """
    Runs actual Held-Karp / Beam-DP on local CPU, measuring wall-clock latency,
    peak RAM allocation, and total state transitions.
    """
    N = W.shape[0]
    tracemalloc.start()
    t0 = time.perf_counter()

    dp: Dict[Tuple[int, int], float] = {}
    pred: Dict[Tuple[int, int], int] = {}
    transitions = 0

    for v in range(1, N):
        m = 1 << (v - 1)
        dp[(m, v)] = W[0, v]
        pred[(m, v)] = 0
        transitions += 1

    curr = dp
    for k in range(2, N):
        nxt_cands: Dict[Tuple[int, int], Tuple[float, int]] = {}
        for (mask, u), c_u in curr.items():
            for v in range(1, N):
                bit_v = 1 << (v - 1)
                if mask & bit_v:
                    continue
                nm = mask | bit_v
                cand_c = c_u + W[u, v]
                transitions += 1
                key = (nm, v)
                if key not in nxt_cands or cand_c < nxt_cands[key][0]:
                    nxt_cands[key] = (cand_c, u)

        nxt_layer = {}
        for key, (val, u_best) in nxt_cands.items():
            nxt_layer[key] = val
            pred[key] = u_best

        if beam_width is not None and len(nxt_layer) > beam_width:
            sorted_items = sorted(nxt_layer.items(), key=lambda x: x[1])
            curr = dict(sorted_items[:beam_width])
        else:
            curr = nxt_layer

    full_mask = (1 << (N - 1)) - 1
    best_cost = float("inf")
    last_u = -1
    for (mask, u), c_u in curr.items():
        if mask == full_mask:
            tot = c_u + W[u, 0]
            transitions += 1
            if tot < best_cost:
                best_cost = tot
                last_u = u

    # Reconstruct tour
    tour = [0, last_u]
    m, c = full_mask, last_u
    for _ in range(N - 2):
        pu = pred[(m, c)]
        tour.append(pu)
        m ^= (1 << (c - 1))
        c = pu
    tour.append(0)
    tour.reverse()

    wall_s = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "tour": tour,
        "cost": best_cost,
        "cpu_time_ms": wall_s * 1000.0,
        "peak_ram_mb": peak_bytes / (1024.0 * 1024.0),
        "transitions": transitions,
    }


def gpu_h100_roofline_estimate(N: int, beam_width: Optional[int]) -> Dict:
    """
    Analytical Memory-Bandwidth-Bound Roofline Model for NVIDIA H100 SXM5:
    - HBM3 Bandwidth = 3,350 GB/s, TDP = 700 W (active DP kernel ~350 W)
    - Each DP transition requires loading 8B (DP[S\\{v}, u] + W[u,v]) + irregular scatter latency
    - Also counts layer synchronization overhead (~2 us per CUDA kernel launch * N layers)
    """
    if beam_width is None:
        total_transitions = sum(
            math.comb(N - 1, k) * k * (k - 1) for k in range(2, N)
        ) + 2 * (N - 1)
    else:
        total_transitions = (N - 1) + sum(
            min(math.comb(N - 1, k - 1), beam_width) * (N - k) for k in range(2, N)
        ) + beam_width

    bytes_per_trans = 8.0
    # Effective HBM3 efficiency for irregular bitmask scatter-gather is ~35% of 3.35 TB/s
    eff_bw_bytes_s = 0.35 * 3350e9
    kernel_overhead_s = N * 2.0e-6
    h100_latency_s = kernel_overhead_s + (total_transitions * bytes_per_trans) / eff_bw_bytes_s
    h100_power_w = 350.0  # conservative active power under memory-bound kernel
    h100_energy_j = h100_power_w * h100_latency_s
    return {
        "transitions": total_transitions,
        "h100_latency_us": h100_latency_s * 1e6,
        "h100_energy_uj": h100_energy_j * 1e6,
        "h100_edp_js": h100_energy_j * h100_latency_s,
    }


# ==============================================================================
# 4. SSON Physical Solver + Lightweight 2-opt Co-Processor Refinement
# ==============================================================================
def run_sson_physical(
    W: np.ndarray,
    beam_width: Optional[int],
    sigma_eff_ps: float = 0.45,
    alpha_ps: float = 10.0,
    shots: int = 3,
    apply_2opt_refine: bool = False,
    seed: int = 42
) -> Dict:
    N = W.shape[0]
    rng = np.random.default_rng(seed)

    def single_pass():
        dp: Dict[Tuple[int, int], float] = {}
        pred: Dict[Tuple[int, int], int] = {}
        for v in range(1, N):
            dp[(1 << (v - 1), v)] = 50.0 + alpha_ps * W[0, v] + rng.normal(0.0, sigma_eff_ps)
            pred[(1 << (v - 1), v)] = 0

        curr = dp
        for k in range(2, N):
            cands: Dict[Tuple[int, int], Tuple[float, int]] = {}
            for (mask, u), t_u in curr.items():
                for v in range(1, N):
                    bv = 1 << (v - 1)
                    if mask & bv:
                        continue
                    nm = mask | bv
                    t_in = t_u + 50.0 + alpha_ps * W[u, v] + rng.normal(0.0, sigma_eff_ps)
                    key = (nm, v)
                    if key not in cands or t_in < cands[key][0]:
                        cands[key] = (t_in, u)

            nxt = {}
            for key, (tv, ub) in cands.items():
                nxt[key] = tv
                pred[key] = ub

            if beam_width is not None and len(nxt) > beam_width:
                curr = dict(sorted(nxt.items(), key=lambda x: x[1])[:beam_width])
            else:
                curr = nxt

        full_mask = (1 << (N - 1)) - 1
        best_t, last_u = float("inf"), -1
        for (mask, u), t_u in curr.items():
            if mask == full_mask:
                tot_t = t_u + 50.0 + alpha_ps * W[u, 0] + rng.normal(0.0, sigma_eff_ps)
                if tot_t < best_t:
                    best_t, last_u = tot_t, u

        tour = [0, last_u]
        m, c = full_mask, last_u
        for _ in range(N - 2):
            pu = pred[(m, c)]
            tour.append(pu)
            m ^= (1 << (c - 1))
            c = pu
        tour.append(0)
        tour.reverse()
        cost = sum(W[tour[i], tour[i + 1]] for i in range(N))
        return tour, cost

    best_tour, best_cost = None, float("inf")
    for _ in range(shots):
        t_cand, c_cand = single_pass()
        if c_cand < best_cost:
            best_tour, best_cost = t_cand, c_cand

    if apply_2opt_refine:
        improved = True
        while improved:
            improved = False
            for i in range(1, N - 1):
                for j in range(i + 1, N):
                    cand = best_tour[:i] + list(reversed(best_tour[i:j + 1])) + best_tour[j + 1:]
                    c_val = sum(W[cand[x], cand[x + 1]] for x in range(N))
                    if c_val < best_cost - 1e-9:
                        best_tour, best_cost = cand, c_val
                        improved = True

    return {"tour": best_tour, "cost": best_cost}


# ==============================================================================
# 5. Main Benchmark Suite for IEEE TC
# ==============================================================================
def main():
    ppa_specs = ArchPPASpecs()
    summary = ["=== IEEE TC Architecture & TSPLIB Simulation Summary ==="]

    # ------------------------------------------------------------------
    # Benchmark A: Standard TSPLIB Evaluation + CPU Baseline
    # ------------------------------------------------------------------
    print("Running Benchmark A: TSPLIB Standard Instances + CPU DP Comparison...")
    tsplib_results = []
    for name in ["burma14", "ulysses16", "ulysses22", "berlin52"]:
        W = build_tsplib_matrix(name)
        N = W.shape[0]
        bks = TSPLIB_INSTANCES[name]["opt"]

        if N <= 16:
            # Exact Mode
            cpu_res = cpu_held_karp_dp(W, beam_width=None)
            sson_res = run_sson_physical(W, beam_width=None, shots=3, apply_2opt_refine=False)
            sson_ppa = evaluate_sson_ppa(N, beam_width=None, ppa=ppa_specs)
            h100_res = gpu_h100_roofline_estimate(N, beam_width=None)
            mode = "Exact"
            sson_ref_cost = sson_res["cost"]
        else:
            # Beam-Bounded Mode (B=512) + Optional CMOS 2-opt Co-Refinement
            cpu_res = cpu_held_karp_dp(W, beam_width=512)
            sson_res = run_sson_physical(W, beam_width=512, shots=1, apply_2opt_refine=False)
            sson_ref = run_sson_physical(W, beam_width=512, shots=1, apply_2opt_refine=True)
            sson_ppa = evaluate_sson_ppa(N, beam_width=512, ppa=ppa_specs)
            h100_res = gpu_h100_roofline_estimate(N, beam_width=512)
            mode = "AWP (B=512)"
            sson_ref_cost = sson_ref["cost"]

        cpu_power_w = 65.0  # Typical desktop/server CPU active package power
        cpu_energy_uj = cpu_power_w * (cpu_res["cpu_time_ms"] * 1e-3) * 1e6
        cpu_edp = (cpu_energy_uj * 1e-6) * (cpu_res["cpu_time_ms"] * 1e-3)

        gap_sson = 100.0 * (sson_res["cost"] - bks) / bks
        gap_ref = 100.0 * (sson_ref_cost - bks) / bks
        speedup_cpu = (cpu_res["cpu_time_ms"] * 1000.0) / sson_ppa["latency_us"]
        edp_gain_cpu = cpu_edp / sson_ppa["edp_js"]
        edp_gain_h100 = h100_res["h100_edp_js"] / sson_ppa["edp_js"]

        row = {
            "name": name, "N": N, "mode": mode, "bks": bks,
            "sson_cost": sson_res["cost"], "gap_sson": gap_sson,
            "sson_ref_cost": sson_ref_cost, "gap_ref": gap_ref,
            "cpu_ms": cpu_res["cpu_time_ms"], "cpu_ram_mb": cpu_res["peak_ram_mb"],
            "sson_us": sson_ppa["latency_us"], "sson_power_w": sson_ppa["power_w"],
            "sson_area_mm2": sson_ppa["area_mm2"], "sson_energy_uj": sson_ppa["energy_uj"],
            "h100_us": h100_res["h100_latency_us"], "h100_energy_uj": h100_res["h100_energy_uj"],
            "speedup_cpu": speedup_cpu, "edp_gain_cpu": edp_gain_cpu, "edp_gain_h100": edp_gain_h100,
        }
        tsplib_results.append(row)
        summary.append(
            f"[TSPLIB {name:9s} | N={N:2d} | {mode:11s}] Opt={bks} | "
            f"SSON={sson_res['cost']:.0f} (Gap={gap_sson:.2f}%), SSON+2opt={sson_ref_cost:.0f} (Gap={gap_ref:.2f}%) | "
            f"CPU={cpu_res['cpu_time_ms']:.2f} ms ({cpu_res['peak_ram_mb']:.2f} MB) vs SSON={sson_ppa['latency_us']:.2f} us "
            f"(Speedup={speedup_cpu:.1f}x) | SSON Area={sson_ppa['area_mm2']:.1f} mm2, Power={sson_ppa['power_w']:.2f} W, "
            f"EDP Gain vs CPU={edp_gain_cpu:.2e}x, vs H100={edp_gain_h100:.2f}x"
        )

    # ------------------------------------------------------------------
    # Benchmark B: Exact Held-Karp Scaling N=8..18 (CPU vs H100 vs SSON)
    # ------------------------------------------------------------------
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
        c_edp = (65.0 * c_lat_s) * c_lat_s

        cpu_lat_us.append(c_res["cpu_time_ms"] * 1000.0)
        h100_lat_us.append(g_res["h100_latency_us"])
        sson_lat_us.append(s_ppa["latency_us"])

        cpu_edp_l.append(c_edp)
        h100_edp_l.append(g_res["h100_edp_js"])
        sson_edp_l.append(s_ppa["edp_js"])

    summary.append(
        f"[Scaling N=18 Exact] CPU={cpu_lat_us[-1]/1e3:.2f} ms, H100(Roofline)={h100_lat_us[-1]:.2f} us, "
        f"SSON={sson_lat_us[-1]:.2f} us | EDP: CPU={cpu_edp_l[-1]:.2e}, H100={h100_edp_l[-1]:.2e}, SSON={sson_edp_l[-1]:.2e} J.s"
    )

    # ------------------------------------------------------------------
    # Plot 1: PPA Breakdown Across Architecture Scales
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Plot 2: TSPLIB Standard Benchmark Optimality Gap
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Plot 3: Exact DP Scaling: CPU vs H100 Roofline vs SSON (Latency & EDP)
    # ------------------------------------------------------------------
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
    print("\nGenerated figures: tc_fig1_ppa_breakdown.png, tc_fig2_tsplib_accuracy.png, tc_fig3_speedup_edp.png")
    print("Saved summary: tc_sim_summary.txt")


if __name__ == "__main__":
    main()