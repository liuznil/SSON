"""
sson_core.py
============
Core shared models and benchmark utilities for the SSON optoelectronic
in-transit dynamic programming accelerator:
  - Verbatim TSPLIB95 benchmarks (burma14, ulysses16, ulysses22, berlin52)
  - Synthetic EUC_2D generator & Nearest-Neighbor + 2-opt baseline
  - Hybrid optoelectronic PPA model (Si3N4 / TFLN / SOA-MZI / 28nm CMOS)
  - Python-dict CPU Held-Karp / Beam-DP & NVIDIA H100 HBM3 roofline model
  - SSON physical-layer simulator (FATC + PIR + AWP + optional 2-opt)
"""

import math
import time
import tracemalloc
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


# ==============================================================================
# 1. Exact Verbatim TSPLIB95 Standard Benchmarks & Synthetic Generator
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

        def to_rad(val: float) -> float:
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


def make_synthetic_euc2d(N: int, seed: int = 1234) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 1500.0, size=(N, 2))
    diff = coords[:, None, :] - coords[None, :, :]
    W = np.rint(np.sqrt(np.sum(diff * diff, axis=-1))).astype(float)
    np.fill_diagonal(W, 0.0)
    return W


def nn_plus_2opt_cost(W: np.ndarray) -> float:
    N = W.shape[0]
    visited = [False] * N
    tour = [0]
    visited[0] = True
    for _ in range(N - 1):
        u = tour[-1]
        best_v = min((v for v in range(N) if not visited[v]), key=lambda v: W[u, v])
        tour.append(best_v)
        visited[best_v] = True
    tour.append(0)
    cost = sum(W[tour[i], tour[i + 1]] for i in range(N))

    improved = True
    while improved:
        improved = False
        for i in range(1, N - 1):
            for j in range(i + 1, N):
                cand = tour[:i] + list(reversed(tour[i : j + 1])) + tour[j + 1 :]
                c_val = sum(W[cand[x], cand[x + 1]] for x in range(N))
                if c_val < cost - 1e-9:
                    tour, cost = cand, c_val
                    improved = True
    return cost


# ==============================================================================
# 2. Architectural PPA (Power, Performance, Area) Model
# ==============================================================================
@dataclass
class ArchPPASpecs:
    W_wdm: int = 16
    T_frame_ns: float = 2.0
    area_delay_edge_mm2: float = 0.15       # Compact multimode Si3N4 spiral delay unit
    area_tfln_gate_mm2: float = 0.20        # TFLN MZM switch / mask gate
    area_owta_node_mm2: float = 0.85        # InP-on-Si SOA-MZI + AWG + PD receiver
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

    a_delay = n_edges * ppa.area_delay_edge_mm2
    a_tfln = (n_edges + N * b_stages) * ppa.area_tfln_gate_mm2
    a_owta = N * ppa.area_owta_node_mm2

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

    total_frames = sum(
        math.ceil((min(math.comb(N - 1, k), beam_width) if beam_width else math.comb(N - 1, k)) / ppa.W_wdm)
        for k in range(1, N)
    )
    latency_s = total_frames * (ppa.T_frame_ns * 1e-9)

    p_soa = N * ppa.p_soa_node_w
    p_trim = n_edges * ppa.p_delay_trim_edge_w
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
# 3. Electronic Baselines: Dictionary CPU DP & NVIDIA H100 Roofline
# ==============================================================================
def cpu_held_karp_dp(W: np.ndarray, beam_width: Optional[int] = None, measure_ram: bool = True) -> Dict:
    N = W.shape[0]
    if measure_ram:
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
    peak_mb = 0.0
    if measure_ram:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak_bytes / (1024.0 * 1024.0)

    return {
        "tour": tour,
        "cost": best_cost,
        "cpu_time_ms": wall_s * 1000.0,
        "peak_ram_mb": peak_mb,
        "transitions": transitions,
    }


def gpu_h100_roofline_estimate(N: int, beam_width: Optional[int]) -> Dict:
    if beam_width is None:
        total_transitions = sum(
            math.comb(N - 1, k) * k * (k - 1) for k in range(2, N)
        ) + 2 * (N - 1)
    else:
        total_transitions = (N - 1) + sum(
            min(math.comb(N - 1, k - 1), beam_width) * (N - k) for k in range(2, N)
        ) + beam_width

    bytes_per_trans = 8.0
    eff_bw_bytes_s = 0.35 * 3350e9
    kernel_overhead_s = N * 2.0e-6
    h100_latency_s = kernel_overhead_s + (total_transitions * bytes_per_trans) / eff_bw_bytes_s
    h100_power_w = 350.0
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
    seed: int = 42,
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
                    cand = best_tour[:i] + list(reversed(best_tour[i : j + 1])) + best_tour[j + 1 :]
                    c_val = sum(W[cand[x], cand[x + 1]] for x in range(N))
                    if c_val < best_cost - 1e-9:
                        best_tour, best_cost = cand, c_val
                        improved = True

    return {"tour": best_tour, "cost": best_cost}
