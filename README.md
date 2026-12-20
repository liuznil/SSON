# SSON

Simulation and architecture evaluation code for the SSON opto-electronic
hybrid architecture.

The repository is organized into a shared core module and modular figure/experiment scripts:

- `sson_core.py`: shared TSPLIB95 matrix builders, synthetic `EUC_2D` generator,
  hybrid optoelectronic PPA model, CPU Held-Karp/Beam-DP baseline, H100
  roofline model, and SSON physical-layer simulator.
- `fig_microarch.py`: generates the system microarchitecture diagram
  (`tc_fig0_microarch.pdf` and `tc_fig0_microarch.png`).
- `exp_baseline_ppa.py`: runs baseline CPU DP, PPA breakdown, and TSPLIB
  accuracy evaluations (`tc_fig1_ppa_breakdown.png`,
  `tc_fig2_tsplib_accuracy.png`, `tc_fig3_speedup_edp.png`,
  `tc_sim_summary.txt`).
- `exp_gpu_scaling.py`: runs vectorized NumPy CPU DP, optional real CUDA
  measurements on a Tesla V100 GPU, and H100 roofline exact DP scaling for
  $N=8\dots 20$ (`tc_fig3_speedup_edp_v2.png`, `tc_sim_summary_v2.txt`, or
  `*_cpu_only.*` when CUDA is unavailable).
- `exp_sensitivity_reliability.py`: runs parameter sensitivity sweeps ($W$,
  $B$, $\tau_p$, $\alpha$, $\tau_c$), large-$N$ ($N=52\dots 500$) AWP
  scalability, and 10,000-trial Monte Carlo reliability/stress tests
  (`tc_fig4_sensitivity.png`, `tc_fig5_reliability_mc.png`,
  `tc_sim_summary_ext.txt`).
- `run_all_experiments.py`: unified runner to execute the full suite.

## Requirements

Python 3.10 or newer is recommended. Install the core dependencies with:

```bash
python -m pip install -r requirements.txt
```

For the optional CUDA path in `exp_gpu_scaling.py`, install a CUDA-compatible
PyTorch build separately and run on a machine with a supported NVIDIA GPU.

## Usage

Run all figure and experiment scripts in sequence:

```bash
python run_all_experiments.py
```

Or run individual scripts as needed:

```bash
python fig_microarch.py
python exp_baseline_ppa.py
python exp_gpu_scaling.py
python exp_sensitivity_reliability.py
```

Each script runs from the repository root and writes its figures and summary
text report to the current working directory. `exp_gpu_scaling.py` writes
CPU-only output with distinct `*_cpu_only.*` filenames when CUDA is
unavailable so archival V100 measurements are preserved.

## Benchmarks and models

The suites include standard TSPLIB instances such as `burma14`, `ulysses16`,
`ulysses22`, and `berlin52`, together with:

- SSON physical simulation and 2-opt refinement;
- CPU exact/beam-DP baselines;
- power, performance, area, and energy-delay-product estimates;
- analytical H100 memory-bound roofline estimates.

The generated outputs are experiment artifacts and are not required to run the
code.

## Citation

If you use this code, please cite the Zenodo release:

> Liu Zhao. (2026). *liuznil/SSON: An Optoelectronic In-Transit Dynamic
> Programming Accelerator for the Traveling Salesperson Problem via
> First-Arrival Competition and Predecessor Recovery* (Version v2.0.0)
> [Computer software]. Zenodo.
> <https://doi.org/10.5281/zenodo.25437711>
