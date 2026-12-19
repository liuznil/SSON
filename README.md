# SSON

Simulation and architecture evaluation code for the SSON opto-electronic
hybrid architecture.

The repository contains two evaluation suites:

- `sson_arch_tc_sim.py`: baseline CPU/SSON evaluation with TSPLIB benchmarks,
  PPA modeling, and an analytical H100 roofline comparison.
- `sson_arch_tc_v2.py`: vectorized CPU evaluation with optional real CUDA
  measurements on a Tesla V100, plus the H100 roofline comparison.

## Requirements

Python 3.10 or newer is recommended. Install the core dependencies with:

```bash
python -m pip install -r requirements.txt
```

For the optional CUDA path in `sson_arch_tc_v2.py`, install a CUDA-compatible
PyTorch build separately and run on a machine with a supported NVIDIA GPU.

## Usage

Run the baseline evaluation:

```bash
python sson_arch_tc_sim.py
```

Run the vectorized v2 evaluation:

```bash
python sson_arch_tc_v2.py
```

Each script runs its benchmark suite from the current working directory and
generates figures and a text summary report. The v2 script writes
CPU-only output with distinct filenames when CUDA is unavailable.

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

> Liu Zhao. (2026). *liuznil/SSON: Simulation and architecture evaluation
> code for the SSON opto-electronic hybrid architecture* (Version TC)
> [Computer software]. Zenodo.
> <https://doi.org/10.5281/zenodo.25414852>
