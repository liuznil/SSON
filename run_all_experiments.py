"""
run_all_experiments.py
======================
Unified runner for all SSON IEEE TC figure and evaluation scripts.
Usage:
    python run_all_experiments.py
    python run_all_experiments.py --skip-microarch
"""

import argparse
import subprocess
import sys


SCRIPTS = [
    ("fig_microarch.py", "Microarchitecture diagram (Fig. 1)"),
    ("exp_baseline_ppa.py", "Baseline CPU DP, PPA breakdown, TSPLIB accuracy"),
    ("exp_gpu_scaling.py", "Vectorized CPU + CUDA V100 + H100 roofline scaling"),
    ("exp_sensitivity_reliability.py", "Sensitivity, reliability Monte Carlo, large-N AWP"),
]


def main():
    parser = argparse.ArgumentParser(description="Run all SSON IEEE TC experiment scripts.")
    parser.add_argument("--skip-microarch", action="store_true", help="Skip regenerating Fig. 1 microarchitecture diagram.")
    args = parser.parse_args()

    for script, desc in SCRIPTS:
        if args.skip_microarch and script == "fig_microarch.py":
            continue
        print(f"\n{'=' * 60}\nRunning {script}: {desc}\n{'=' * 60}")
        ret = subprocess.run([sys.executable, script], check=False)
        if ret.returncode != 0:
            print(f"[ERROR] {script} exited with code {ret.returncode}")
            sys.exit(ret.returncode)

    print("\nAll selected experiment scripts completed successfully.")


if __name__ == "__main__":
    main()
