"""Main execution pipeline for the modular ADADELTA project.

Run:
    pip install torch torchvision scikit-learn numpy matplotlib
    python main.py

Optional:
    python main.py --no-plots
"""

from __future__ import annotations

import argparse
import warnings
from typing import Dict

from experiments import (
    THEORY,
    experiment_ablation,
    experiment_builtin_comparison,
    experiment_main,
    experiment_sensitivity,
    track_effective_lr,
)
from plots import make_all_plots
from utils import default_config, set_seed


warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="ADADELTA research pipeline")
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip plot generation.",
    )
    return parser.parse_args()


def run_pipeline(config: Dict[str, object]) -> None:
    """Execute all experiments and optionally generate plots."""
    set_seed(int(config["seed"]))

    print(THEORY)
    results = experiment_main(config)
    ablation_results = experiment_ablation(config)
    comparison = experiment_builtin_comparison(config)
    experiment_sensitivity(config)
    step_sizes, _, weight_indices = track_effective_lr(config)

    print("\n" + "=" * 62)
    print("FINAL SUMMARY")
    print("=" * 62)
    print(f"\n{'Method':<15}  {'Final Test Error':>18}  {'Time (s)':>10}")
    print("-" * 50)

    for name, data in results.items():
        print(f"{name:<15}  {data['test_error'][-1]:>17.2f}%  {data['time_s'][0]:>9.1f}s")

    scratch_err = comparison["Scratch - paper (no lr)"]["error"][-1]
    built_in_key = "PyTorch lr=0.01"
    if built_in_key in comparison:
        builtin_err = comparison[built_in_key]["error"][-1]
        print(f"\nImplementation gap vs {built_in_key}: {abs(scratch_err - builtin_err):.3f}%")

    if bool(config["plot"]["enabled"]):
        print("\nGenerating plots ...")
        make_all_plots(
            results=results,
            ablation_results=ablation_results,
            comparison=comparison,
            step_sizes=step_sizes,
            weight_indices=weight_indices,
            output_path=str(config["plot"]["path"]),
        )
    else:
        print("\nPlot generation skipped by configuration.")

    print("\nAll done.")


if __name__ == "__main__":
    args = parse_args()
    cfg = default_config()
    if args.no_plots:
        cfg["plot"]["enabled"] = False
    run_pipeline(cfg)
