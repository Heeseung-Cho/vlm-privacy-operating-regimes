
"""
Aggregate results from multiple stochastic experiments (different seeds).
Computes mean and std across seeds for all metrics.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import sys

main_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(main_dir))

from helpers import load_pickle, save_pickle, load_results_csv


def aggregate_metrics(results_dir: Path, model_pattern: str) -> dict:
    """
    Aggregate metrics from multiple seed experiments.

    Args:
        results_dir: Base results directory (e.g., results/vispr_full)
        model_pattern: Pattern to match model folders (e.g., "qwen_seed")

    Returns:
        Dictionary with aggregated metrics (mean, std)
    """
    # Find all matching experiment folders
    # New format: qwen_seed0_20241224_153045
    exp_folders = sorted(results_dir.glob(f"{model_pattern}*"))

    if not exp_folders:
        print(f"No folders found matching pattern: {model_pattern}*")
        return None

    print(f"Found {len(exp_folders)} seed experiments:")
    for folder in exp_folders:
        print(f"  - {folder.name}")

    # Collect metrics from each experiment
    all_metrics = []
    all_confusion_matrices = []

    for exp_folder in exp_folders:
        metrics_file = exp_folder / "metrics.pickle"

        if metrics_file.exists():
            data = load_pickle(metrics_file)
            all_metrics.append(data["metrics"])
            all_confusion_matrices.append(data["confusion_matrix"])
            print(f"  Loaded: {exp_folder.name}")
        else:
            print(f"  Warning: No metrics.pickle in {exp_folder.name}")

    if not all_metrics:
        print("No metrics found!")
        return None

    # Aggregate metrics
    metric_names = all_metrics[0].keys()
    aggregated = {
        "mean": {},
        "std": {},
        "all_values": {},
        "n_seeds": len(all_metrics)
    }

    for metric in metric_names:
        values = [m[metric] for m in all_metrics]
        aggregated["mean"][metric] = np.mean(values)
        aggregated["std"][metric] = np.std(values)
        aggregated["all_values"][metric] = values

    # Aggregate confusion matrix
    cm_keys = ["tp", "tn", "fp", "fn"]
    aggregated["confusion_matrix"] = {
        "mean": {},
        "std": {}
    }
    for key in cm_keys:
        values = [cm[key] for cm in all_confusion_matrices]
        aggregated["confusion_matrix"]["mean"][key] = np.mean(values)
        aggregated["confusion_matrix"]["std"][key] = np.std(values)

    return aggregated


def aggregate_csv_results(results_dir: Path, model_pattern: str) -> pd.DataFrame:
    """
    Merge all CSV results from different seeds into one DataFrame.
    """
    import re

    exp_folders = sorted(results_dir.glob(f"{model_pattern}*"))
    all_dfs = []

    for exp_folder in exp_folders:
        csv_file = exp_folder / "results.csv"

        if csv_file.exists():
            df = pd.read_csv(csv_file)
            # Extract seed from folder name (e.g., qwen_seed0_20241224_153045 -> 0)
            match = re.search(r'_seed(\d+)_', exp_folder.name)
            seed = match.group(1) if match else "unknown"
            df["seed"] = seed
            df["experiment_folder"] = str(exp_folder)
            all_dfs.append(df)

    if all_dfs:
        return pd.concat(all_dfs, ignore_index=True)
    return None


def print_aggregated_results(aggregated: dict, title: str = "Aggregated Results"):
    """Pretty print aggregated results."""
    print(f"\n{'='*60}")
    print(f"{title:^60}")
    print(f"{'='*60}")
    print(f"Number of seeds: {aggregated['n_seeds']}")
    print(f"\n{'Metric':<25} {'Mean':>12} {'Std':>12}")
    print("-" * 50)

    for metric in aggregated["mean"]:
        mean_val = aggregated["mean"][metric]
        std_val = aggregated["std"][metric]
        print(f"{metric:<25} {mean_val:>12.4f} {std_val:>12.4f}")

    print(f"\n{'Confusion Matrix':^50}")
    print("-" * 50)
    for key in ["tp", "tn", "fp", "fn"]:
        mean_val = aggregated["confusion_matrix"]["mean"][key]
        std_val = aggregated["confusion_matrix"]["std"][key]
        print(f"{key.upper():<25} {mean_val:>12.1f} {std_val:>12.2f}")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Aggregate results from multiple seed experiments")
    parser.add_argument("--results_dir", type=Path, required=True,
                        help="Path to results directory (e.g., results/vispr_full)")
    parser.add_argument("--model_pattern", type=str, required=True,
                        help="Pattern to match model folders (e.g., 'qwen_seed')")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output file path for aggregated results")
    parser.add_argument("--merge_csv", action="store_true",
                        help="Also merge all CSV results into one file")

    args = parser.parse_args()

    # Aggregate metrics
    aggregated = aggregate_metrics(args.results_dir, args.model_pattern)

    if aggregated:
        print_aggregated_results(aggregated, f"Results: {args.model_pattern}")

        # Save aggregated results
        if args.output:
            save_pickle(aggregated, args.output)
            print(f"\nSaved aggregated results to: {args.output}")
        else:
            default_output = args.results_dir / f"{args.model_pattern}_aggregated.pickle"
            save_pickle(aggregated, default_output)
            print(f"\nSaved aggregated results to: {default_output}")

        # Optionally merge CSV files
        if args.merge_csv:
            merged_df = aggregate_csv_results(args.results_dir, args.model_pattern)
            if merged_df is not None:
                csv_output = args.results_dir / f"{args.model_pattern}_all_seeds.csv"
                merged_df.to_csv(csv_output, index=False)
                print(f"Saved merged CSV to: {csv_output}")
                print(f"Total samples across all seeds: {len(merged_df)}")


if __name__ == "__main__":
    main()
