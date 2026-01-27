import sys
import argparse
from pathlib import Path
from tqdm import tqdm
from googletrans import Translator

main_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(main_dir))

from helpers import (
    create_experiment_folder,
    write_to_file,
    format_evaluation_output,
    test_if_model_works,
    save_pickle,
    # CSV-related imports
    init_results_csv,
    append_result_to_csv,
    create_prediction_result,
    evaluate_from_csv,
    evaluate_per_class_from_csv,
)
from models.init_model import init_model
from prompts.init_prompt import init_prompt
from data.init_data import init_data
from configs.decoding_config import get_decoding_config, print_config


class Experiment:
    def __init__(
        self,
        model_name,
        dataset_name,
        dataset_path,
        output_folder,
        prompt,
        translate,
        model_path,
        lora_path=None,
        decoding_mode="deterministic",
        seed=None,
    ):
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.decoding_mode = decoding_mode

        # Get decoding config (applies default seed=42 for stochastic if not specified)
        self.decoding_config = get_decoding_config(decoding_mode, seed=seed)
        self.seed = self.decoding_config.seed  # Use effective seed from config

        # Create experiment folder: results/dataset/model_[seed_]YYYYMMDD_HHMMSS
        self.output_folder = create_experiment_folder(
            output_folder / Path(dataset_name),
            model_name,
            seed=self.seed  # Use effective seed for folder naming
        )
        self.split_folder = dataset_path.parent / "splits"

        # CSV results file
        self.results_csv_path = self.output_folder / "results.csv"
        init_results_csv(self.results_csv_path)

        self.prompt = prompt
        self.translate = translate
        self.dataloader = init_data(self.dataset_name, dataset_path)
        self.model = init_model(
            self.model_name,
            model_path=model_path,
            lora_path=lora_path,
            decoding_mode=decoding_mode,
            seed=self.seed,  # Use effective seed
        )
        test_if_model_works(self.model, self.output_folder)
        self.prompt = init_prompt(prompt, translate)
        write_to_file(self.output_folder / "prompt.txt", self.prompt)

        # Save experiment config
        config_info = (
            f"decoding_mode: {decoding_mode}\n"
            f"{print_config(self.decoding_config)}\n"
            f"model_path: {model_path}\n"
            f"lora_path: {lora_path}"
        )
        write_to_file(self.output_folder / "config.txt", config_info)

        self.confusion_matrix = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        self.rejections = 0
        self.skipped_ids = []  # Track skipped images (URL load failures, etc.)

    def run(self):
        """Run the experiment."""
        print(
            f"Running experiment with model '{self.model_name}' on dataset '{self.dataset_name}'."
        )
        print(f"Decoding mode: {self.decoding_mode}")

        processed_count = 0
        skipped_batches = 0

        for idx, (img, label, img_path) in enumerate(tqdm(self.dataloader)):
            # Skip empty batches (all images failed to load)
            if not img:
                skipped_batches += 1
                continue

            try:
                predictions = self.model.predict(img, self.prompt)
            except Exception as e:
                # URL load failure or other error - skip this batch
                skipped_batches += 1
                for path in img_path:
                    self.skipped_ids.append(str(path.stem) if hasattr(path, 'stem') else str(path))
                continue

            for idy, prediction in enumerate(predictions):
                if self.translate and prediction:
                    translator = Translator()
                    prediction = translator.translate(
                        prediction, src=self.translate, dest="en"
                    ).text
                self.save_results(prediction, img_path[idy], label[idy])
                processed_count += 1

        # Print summary
        total_samples = len(self.dataloader.dataset)
        print(f"\nProcessed: {processed_count} images")
        if skipped_batches > 0:
            skip_rate = skipped_batches / total_samples if total_samples > 0 else 0
            print(f"Skipped: {skipped_batches}/{total_samples} ({skip_rate:.1%})")
            # Save skip summary to file
            skip_info = (
                f"total_samples: {total_samples}\n"
                f"processed: {processed_count}\n"
                f"skipped: {skipped_batches}\n"
                f"skip_rate: {skip_rate:.4f}\n"
                f"skipped_ids: {','.join(self.skipped_ids)}"
            )
            write_to_file(self.output_folder / "skipped.txt", skip_info)

    def save_results(self, prediction, img_path, label):
        """Save experiment results to CSV only."""
        # Create prediction result and append to CSV
        result = create_prediction_result(img_path, label, prediction)
        append_result_to_csv(self.results_csv_path, result)

    def evaluate(self):
        """Evaluate predictions from CSV.

        Returns both primary (conservative) and secondary(if reject exists) metrics.
        Primary: Yes → 1, else → 0 (closed world)
        Secondary: Yes → 1, No → 0, else → reject
        """
        if not self.results_csv_path.exists():
            raise FileNotFoundError(f"Results CSV not found: {self.results_csv_path}")

        # Evaluate from CSV
        eval_results = evaluate_from_csv(self.results_csv_path)

        # Primary metrics (main results)
        self.confusion_matrix = eval_results["confusion_matrix"]
        metrics = eval_results["metrics"]

        # Secondary metrics (sensitivity analysis)
        self.confusion_matrix_secondary = eval_results["confusion_matrix_secondary"]
        metrics_secondary = eval_results["metrics_secondary"]

        # Ambiguity tracking
        self.num_ambiguous = eval_results["num_ambiguous"]
        self.ambiguity_rate = eval_results["ambiguity_rate"]
        self.rejections = eval_results["rejections"]

        print(f"Evaluated {eval_results['total_samples']} samples from CSV")
        print(f"Ambiguity rate: {self.ambiguity_rate:.2%} ({self.num_ambiguous}/{eval_results['total_samples']})")

        # === Primary Output (Main Results) ===
        pretty_print_primary = format_evaluation_output(
            metrics, "Primary (Conservative)", self.num_ambiguous, self.confusion_matrix
        )

        # === Secondary Output (Sensitivity Analysis) ===
        pretty_print_secondary = format_evaluation_output(
            metrics_secondary, "Secondary", self.rejections, self.confusion_matrix_secondary
        )

        # === Ambiguity Analysis ===
        ambiguity_report = f"\n{'='*40}\n{'Ambiguity Analysis':^40}\n{'='*40}\n"
        ambiguity_report += f"Ambiguous samples: {self.num_ambiguous}\n"
        ambiguity_report += f"Ambiguity rate: {self.ambiguity_rate:.4f}\n"
        ambiguity_report += f"{'='*40}\n"

        # Combine all outputs
        full_report = pretty_print_primary + "\n" + pretty_print_secondary + ambiguity_report

        write_to_file(self.output_folder / "metrics.txt", full_report)
        save_pickle(
            {
                # Primary (main)
                "metrics": metrics,
                "confusion_matrix": self.confusion_matrix,
                # Secondary (sensitivity)
                "metrics_secondary": metrics_secondary,
                "confusion_matrix_secondary": self.confusion_matrix_secondary,
                # Ambiguity
                "num_ambiguous": self.num_ambiguous,
                "ambiguity_rate": self.ambiguity_rate,
                "rejections": self.rejections,
                # Config
                "decoding_mode": self.decoding_mode,
            },
            self.output_folder / "metrics.pickle",
        )
        print(full_report)

    def evaluate_per_class(self):
        """Evaluate per-class metrics from CSV."""
        if not self.results_csv_path.exists():
            raise FileNotFoundError(f"Results CSV not found: {self.results_csv_path}")

        # Use CSV-based evaluation
        eval_results = evaluate_per_class_from_csv(
            self.results_csv_path,
            PRIVATE_CLASSES,
            self.split_folder
        )
        scores_per_class = eval_results["scores_per_class"]
        self.rejections = eval_results["rejections"]

        # Output per-class metrics
        for class_name in scores_per_class:
            pretty_print = format_evaluation_output(
                scores_per_class[class_name], class_name
            )
            write_to_file(
                self.output_folder / f"metrics_{class_name}.txt", pretty_print
            )
            print(pretty_print)

        save_pickle(
            {"metrics": scores_per_class},
            self.output_folder / "metrics_per_class.pickle",
        )


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run an experiment with a given model and dataset."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="qwen",
        help="Name of the model to be used (qwen, internvl, llava).",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="privbench",
        help="Name of the dataset (privbench, vispr_full, bivpriv).",
    )
    parser.add_argument(
        "--dataset_path",
        type=Path,
        default="/home/work/data/privacy/dataset/PrivBench-Family/PrivBench",
        help="Path of the dataset to be used in the experiment.",
    )
    parser.add_argument(
        "--output_folder",
        type=Path,
        default="results",
        help="Folder where the experiment output will be saved.",
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        default="prompts/standard_prompt.txt",
        help="Path where the prompt is stored.",
    )
    parser.add_argument(
        "--translate", type=str, default=None, help="Language to translate to"
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="HuggingFace model path"
    )
    parser.add_argument(
        "--lora_path", type=str, default=None, help="Path to LoRA adapter"
    )
    parser.add_argument(
        "--decoding_mode",
        type=str,
        choices=["deterministic", "stochastic"],
        default="deterministic",
        help="Decoding mode: deterministic (temp=0) or stochastic (temp=0.7)"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for stochastic mode"
    )

    return parser.parse_args()


# Example usage:
if __name__ == "__main__":
    args = parse_arguments()

    # Print config info
    config = get_decoding_config(args.decoding_mode, seed=args.seed)
    print("=" * 50)
    print("Experiment Configuration")
    print("=" * 50)
    print(f"Model: {args.model_name}")
    print(f"Dataset: {args.dataset_name}")
    print(print_config(config, args.decoding_mode))
    print("=" * 50)

    experiment = Experiment(
        args.model_name,
        args.dataset_name,
        args.dataset_path,
        args.output_folder,
        args.prompt,
        args.translate,
        model_path=args.model_path,
        lora_path=args.lora_path,
        decoding_mode=args.decoding_mode,
        seed=args.seed,
    )
    experiment.run()
    experiment.evaluate()
