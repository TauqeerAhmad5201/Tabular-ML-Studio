from __future__ import annotations

import argparse

from .data import load_dataset
from .pipeline import train_and_evaluate, train_and_evaluate_many


def parse_args():
    parser = argparse.ArgumentParser(description="Train a tabular classification model.")
    parser.add_argument("--data-path", type=str, default=None, help="Path to CSV dataset")
    parser.add_argument(
        "--target-col",
        type=str,
        default="target",
        help="Target column in the dataset",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "logistic_regression", "knn", "decision_tree", "random_forest", "naive_bayes"],
        help="Model type",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation size")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Directory to store artifacts",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    dataset = load_dataset(args.data_path)
    if args.model == "all":
        results_df, saved_models, summary_path = train_and_evaluate_many(
            df=dataset,
            target_col=args.target_col,
            model_names=["logistic_regression", "knn", "decision_tree", "random_forest", "naive_bayes"],
            test_size=args.test_size,
            random_state=args.random_state,
            output_dir=args.output_dir,
        )

        print("Training complete")
        print(f"Comparison saved to: {summary_path}")
        print("Saved models:")
        for model_name, model_path in saved_models.items():
            print(f"  {model_name}: {model_path}")
        print("Results:")
        print(results_df.to_string(index=False))
    else:
        metrics, model_path, metrics_path = train_and_evaluate(
            df=dataset,
            target_col=args.target_col,
            model_name=args.model,
            test_size=args.test_size,
            random_state=args.random_state,
            output_dir=args.output_dir,
        )

        print("Training complete")
        print(f"Model saved to: {model_path}")
        print(f"Metrics saved to: {metrics_path}")
        print("Metrics:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
