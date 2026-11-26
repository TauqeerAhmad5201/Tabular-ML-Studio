from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.model_selection import train_test_split

from .data import load_dataset
from .pipeline import train_and_evaluate_many
from .visualize import build_comparison_graph_suite


DEFAULT_MODELS = [
    "logistic_regression",
    "knn",
    "decision_tree",
    "random_forest",
    "naive_bayes",
]


def _baseline_accuracy(y, test_size: float, random_state: int) -> float:
    _, y_test = train_test_split(
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return float(y_test.value_counts().max() / len(y_test))


def _run_domain(
    name: str,
    data_path: str,
    target_col: str,
    output_dir: Path,
    test_size: float,
    random_state: int,
) -> dict:
    df = load_dataset(data_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' was not found in {data_path}.")

    domain_output_dir = output_dir / name
    results_df, saved_models, summary_path = train_and_evaluate_many(
        df=df,
        target_col=target_col,
        model_names=DEFAULT_MODELS,
        test_size=test_size,
        random_state=random_state,
        output_dir=str(domain_output_dir),
    )

    graph_paths = build_comparison_graph_suite(summary_path, str(domain_output_dir))
    best = results_df.iloc[0].to_dict()
    baseline = _baseline_accuracy(df[target_col], test_size=test_size, random_state=random_state)

    return {
        "name": name,
        "data_path": data_path,
        "target_col": target_col,
        "best": best,
        "baseline": baseline,
        "summary_path": summary_path,
        "plot_path": graph_paths["grouped"],
        "graph_paths": graph_paths,
        "saved_models": saved_models,
    }


def _build_markdown(results: list[dict]) -> str:
    lines = ["# Domain Results Summary", ""]

    for result in results:
        best = result["best"]
        lift = float(best["accuracy"] - result["baseline"])
        title = result["name"].replace("_", " ").title()

        lines.extend(
            [
                f"## {title}",
                f"- Dataset: {result['data_path']}",
                f"- Target column: {result['target_col']}",
                f"- Best model by F1: {best['model']}",
                f"- Accuracy: {float(best['accuracy']):.4f}",
                f"- Precision: {float(best['precision']):.4f}",
                f"- Recall: {float(best['recall']):.4f}",
                f"- F1: {float(best['f1']):.4f}",
                f"- ROC-AUC: {float(best['roc_auc']):.4f}",
                f"- Baseline accuracy: {result['baseline']:.4f}",
                f"- Lift over baseline: {lift:+.4f}",
                f"- Comparison table: {result['summary_path']}",
                f"- Grouped comparison chart: {result['graph_paths']['grouped']}",
                f"- F1 ranking chart: {result['graph_paths']['ranking_f1']}",
                f"- Metric heatmap chart: {result['graph_paths']['heatmap']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Presentation Notes",
            "- Heart disease results are usually stronger due to clearer separation in this dataset.",
            "- Diabetes results are typically moderate and may improve with feature engineering and tuning.",
            "- Mention that this uses a single train/test split; cross-validation is a recommended next step.",
            "",
        ]
    )

    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run heart + diabetes training, charts, and one combined report in a single command."
    )
    parser.add_argument("--heart-path", type=str, default="data/heart.csv", help="Path to heart disease CSV")
    parser.add_argument(
        "--heart-target", type=str, default="target", help="Target column name for heart disease CSV"
    )
    parser.add_argument(
        "--diabetes-path", type=str, default="data/diabetes.csv", help="Path to diabetes CSV"
    )
    parser.add_argument(
        "--diabetes-target", type=str, default="Outcome", help="Target column name for diabetes CSV"
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation size")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="artifacts", help="Artifacts directory")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    heart_result = _run_domain(
        name="heart",
        data_path=args.heart_path,
        target_col=args.heart_target,
        output_dir=output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    diabetes_result = _run_domain(
        name="diabetes",
        data_path=args.diabetes_path,
        target_col=args.diabetes_target,
        output_dir=output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    report_path = output_dir / "domain_summary.md"
    report_path.write_text(_build_markdown([heart_result, diabetes_result]), encoding="utf-8")

    print("Domain workflow complete")
    print(f"Heart table: {heart_result['summary_path']}")
    print(f"Heart grouped chart: {heart_result['graph_paths']['grouped']}")
    print(f"Heart ranking chart: {heart_result['graph_paths']['ranking_f1']}")
    print(f"Heart heatmap chart: {heart_result['graph_paths']['heatmap']}")
    print(f"Diabetes table: {diabetes_result['summary_path']}")
    print(f"Diabetes grouped chart: {diabetes_result['graph_paths']['grouped']}")
    print(f"Diabetes ranking chart: {diabetes_result['graph_paths']['ranking_f1']}")
    print(f"Diabetes heatmap chart: {diabetes_result['graph_paths']['heatmap']}")
    print(f"Combined report: {report_path}")


if __name__ == "__main__":
    main()
