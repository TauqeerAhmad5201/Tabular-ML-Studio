from __future__ import annotations

import argparse
import html
from pathlib import Path

import pandas as pd


def _bar_svg_rect(x: float, y: float, width: float, height: float, fill: str) -> str:
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="{fill}" rx="4" />'


def _normalize_score(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _load_comparison_df(summary_path: str) -> pd.DataFrame:
    df = pd.read_csv(summary_path)
    if "model" not in df.columns:
        raise ValueError("The comparison file must contain a 'model' column.")

    if "f1" in df.columns:
        df = df.sort_values(by="f1", ascending=False).reset_index(drop=True)

    return df


def plot_model_comparison(summary_path: str, output_dir: str = "artifacts") -> str:
    df = _load_comparison_df(summary_path)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    plot_path = output_path / "model_comparison.svg"

    metrics_to_plot = [metric for metric in ["f1", "accuracy", "roc_auc"] if metric in df.columns]
    if not metrics_to_plot:
        raise ValueError("No plottable metric columns were found in the comparison file.")

    width = 1100
    height = 650
    margin_left = 110
    margin_right = 30
    margin_top = 70
    margin_bottom = 100
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom
    group_width = chart_width / max(len(df), 1)
    bar_width = min(40, group_width / max(len(metrics_to_plot), 1) * 0.75)
    colors = ["#0f766e", "#2563eb", "#f97316"]

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc" />',
        f'<text x="{width / 2:.1f}" y="36" text-anchor="middle" font-size="26" font-family="Arial, sans-serif" fill="#0f172a">Classification Model Comparison</text>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + chart_height}" stroke="#334155" stroke-width="2" />',
        f'<line x1="{margin_left}" y1="{margin_top + chart_height}" x2="{width - margin_right}" y2="{margin_top + chart_height}" stroke="#334155" stroke-width="2" />',
    ]

    for tick in range(6):
        value = tick / 5
        y = margin_top + chart_height - value * chart_height
        svg_parts.append(f'<line x1="{margin_left - 6}" y1="{y:.2f}" x2="{margin_left}" y2="{y:.2f}" stroke="#334155" stroke-width="1" />')
        svg_parts.append(f'<text x="{margin_left - 14}" y="{y + 4:.2f}" text-anchor="end" font-size="12" font-family="Arial, sans-serif" fill="#475569">{value:.1f}</text>')
        svg_parts.append(f'<line x1="{margin_left}" y1="{y:.2f}" x2="{width - margin_right}" y2="{y:.2f}" stroke="#e2e8f0" stroke-width="1" />')

    for index, row in df.iterrows():
        group_left = margin_left + index * group_width + group_width * 0.15
        model_label = html.escape(str(row["model"]))
        svg_parts.append(
            f'<text x="{group_left + group_width * 0.2:.2f}" y="{height - 36}" text-anchor="middle" font-size="12" font-family="Arial, sans-serif" fill="#0f172a" transform="rotate(20 {group_left + group_width * 0.2:.2f},{height - 36})">{model_label}</text>'
        )

        for metric_index, metric in enumerate(metrics_to_plot):
            score = _normalize_score(row[metric])
            bar_height = score * chart_height
            x = group_left + metric_index * (bar_width + 6)
            y = margin_top + chart_height - bar_height
            fill = colors[metric_index % len(colors)]
            svg_parts.append(_bar_svg_rect(x, y, bar_width, bar_height, fill))
            svg_parts.append(
                f'<text x="{x + bar_width / 2:.2f}" y="{y - 6:.2f}" text-anchor="middle" font-size="11" font-family="Arial, sans-serif" fill="#334155">{score:.2f}</text>'
            )

    legend_x = width - margin_right - 220
    legend_y = 48
    for metric_index, metric in enumerate(metrics_to_plot):
        color = colors[metric_index % len(colors)]
        svg_parts.append(_bar_svg_rect(legend_x, legend_y + metric_index * 24 - 12, 14, 14, color))
        svg_parts.append(
            f'<text x="{legend_x + 22}" y="{legend_y + metric_index * 24}" font-size="13" font-family="Arial, sans-serif" fill="#0f172a">{metric.upper()}</text>'
        )
    svg_parts.append("</svg>")
    plot_path.write_text("\n".join(svg_parts), encoding="utf-8")

    return str(plot_path)


def plot_metric_ranking(summary_path: str, output_dir: str = "artifacts", metric: str = "f1") -> str:
    df = _load_comparison_df(summary_path)
    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' was not found in the comparison file.")

    ranked_df = df[["model", metric]].sort_values(by=metric, ascending=False).reset_index(drop=True)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    plot_path = output_path / f"model_ranking_{metric}.svg"

    width = 980
    height = 620
    margin_left = 210
    margin_right = 50
    margin_top = 90
    margin_bottom = 50
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom

    row_height = chart_height / max(len(ranked_df), 1)
    bar_height = min(48, row_height * 0.62)

    palette = ["#1d4ed8", "#0f766e", "#f97316", "#9333ea", "#0ea5e9", "#be123c"]

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc" />',
        f'<text x="{width / 2:.1f}" y="42" text-anchor="middle" font-size="28" font-family="Arial, sans-serif" fill="#0f172a">Model Ranking by {metric.upper()}</text>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{width - margin_right}" y2="{margin_top}" stroke="#cbd5e1" stroke-width="1" />',
        f'<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - margin_right}" y2="{height - margin_bottom}" stroke="#334155" stroke-width="2" />',
    ]

    for tick in range(6):
        value = tick / 5
        x = margin_left + value * chart_width
        svg_parts.append(f'<line x1="{x:.2f}" y1="{margin_top}" x2="{x:.2f}" y2="{height - margin_bottom}" stroke="#e2e8f0" stroke-width="1" />')
        svg_parts.append(
            f'<text x="{x:.2f}" y="{height - margin_bottom + 20}" text-anchor="middle" font-size="12" font-family="Arial, sans-serif" fill="#475569">{value:.1f}</text>'
        )

    for index, row in ranked_df.iterrows():
        score = _normalize_score(row[metric])
        model_label = html.escape(str(row["model"]).replace("_", " ").title())
        y_center = margin_top + (index + 0.5) * row_height
        y = y_center - bar_height / 2
        bar_width = score * chart_width
        fill = palette[index % len(palette)]

        svg_parts.append(
            f'<text x="{margin_left - 12}" y="{y_center + 5:.2f}" text-anchor="end" font-size="14" font-family="Arial, sans-serif" fill="#0f172a">{model_label}</text>'
        )
        svg_parts.append(_bar_svg_rect(margin_left, y, bar_width, bar_height, fill))
        svg_parts.append(
            f'<text x="{margin_left + bar_width + 10:.2f}" y="{y_center + 5:.2f}" font-size="13" font-family="Arial, sans-serif" fill="#334155">{score:.3f}</text>'
        )

    svg_parts.append("</svg>")
    plot_path.write_text("\n".join(svg_parts), encoding="utf-8")

    return str(plot_path)


def plot_metric_heatmap(summary_path: str, output_dir: str = "artifacts") -> str:
    df = _load_comparison_df(summary_path)
    metrics = [metric for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"] if metric in df.columns]
    if not metrics:
        raise ValueError("No metric columns were found for heatmap rendering.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    plot_path = output_path / "model_metric_heatmap.svg"

    cell_width = 140
    cell_height = 62
    header_height = 90
    model_col_width = 220
    margin = 30

    width = margin * 2 + model_col_width + len(metrics) * cell_width
    height = margin * 2 + header_height + len(df) * cell_height

    def _cell_color(score: float) -> str:
        bounded = _normalize_score(score)
        intensity = int(235 - (bounded * 125))
        return f"rgb({intensity}, {245 - int(bounded * 45)}, {255 - int(bounded * 95)})"

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc" />',
        f'<text x="{width / 2:.1f}" y="44" text-anchor="middle" font-size="27" font-family="Arial, sans-serif" fill="#0f172a">Model Metric Heatmap</text>',
    ]

    for metric_index, metric in enumerate(metrics):
        x = margin + model_col_width + metric_index * cell_width + cell_width / 2
        svg_parts.append(
            f'<text x="{x:.2f}" y="{margin + header_height - 16}" text-anchor="middle" font-size="13" font-family="Arial, sans-serif" fill="#1e293b">{metric.upper()}</text>'
        )

    for row_index, row in df.iterrows():
        y = margin + header_height + row_index * cell_height
        model_label = html.escape(str(row["model"]).replace("_", " ").title())
        svg_parts.append(
            f'<text x="{margin + model_col_width - 10}" y="{y + cell_height / 2 + 5:.2f}" text-anchor="end" font-size="13" font-family="Arial, sans-serif" fill="#0f172a">{model_label}</text>'
        )

        for metric_index, metric in enumerate(metrics):
            score = _normalize_score(row[metric])
            x = margin + model_col_width + metric_index * cell_width
            fill = _cell_color(score)
            svg_parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell_width - 4}" height="{cell_height - 4}" fill="{fill}" stroke="#cbd5e1" stroke-width="1" rx="8" />'
            )
            svg_parts.append(
                f'<text x="{x + (cell_width - 4) / 2:.2f}" y="{y + cell_height / 2 + 5:.2f}" text-anchor="middle" font-size="13" font-family="Arial, sans-serif" fill="#0f172a">{score:.3f}</text>'
            )

    svg_parts.append("</svg>")
    plot_path.write_text("\n".join(svg_parts), encoding="utf-8")

    return str(plot_path)


def build_comparison_graph_suite(summary_path: str, output_dir: str = "artifacts") -> dict[str, str]:
    return {
        "grouped": plot_model_comparison(summary_path=summary_path, output_dir=output_dir),
        "ranking_f1": plot_metric_ranking(summary_path=summary_path, output_dir=output_dir, metric="f1"),
        "heatmap": plot_metric_heatmap(summary_path=summary_path, output_dir=output_dir),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Create a comparison plot from a model summary CSV.")
    parser.add_argument("--summary-path", type=str, default="artifacts/model_comparison.csv")
    parser.add_argument("--output-dir", type=str, default="artifacts")
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Generate a full chart suite (grouped, ranking, and heatmap).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.suite:
        graphs = build_comparison_graph_suite(args.summary_path, args.output_dir)
        print("Chart suite saved:")
        for key, value in graphs.items():
            print(f"  {key}: {value}")
        return

    plot_path = plot_model_comparison(args.summary_path, args.output_dir)
    print(f"Plot saved to: {plot_path}")


if __name__ == "__main__":
    main()
