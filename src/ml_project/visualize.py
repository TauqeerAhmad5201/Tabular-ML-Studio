from __future__ import annotations

import argparse
import html
from pathlib import Path

import pandas as pd


def _bar_svg_rect(x: float, y: float, width: float, height: float, fill: str) -> str:
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="{fill}" rx="4" />'


def plot_model_comparison(summary_path: str, output_dir: str = "artifacts") -> str:
    df = pd.read_csv(summary_path)
    if "model" not in df.columns:
        raise ValueError("The comparison file must contain a 'model' column.")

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
            score = float(row[metric])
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


def parse_args():
    parser = argparse.ArgumentParser(description="Create a comparison plot from a model summary CSV.")
    parser.add_argument("--summary-path", type=str, default="artifacts/model_comparison.csv")
    parser.add_argument("--output-dir", type=str, default="artifacts")
    return parser.parse_args()


def main():
    args = parse_args()
    plot_path = plot_model_comparison(args.summary_path, args.output_dir)
    print(f"Plot saved to: {plot_path}")


if __name__ == "__main__":
    main()