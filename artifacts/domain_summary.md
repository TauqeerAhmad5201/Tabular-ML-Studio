# Domain Results Summary

## Heart
- Dataset: data/heart.csv
- Target column: target
- Best model by F1: random_forest
- Accuracy: 0.9180
- Precision: 0.8710
- Recall: 0.9643
- F1: 0.9153
- ROC-AUC: 0.9578
- Baseline accuracy: 0.5410
- Lift over baseline: +0.3770
- Comparison table: artifacts/heart/model_comparison.csv
- Grouped comparison chart: artifacts/heart/model_comparison.svg
- F1 ranking chart: artifacts/heart/model_ranking_f1.svg
- Metric heatmap chart: artifacts/heart/model_metric_heatmap.svg

## Diabetes
- Dataset: data/diabetes.csv
- Target column: Outcome
- Best model by F1: random_forest
- Accuracy: 0.7597
- Precision: 0.6735
- Recall: 0.6111
- F1: 0.6408
- ROC-AUC: 0.8130
- Baseline accuracy: 0.6494
- Lift over baseline: +0.1104
- Comparison table: artifacts/diabetes/model_comparison.csv
- Grouped comparison chart: artifacts/diabetes/model_comparison.svg
- F1 ranking chart: artifacts/diabetes/model_ranking_f1.svg
- Metric heatmap chart: artifacts/diabetes/model_metric_heatmap.svg

## Presentation Notes
- Heart disease results are usually stronger due to clearer separation in this dataset.
- Diabetes results are typically moderate and may improve with feature engineering and tuning.
- Mention that this uses a single train/test split; cross-validation is a recommended next step.
