# Model Evaluation Summary (Titanic Dataset)

## Is the project running correctly?
Yes. The training pipeline completed successfully with:
- Input CSV: data/titanic.csv
- Target column: Survived
- Multi-model run: logistic_regression, random_forest, decision_tree, knn, naive_bayes
- Generated outputs in artifacts/: model files, model_comparison.csv, model_comparison.svg

## What do the results mean?
Best model by F1 score is logistic_regression:
- Accuracy: 0.8268
- Precision: 0.8065
- Recall: 0.7246
- F1: 0.7634
- ROC-AUC: 0.8534
- Confusion matrix counts: TN=98, FP=12, FN=19, TP=50

Context against baseline:
- Majority-class baseline accuracy: 0.6145
- Logistic regression accuracy improvement over baseline: +0.2123 (+21.23 percentage points)

Interpretation:
- Accuracy 0.8268 means ~83% of passengers are classified correctly.
- Precision 0.8065 means when the model predicts survival, it is correct about 81% of the time.
- Recall 0.7246 means it finds about 72% of actual survivors.
- ROC-AUC 0.8534 indicates good class-separation ability.

## Presentation-ready statement
This model is suitable for a project demo or academic presentation. It clearly outperforms a naive baseline and includes reproducible artifacts and visual comparison.

## Important caveats to mention
- This is a single train/test split, not cross-validation.
- Hyperparameter tuning has not been performed.
- Warning messages appeared in sklearn numerical routines; although training completed, this should be monitored before production usage.
- This result is for one public dataset and may not generalize to other data distributions.
