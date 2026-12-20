# RQ3 on the CodAGE pairs (10-fold cross-validation grouped by pair)

Windows: 10283 from 1056 repositories in 726 pairs; stops in the next 90 days: 496 (4.8%) = 181 Discontinued + 315 Transitional; always-continues accuracy 95.2%.

| model                           | features               |   roc_auc | roc_auc_95ci   |   pr_auc | pr_auc_95ci   |   precision |   recall |    f1 |   flagged |
|:--------------------------------|:-----------------------|----------:|:---------------|---------:|:--------------|------------:|---------:|------:|----------:|
| baseline_always_continues       | -                      |     0.5   | -              |    0.048 | -             |       0     |    0     | 0     |         0 |
| baseline_days_since_last_review | days_since_last_review |     0.667 | 0.64-0.69      |    0.164 | 0.13-0.20     |       0.287 |    0.224 | 0.251 |       387 |
| logistic_regression             | all                    |     0.704 | 0.68-0.73      |    0.306 | 0.26-0.35     |       0.142 |    0.49  | 0.22  |      1710 |
| random_forest                   | all                    |     0.704 | 0.68-0.73      |    0.347 | 0.30-0.39     |       0.432 |    0.337 | 0.378 |       387 |
| logistic_regression             | no_recency             |     0.703 | 0.68-0.73      |    0.286 | 0.25-0.33     |       0.135 |    0.472 | 0.21  |      1735 |
| random_forest                   | no_recency             |     0.693 | 0.67-0.72      |    0.317 | 0.27-0.36     |       0.36  |    0.331 | 0.345 |       455 |
| logistic_regression             | size_only              |     0.533 | 0.49-0.58      |    0.054 | 0.05-0.07     |       0.059 |    0.304 | 0.099 |      2561 |
| random_forest                   | size_only              |     0.514 | 0.49-0.54      |    0.053 | 0.04-0.06     |       0.047 |    0.294 | 0.081 |      3102 |

Leakage check, random forest with all features: random split ROC-AUC 0.745 vs grouped split 0.704.

Random-forest feature importance (all features, fitted on all windows):

| feature                  |   importance |
|:-------------------------|-------------:|
| days_since_last_review   |        0.139 |
| comments_per_reviewed_pr |        0.124 |
| coverage_second_half     |        0.12  |
| coverage_trend           |        0.118 |
| pr_count                 |        0.11  |
| pr_trend                 |        0.094 |
| contributors             |        0.089 |
| review_coverage          |        0.086 |
| skipped_review_rate      |        0.056 |
| coverage_first_half      |        0.048 |
| other_ai_reviewers       |        0.017 |
