# First results (rolling prediction points)

Repositories with at least one labelled window: 46
- stopped (a Discontinued window): 12
- reviews stopped only in a final 30-day period (Transitional): 3
- never stopped: 31

Months from the start of sustained use to the first stop: median 10.9 (range 3.9-21.7).
Switched to another AI reviewer when stopping: 4 of 12 (home-assistant/home-assistant.io: copilot-pull-request-reviewer; novuhq/novu: greptile-apps; promptfoo/promptfoo: copilot-pull-request-reviewer; zeta-chain/node: greptile-apps).

## RQ2: normal-use profile, stopped vs never stopped (one row per repository)

| feature                  |   stopped_median |   never_stopped_median |   n_stopped |   n_never_stopped |   p_exact |
|:-------------------------|-----------------:|-----------------------:|------------:|------------------:|----------:|
| pr_count                 |          358.75  |                 120    |          12 |                31 |    0.0371 |
| pr_trend                 |           -3.5   |                   0    |          12 |                31 |    0.3433 |
| review_coverage          |            0.935 |                   0.93 |          12 |                31 |    0.903  |
| coverage_trend           |            0.01  |                   0    |          12 |                31 |    0.1014 |
| comments_per_reviewed_pr |            3.515 |                   4.64 |          12 |                31 |    0.2612 |
| skipped_review_rate      |            0.04  |                   0.03 |          12 |                31 |    0.4484 |
| days_since_last_review   |            0.15  |                   0.95 |          12 |                31 |    0.1227 |
| other_ai_reviewers       |            0     |                   0    |          12 |                31 |    0.735  |
| contributors             |           31.75  |                  11    |          12 |                31 |    0.008  |

Caveats:
- Exploratory: 12 vs 31 repositories; p-values are not corrected for testing 9 features.
- Never-stopped candidates were labelled smallest download first (label_candidates.py, default
  order), so small repositories may be over-represented: check size differences (pr_count,
  contributors, days_since_last_review) before treating them as findings.
- Candidates come from a sample of busy CodeRabbit repositories (find_repos.py).
