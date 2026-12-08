# First results (rolling prediction points)

Repositories with at least one labelled window: 25
- stopped (a Discontinued window): 7
- reviews stopped only in a final 30-day period (Transitional): 2
- never stopped: 16

Months from the start of sustained use to the first stop: median 11.8 (range 3.9-21.7).
Switched to another AI reviewer when stopping: 3 of 7 (home-assistant/home-assistant.io: copilot-pull-request-reviewer; novuhq/novu: greptile-apps; promptfoo/promptfoo: copilot-pull-request-reviewer).

## RQ2: normal-use profile, stopped vs never stopped (one row per repository)

| feature                  |   stopped_median |   never_stopped_median |   n_stopped |   n_never_stopped |   p_exact |
|:-------------------------|-----------------:|-----------------------:|------------:|------------------:|----------:|
| pr_count                 |           444    |                112.5   |           7 |                16 |    0.0005 |
| pr_trend                 |             4    |                 -0.5   |           7 |                16 |    0.332  |
| review_coverage          |             0.94 |                  0.925 |           7 |                16 |    0.5887 |
| coverage_trend           |             0.01 |                  0     |           7 |                16 |    0.2843 |
| comments_per_reviewed_pr |             3.49 |                  4.955 |           7 |                16 |    0.0652 |
| skipped_review_rate      |             0.03 |                  0.025 |           7 |                16 |    0.935  |
| days_since_last_review   |             0.1  |                  0.975 |           7 |                16 |    0.0089 |
| other_ai_reviewers       |             0    |                  0     |           7 |                16 |    0.2214 |
| contributors             |            41    |                  9     |           7 |                16 |    0.0004 |

Caveats:
- Exploratory: 7 vs 16 repositories; p-values are not corrected for testing 9 features.
- The never-stopped group was chosen smallest download first (label_candidates.py), so it
  is biased toward small repositories: size differences (pr_count, contributors,
  days_since_last_review) may come from this selection, not from stopping.
- Candidates come from a sample of busy CodeRabbit repositories (find_repos.py).
