# First results (rolling prediction points)

Repositories with at least one labelled window: 46
- stopped (a Discontinued window): 12
- reviews stopped only in a final 30-day period (Transitional): 3
- never stopped: 31


## RQ1: when (months from the start of sustained use)

Kaplan-Meier, 46 repositories, 12 stops, the rest censored at their last labelled window (observed 19.2 months, median):
- still using after 6 months: 91.2%
- still using after 12 months: 83.9%
- still using after 18 months: 73.7%
- still using after 24 months: 70.2%
- median time to stop: not reached
Among the 12 that stopped only: median 10.9 months (range 3.9-21.7; 3 months is the earliest detectable stop).
Restarted (reviews back after the first 90-day silence): 0 of 12.

## RQ1: switching

- replaced (another AI reviewer appears when CodeRabbit stops): 4 of 12 (copilot-pull-request-reviewer 2, greptile-apps 2)
- dropped (no new AI reviewer in the stop window): 8 of 12
- added alongside (a second AI reviewer while CodeRabbit kept reviewing): 11 of 46 repositories
Coverage-before-stop chart: 12 of 12 stopped repositories.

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
