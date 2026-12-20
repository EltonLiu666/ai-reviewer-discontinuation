# First results (rolling prediction points)

Repositories with at least one labelled window: 1056
- stopped (a Discontinued window): 128
- reviews stopped only in a final 30-day period (Transitional): 78
- never stopped: 850


## RQ1: how common is stopping (denominator: repositories with a labelled window)

- CodAGE stopped: 104 of 368 stopped (28.3%)
- CodAGE active: 24 of 688 stopped (3.5%)
- overall, weighted by the candidate population (1,033 stopped : 2,195 active): 11.4%

## RQ1: when (months from the start of sustained use)

Kaplan-Meier, 1056 repositories, 128 stops, the rest censored at their last labelled window (observed 11.8 months, median):
- still using after 6 months: 92.9%
- still using after 12 months: 89.2%
- still using after 18 months: 84.5%
- still using after 24 months: 81.4%
- median time to stop: not reached
Among the 128 that stopped only: median 5.9 months (range 3.0-26.6; 3 months is the earliest detectable stop).
Restarted (reviews back after the first 90-day silence): 4 of 128.

## RQ1: switching

- replaced (another AI reviewer appears when CodeRabbit stops): 32 of 128 (gemini-code-assist 12, copilot-pull-request-reviewer 11, greptile-apps 9)
- dropped (no new AI reviewer in the stop window): 96 of 128
- added alongside (a second AI reviewer while CodeRabbit kept reviewing): 163 of 1056 repositories
Coverage-before-stop chart: 128 of 128 stopped repositories.

## RQ2: normal-use profile, stopped vs never stopped (one row per repository)

| feature                  |   stopped_median |   never_stopped_median |   n_stopped |   n_never_stopped |   p_exact |
|:-------------------------|-----------------:|-----------------------:|------------:|------------------:|----------:|
| pr_count                 |            57.25 |                 47     |          88 |               850 |    0.0564 |
| pr_trend                 |            -1    |                 -1     |          88 |               850 |    0.846  |
| review_coverage          |             0.96 |                  0.96  |          88 |               850 |    0.118  |
| coverage_trend           |             0    |                  0     |          87 |               848 |    0.1075 |
| comments_per_reviewed_pr |             4.81 |                  5.575 |          88 |               850 |    0.0749 |
| skipped_review_rate      |             0.04 |                  0.02  |          88 |               850 |    0.1091 |
| days_since_last_review   |             1.2  |                  1.8   |          88 |               850 |    0.0075 |
| other_ai_reviewers       |             0    |                  0     |          88 |               850 |    0.5093 |
| contributors             |             8    |                  5     |          88 |               850 |    0.0001 |

Caveats:
- Exploratory: 128 vs 850 repositories; p-values are not corrected for testing 9 features.
- Candidates are CodAGE repositories with sustained CodeRabbit use, matched 1:1 (stopped vs
  active) on adoption month and size (candidates_codage.py); deleted, private and duplicate
  repositories are left out with their pairs (merge_codage.py).
