# Dataset and RQ1 numbers used in the report (dataset_stats.py)

## 4.1 Selecting repositories from CodAGE
- CodAGE repositories with CodeRabbit activity: 160,398
- sustained use: 3,228 (1,033 stopped, 2,195 active)
- matched pairs: 972; stopped repositories without a partner: 61
- median reviewed PRs per month after matching: stopped 13.7, active 13.1

## 4.2 Downloading the pull requests
- repositories in the pairs: 1,944
- deleted or private: 184; download failed: 1; duplicate names: 6
- downloaded repositories: 1,756; pull requests: 1,609,086
- download dates (data cut-off): 2026-12-19, 2026-12-20
- download start dates (3 months before adoption): 2023-10 to 2025-11; downloaded again without a date limit: 92
- last labelled prediction point: 2026-09-20

## 4.3 Which pull requests count
- eligible pull requests: 1,036,426 of 1,609,086 (64%); reviewed by CodeRabbit: 780,953

## 4.4 Rolling windows and labels
- windows: 24,585; labelled: 10,283
- Not included: 13,813; Continued: 9,787; Excluded: 478; Transitional: 315; Discontinued: 181; Not labelled: 11

## 4.5 Final dataset
- no CodeRabbit reviews in the download: 11; partner lost: 182
- complete pairs: 780 (1,560 repositories)
- no window: 110; windows but none labelled: 394 (97% of their windows had too few eligible PRs)
- analysed repositories: 1,056 (368 CodAGE stopped, 688 active); labelled windows: 10,283

## 5.1 and 6.1 RQ1 details (the rest is in summary.md from analyze.py)
- months observed per repository: 3.0 to 36.5
- stopped within 6 months: 71
- stops at the first possible point (3.0 months): 39
- CodAGE active repositories that stopped: 24, of which after CodAGE ended: 22
