# Predicting AI Code Reviewer Discontinuation – Deliverable 3 Progress Report

COIS-3060H, Fall 2026 · Team: Elton Liu, [TODO], [TODO]

We study whether a GitHub project's early use of an AI code reviewer (starting with CodeRabbit) predicts whether it stops using it. So far we have implemented and validated the data-collection and labelling pipeline from Deliverable 2 on real repositories; the prediction models are not trained yet.

## 1. What is implemented

| Component | Deliverable 2 section | Implementation |
| --- | --- | --- |
| Data collection | 3.b, 3.d | `pilot.py` downloads every PR of a repository, with its reviews and conversation comments, through the GitHub GraphQL API (Python, `requests`) |
| AI reviewer detection | 3.c | An event counts only if the account type is `Bot`, the login is on a known-reviewer list (`coderabbitai`, `copilot-pull-request-reviewer`, …) and it is a review or PR comment; CodeRabbit "skip" notices are detected and not counted as reviews |
| PR eligibility | 4.b | Drops drafts, bot-authored PRs and PRs not targeting the default branch |
| Windows and labels | 4.a | 90-day observation and outcome windows from the first review; labels Continued / Discontinued / Transitional / Excluded, plus `switched` |
| Features | 4.c | 9 of the 12 planned features (e.g. coverage, coverage trend, comments per reviewed PR, days since last review, contributors), computed only from reviews **before** the prediction point |
| Outputs | – | Per repository: `prs.csv` (one row per PR), `summary.txt` (label and features), `coverage.png` (monthly coverage chart) |
| Tests | – | `test_pilot.py`: 15 checks of every labelling rule on synthetic data |

Tools: Python 3, pandas, matplotlib, GitHub GraphQL API. How to run: [docs/USAGE.md](docs/USAGE.md).

## 2. Data, filtering and initial results

Data was collected on 2026-11-23 for two pilot repositories (folder `output/`; raw data compressed as `raw.json.gz`).

| | flightctl/flightctl | NousResearch/hermes-agent |
| --- | --- | --- |
| PRs downloaded | 3,844 (Oct 2023 – Nov 2026, full history) | 1,500 (Nov 17–23, 2026 only; download cap) |
| Removed by filters | 821 (bot author 284, non-default branch 394, draft 213; reasons overlap) | 85 |
| Eligible PRs | 3,023 | 1,415 |
| Eligible PRs reviewed by CodeRabbit | 2,360 | 0 |
| Label | **Continued** | No CodeRabbit activity in the downloaded week |

![CodeRabbit coverage in flightctl](output/flightctl__flightctl/coverage.png)

**flightctl.** CodeRabbit's first review was on 2024-12-25. In the observation window (to 2025-03-25) it reviewed 98% of 236 eligible PRs, with 7.2 comments per reviewed PR and 25 contributors; it was still reviewing in the last 30 days of the outcome window (to 2025-06-23), so the pair is labelled Continued. Coverage stayed at 89–100% every month through November 2026.

**Skip notices confirm our filters.** CodeRabbit posted 677 skip or rate-limit notices in flightctl. The three most common reasons were PR not to the default branch (317), draft (113) and bot author (84): exactly the three eligibility rules of Section 4.b.

**hermes-agent.** 1,500 PRs arrived in only six days. In that week Greptile reviewed 252 PRs, Copilot 27 and CodeRabbit none.

**RQ status.**

| RQ | Status |
| --- | --- |
| RQ1 – How common is discontinuation and switching? | Partly: labelling rules work on real data; one labelled pair so far, so no rate yet |
| RQ2 – Which characteristics differ? | Not yet: feature extraction is implemented, but comparison needs many labelled pairs |
| RQ3 – Can ML predict discontinuation? | Not yet: models depend on the labelled dataset |

## 3. Challenges and how they were addressed

| Challenge | How it was addressed |
| --- | --- |
| Very busy repositories (hermes-agent: ~250 PRs/day) cannot be downloaded back to adoption | Added a `--max-prs` cap; next step is downloading by date range |
| When the download stops early, the first review seen is not the real adoption date, giving wrong windows | The script now reports "Adoption not reached" instead of a label |
| PRs opened before the prediction point but reviewed after it leaked future information into features | Features now count only reviews before the prediction point; covered by a test |
| Raw data is large (57 MB for flightctl, mostly long CodeRabbit comments) | Stored compressed (`raw.json.gz`); comment text will be dropped once skip notices are classified |
| Many pairs adopted CodeRabbit recently and do not yet have 180 days of history | Reported as "Not yet labelled" rather than forced into a label |

## 4. Design changes for next steps

- **Switching threshold.** In flightctl, Copilot reviewed only 5 of 188 outcome-window PRs, yet `switched = 1`. A new reviewer will need at least 5 PRs or 20% coverage to count as a switch.
- **Reviewer list from data.** `greptile-apps` and `bugs-buddy-jira-ai-issue-solver` also act on PRs and will be reviewed for inclusion; Greptile is a candidate second reviewer.
- **Date-range collection and scale-up.** Collect a few hundred repositories that used CodeRabbit (from the AI-to-AI dataset and CodeRabbit's public lists), including repositories that deleted `.coderabbit.yaml`, to obtain Discontinued examples.
- Then compute RQ1 rates, run the RQ2 comparisons, and train Logistic Regression and Random Forest against the baselines (RQ3).

## 5. Generative AI use disclosure

Claude (Anthropic) was used substantially in this deliverable. It wrote the code (`pilot.py`, `test_pilot.py`), proposed the fixes listed in Section 3, suggested the pilot repositories, and drafted this report and the usage guide. Elton Liu ran the pipeline on the real repositories, checked the outputs and chose what to include. [TODO: other members' use of AI tools and their contributions.] All numbers in this report come from the script's output files in this repository.
