# Predicting AI Code Reviewer Discontinuation – Deliverable 3 Progress Report

COIS-3060H, Fall 2026 · Team: Abhijit Pelia, Elton Liu, Thai Phan

We study whether a GitHub project's early use of an AI code reviewer (starting with CodeRabbit) predicts whether it later stops using it. The data-collection, detection, filtering, labelling and feature pipeline from Deliverable 2 is implemented and has been run on 5 real repositories (20,344 PRs). The prediction models are not trained yet. How to run: [docs/USAGE.md](docs/USAGE.md). Detailed tables: [output/RESULTS_SUMMARY.md](output/RESULTS_SUMMARY.md).

## 1. What is implemented

| Component (D2 section) | Implementation |
| --- | --- |
| Data collection (3.b, 3.d) | `pilot.py` downloads every PR of a repository, newest first, with its reviews and conversation comments, through the GitHub GraphQL API (Python, `requests`) |
| AI reviewer detection (3.c) | An event counts only if the account type is `Bot`, the login is on a known-reviewer list (`coderabbitai`, `copilot-pull-request-reviewer`, `greptile-apps`, …) and it is a review or PR comment. CodeRabbit "review skipped" / rate-limit notices are detected and not counted as reviews |
| PR eligibility (4.b) | Drops drafts, bot-authored PRs and PRs not targeting the default branch |
| Windows and labels (4.a) | 90-day observation and outcome windows from the first review; labels Continued / Discontinued / Transitional / Excluded, plus a `switched` flag |
| Features (4.c) | 11 observation-window features (e.g. coverage, coverage trend, comments per reviewed PR, days since last review, contributors), using only reviews made **before** the prediction point |
| Outputs | Per repository: `prs.csv` (one row per PR), `summary.txt` (label, windows, features), `coverage.png` (monthly coverage), `raw.json.gz` (raw data) |
| Tests | `test_pilot.py`: 15 checks of every labelling, eligibility and no-leakage rule on synthetic data (all pass) |

Tools: Python 3, pandas, matplotlib, GitHub GraphQL API. All results can be reproduced offline from the saved `raw.json.gz` files (`python pilot.py --repo <owner/name> --offline`).

## 2. Data, filtering and initial results

Data collected 2026-11-23 to 2026-12-01. Reviewer analysed: CodeRabbit.

| Repository | PRs downloaded (period) | Eligible PRs | Reviewed by CodeRabbit | Result |
| --- | --- | --- | --- | --- |
| flightctl/flightctl | 3,844 (Oct 2023 – Nov 2026, full history) | 3,023 | 2,360 | **Continued** (adopted 2024-12-25) |
| novuhq/novu | 5,000 (May 2025 – Nov 2026) | 3,234 | 1,232 | **Stopped 2026-06-23, replaced by Greptile** |
| formbricks/formbricks | 5,000 (Sep 2024 – Dec 2026) | 3,505 | 3,336 | Steady use; adoption not reached |
| appsmithorg/appsmith | 5,000 (Apr 2024 – Nov 2026) | 3,755 | 3,634 | Steady use; adoption not reached |
| NousResearch/hermes-agent | 1,500 (Nov 17–23, 2026) | 1,415 | 0 | No CodeRabbit; Greptile reviewed 252 PRs |
| **Total** | **20,344** | **14,932** | | |

**Filtering.** 27% of downloaded PRs (5,412) were ineligible; in novu alone 1,503 PRs were opened by bots. CodeRabbit's own skip notices in flightctl give the same three reasons as our rules: non-default branch (317), draft (113), bot author (84).

**Finding 1 – a real discontinuation with a switch (novu).** CodeRabbit reviewed 96–99% of eligible PRs each month from January to May 2026. Greptile appeared in May, both ran in June (151 vs 179 PRs), and from July only Greptile reviewed (e.g. November: 256 of 274 PRs). CodeRabbit's last review was 2026-06-23.

![CodeRabbit coverage in novu](output/novuhq__novu/coverage.png)

**Finding 2 – long-term continued use.** In flightctl, formbricks and appsmith, CodeRabbit reviewed 93–100% of eligible PRs in every full quarter after adoption, for two years or more. In appsmith, PR volume fell from 556–738 to 81–245 per quarter after mid-2025 while coverage stayed at 96–100%: lower activity did not lead to discontinuation. flightctl's labelled pair has observation coverage 98%, 7.2 comments per reviewed PR and 25 contributors.

**Finding 3 – Greptile is the main competitor.** It replaced CodeRabbit in novu (1,747 PRs) and is the active reviewer in hermes-agent. Copilot code review appears in all five repositories but only on 9–110 PRs each.

| RQ | Status |
| --- | --- |
| RQ1 – How common are discontinuation and switching? | **Partly.** Labelling works on real data; one Continued pair and one observed discontinuation-with-switch (novu). No rates yet |
| RQ2 – Which characteristics differ? | **Not yet.** Features are computed; the comparison needs many labelled pairs |
| RQ3 – Can ML predict discontinuation? | **Not yet.** Depends on the labelled dataset |

## 3. Challenges and how they were addressed

| Challenge | How it was addressed |
| --- | --- |
| Busy repositories (hermes-agent ≈ 250 PRs/day) cannot be downloaded back to adoption | `--max-prs` cap; date-range collection planned (Section 4) |
| When the download stops early, the first review seen is not the true adoption date, giving wrong windows | Script reports "Adoption not reached" instead of a wrong label (novu, formbricks, appsmith) |
| PRs opened before the prediction point but reviewed after it leaked future information into features | Features count only reviews before the prediction point; covered by a test |
| Raw data is large (up to 24 MB compressed per repository, mostly long bot comments) | Stored as `raw.json.gz`; comment text will be dropped once skip notices are classified |
| Recent adopters do not yet have 180 days of history | Labelled "Not yet labelled" rather than forced into a class |

Remaining limitations: draft status is the PR's current state only; at most 30 reviews and 40 comments per PR are downloaded; human reply rate and configuration edits (D2 4.c) are not computed yet.

## 4. Design changes for next steps

- **Window placement.** novu used CodeRabbit on only 13–19% of PRs per quarter in 2025, then 89–97% in 2026 before stopping. Placing windows at the *first* review (D2 rule) would put novu in the low-use period, exclude it for coverage < 50%, and miss the discontinuation. We will start windows at the beginning of **sustained use** (monthly coverage ≥ 50%), or use several prediction points per repository.
- **Switching threshold.** In flightctl, Copilot reviewed only 5 of 188 outcome-window PRs, yet `switched = 1`. A new reviewer will need ≥ 5 PRs **and** ≥ 20% coverage to count as a switch.
- **Second reviewer.** Add Greptile as a target reviewer, not only a competitor.
- **Scale-up.** Collect a few hundred CodeRabbit repositories by date range, including ones that deleted `.coderabbit.yaml`, to obtain enough Discontinued examples; then compute RQ1 rates, run RQ2 comparisons and train Logistic Regression and Random Forest against baselines (RQ3).

## 5. Generative AI use disclosure

Generative AI (Claude, Anthropic) was used substantially in this deliverable.

- **Code:** Claude wrote `pilot.py` and `test_pilot.py` from our Deliverable 2 design, and proposed the fixes listed in Section 3. Team members ran the code, reviewed the outputs and decided which fixes to keep.
- **Data collection and analysis:** The pipeline was run by team members on real GitHub data. Claude suggested candidate pilot repositories. Claude re-ran the full pipeline offline and cross-checked every number in this report against the output files; no number is AI-generated without coming from those files.
- **Writing:** Claude helped draft `output/RESULTS_SUMMARY.md`; team members edited and chose what to include. Claude also edited and proofread this report, `README.md`
