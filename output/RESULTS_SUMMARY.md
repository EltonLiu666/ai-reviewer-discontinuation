# Pilot results summary (5 repositories)

Generated from `output/<repo>/summary.txt` and `prs.csv`. Data collected 2026-11-23 (flightctl, hermes-agent) and 2026-12-01 (UTC time) (novu, formbricks, appsmith). Reviewer analysed: CodeRabbit (`coderabbitai`).

## Data and filtering

| Repository | PRs downloaded | Period covered | Eligible PRs | Removed: bot author / non-default branch / draft* | Eligible PRs reviewed by CodeRabbit | Result |
| --- | --- | --- | --- | --- | --- | --- |
| flightctl/flightctl | 3,844 | Oct 2023 – Nov 2026 (full history) | 3,023 | 284 / 394 / 213 | 2,360 (78%) | **Continued** (adoption 2024-12-25) |
| novuhq/novu | 5,000 | May 2025 – Nov 2026 | 3,234 | 1,503 / 875 / 294 | 1,232 (38%) | Adoption not reached; **CodeRabbit stopped on 2026-06-23 and was replaced by Greptile** |
| formbricks/formbricks | 5,000 | Sep 2024 – Dec 2026 | 3,505 | 450 / 893 / 227 | 3,336 (95%) | Adoption not reached; steady use |
| appsmithorg/appsmith | 5,000 | Apr 2024 – Nov 2026 | 3,755 | 528 / 509 / 308 | 3,634 (97%) | Adoption not reached; steady use |
| NousResearch/hermes-agent | 1,500 | Nov 17–23, 2026 only | 1,415 | 14 / 15 / 68 | 0 | No CodeRabbit activity; Greptile reviewed 252 PRs |
| **Total** | **20,344** | | **14,932** | | | |

\* A PR can have more than one removal reason.

"Adoption not reached" means the download (5,000 most recent PRs) did not reach CodeRabbit's first review, so the 90-day windows of Deliverable 2 cannot be placed yet.

## Key findings

**1. A real discontinuation with a switch (novu).** Monthly, eligible PRs:

| Month (2026) | Eligible PRs | Reviewed by CodeRabbit | Reviewed by Greptile |
| --- | --- | --- | --- |
| Jan | 127 | 122 | 0 |
| Mar | 202 | 198 | 0 |
| May | 310 | 307 | 70 |
| Jun | 230 | 151 | 179 |
| Jul | 278 | 0 | 183 |
| Sep | 133 | 0 | 124 |
| Nov | 274 | 0 | 256 |

CodeRabbit's last review was on 2026-06-23. Greptile appeared in May, both ran in June, and from July only Greptile reviewed. Greptile reviewed 1,747 PRs in total.

**2. Design gap found by novu.** In 2025 novu used CodeRabbit on only 13–19% of PRs per quarter, then on 89–97% in early 2026, then stopped. Deliverable 2 places the windows at the *first* review only; with that rule novu would fall in the low-use 2025 period and be excluded for coverage below 50%, so the 2026 discontinuation would be missed. Next step: start the windows at the beginning of sustained use (coverage of at least 50%), or use several prediction points per pair.

**3. Long-term continued use (formbricks, appsmith, flightctl).** CodeRabbit reviewed 93–100% of eligible PRs in every full quarter after adoption, for two years or more. In appsmith, PR volume fell from 556–738 to 81–245 per quarter after mid-2025, but coverage stayed at 96–100%: lower project activity did not lead to discontinuation.

**4. Greptile is the main competing reviewer.** It replaced CodeRabbit in novu and is the active reviewer in hermes-agent. Copilot code review appears in all five repositories, but only on 9–110 PRs each.

**5. Filtering matters.** 27% of all downloaded PRs (5,412 of 20,344) were ineligible. In novu, 1,503 PRs were opened by bots. CodeRabbit's own skip notices (flightctl: non-default branch 317, draft 113, bot author 84) match the eligibility rules of Deliverable 2, Section 4.b.

## Charts

`output/<repo>/coverage.png` for each repository. `novuhq__novu/coverage.png` shows the drop to 0% in July 2026.
