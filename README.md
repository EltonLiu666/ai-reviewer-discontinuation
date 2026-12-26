# Predicting AI Code Reviewer Discontinuation in GitHub Projects

COIS-3060H final project by Abhijit Pelia, Elton Liu and Thai Phan.

We study when GitHub projects stop using CodeRabbit, an AI code reviewer. We picked repositories
from the CodAGE dataset, downloaded their pull requests from GitHub, and split each repository's
history into rolling 90-day windows.

RQ1: How often do projects stop using CodeRabbit, and when?

RQ2: How do projects that stop differ from projects that keep using it?

RQ3: Can we predict a stop 90 days in advance?


## Setup

You need Python 3.10 or newer. Install the libraries with:

    pip install -r requirements.txt


## Reproducing the results

Run these from this folder. They do not need the internet or a GitHub token.

    python dataset_stats.py
    python analyze.py
    python rq3_codage.py
    python study_overview.py

The results are written to the analysis_codage folder:

    dataset_stats.md            numbers in Section 4
    summary.md                  RQ1 and RQ2 results (Sections 6.1 and 6.2), Tables 1 to 3
    rq1_rates.csv               Table 1
    rq1_survival.png            Figure 2
    coverage_before_stop.png    Figure 3
    rq2_comparison.csv          Table 3
    rq3_summary.md              RQ3 results (Section 6.3)
    rq3_results.csv             Table 4
    study_overview.png          Figure 1

rq3_codage.py takes a few minutes. To run the pilot (46 repositories) instead:

    python analyze.py --samples samples.csv --out output --dest analysis_pilot

To test the code, run any of the test files, for example python test_analyze.py.
test_codage_coderabbit.py also needs duckdb.


## How the data was built

These steps were run once, and their results are included. Steps 1 and 4 download data and
take hours, so they do not need to be run again.

1. codage_coderabbit.py counts CodeRabbit reviews per repository and month in CodAGE.
2. candidates_codage.py finds the repositories that stopped and the ones still active, and
   matches them into 972 pairs.
3. split_codage.py splits the pairs into 3 parts, one for each of us to download.
4. label_candidates.py downloads each repository's pull requests from GitHub, using pilot.py.
   We downloaded on December 19 and 20, 2026.
5. rolling.py builds and labels the rolling windows.
6. merge_codage.py keeps the pairs where both repositories could be used (780 pairs).

Step 5 needs the raw downloads (raw.json, 19 GB in total), which are too large to include. All
the steps after it can be rerun from the included files. Running step 4 again would download
the repositories as they are now, so the results would differ a little from ours.

The pilot used find_repos.py to search GitHub for repositories, then the same steps 4 and 5.


## Files

    data/codage/                 what we took from CodAGE, and the matched pairs
    labels_codage.csv            one row per downloaded repository
    pairs_codage.csv             each pair, and whether both repositories could be used
    samples_codage_pairs.csv     one row per rolling window, the input to RQ1 to RQ3
    output_codage/               pull request tables for each repository
    analysis_codage/             all results in the report
    samples.csv, labels.csv,     the pilot
    analysis_pilot/, output/
    docs/USAGE.md                more detail on how pilot.py works
