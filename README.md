# Predicting AI Code Reviewer Discontinuation in GitHub Projects

COIS-3060H final project by Abhijit Pelia, Elton Liu and Thai Phan.

We study when GitHub projects stop using CodeRabbit, the AI code reviewer. We picked repositories from the CodAGE dataset, downloaded their pull requests from GitHub, and split each repository's history into rolling 90-day windows. The research questions are:

- RQ1: How often do projects stop using CodeRabbit, and when?
- RQ2: How do projects that stop differ from projects that keep using it?
- RQ3: Can we predict a stop 90 days in advance?

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Reproducing the results

Run these from this folder. None of them need the internet or a GitHub token.

```
python dataset_stats.py     # Section 4 numbers           -> analysis_codage/dataset_stats.md
python analyze.py           # RQ1 and RQ2 (Sections 6.1, 6.2) -> analysis_codage/summary.md and the files below
python rq3_codage.py        # RQ3 (Section 6.3), a few minutes -> analysis_codage/rq3_summary.md
python study_overview.py    # Figure 1
```

`analyze.py` reads the PR tables in `output_codage/<repo>/prs.csv` for Figure 3. They are
included; the raw downloads (`raw.json`) are not (see below).

To check the code, run the tests: `python test_analyze.py`, and the same for each `test_*.py`
file. The `test_codage_coderabbit.py` checks need `duckdb`.

## Where each figure and table comes from

| In the report | File | Made by |
|---|---|---|
| Figure 1 (study overview) | analysis_codage/study_overview.png | study_overview.py |
| Section 4 numbers | analysis_codage/dataset_stats.md | dataset_stats.py |
| Table 1 (stops by CodAGE group) | analysis_codage/rq1_rates.csv, summary.md | analyze.py |
| Figure 2 (Kaplan–Meier) | analysis_codage/rq1_survival.png, rq1_survival.csv | analyze.py |
| Figure 3 (coverage before a stop) | analysis_codage/coverage_before_stop.png | analyze.py |
| Table 2 (changes in AI reviewers) | analysis_codage/summary.md, rq1_repos.csv | analyze.py |
| Table 3 (normal use before a stop) | analysis_codage/rq2_comparison.csv, summary.md | analyze.py |
| Table 4 (RQ3 prediction results) | analysis_codage/rq3_results.csv, rq3_summary.md | rq3_codage.py |
| RQ3 feature importance | analysis_codage/rq3_importance.csv | rq3_codage.py |
| Pilot study (46 repositories) | analysis_pilot/ | `python analyze.py --samples samples.csv --out output --dest analysis_pilot` |

## How the data was built

These steps were run once and their outputs are included. Steps 2 and 4 download data and take
hours or days, so you do not need to run them again.

1. `codage_coderabbit.py` reads CodAGE (Hugging Face `taher-ghaleb/CodAGE`) and counts CodeRabbit
   reviews per repository and month -> `data/codage/coderabbit_monthly.csv`, `coderabbit_repos.csv`.
2. `candidates_codage.py` finds sustained use, splits repositories into stopped and active, and
   matches them 1:1 -> `data/codage/candidates_codage.csv` (972 pairs).
3. `split_codage.py` splits the pairs into 3 parts so each of us downloaded one.
4. `label_candidates.py --candidates data/codage/codage_partN.csv --all` downloads each
   repository's pull requests with the GitHub API (`pilot.py`, needs `GITHUB_TOKEN`)
   -> `output_codage/<repo>/` and `labels_codage.csv`. We downloaded on December 19 and 20, 2026.
5. `rolling.py --out output_codage --samples samples_codage.csv` builds the rolling windows and
   labels them.
6. `merge_codage.py` keeps the complete pairs -> `samples_codage_pairs.csv` and `pairs_codage.csv`.

Step 5 needs the raw downloads (`output_codage/<repo>/raw.json`, 18 GB in total). They are too
large for this package, so step 5 cannot be rerun from it. Running step 4 again would download
the repositories as they are now, so the results would differ a little from ours.

The pilot (Section 5.1) used `find_repos.py` to search GitHub for repositories
(`candidates.csv`, `candidates_2.csv`), then `label_candidates.py` and `rolling.py` on `output/`.

## Files

- `data/codage/`: what we took from CodAGE, and the matched pairs.
- `labels_codage.csv`: one row per downloaded repository (PR counts, download dates).
- `pairs_codage.csv`: each pair and whether both repositories could be used.
- `samples_codage_pairs.csv`: one row per rolling window; the input to RQ1–RQ3.
- `analysis_codage/`: all results in the report.
- `samples.csv`, `labels.csv`, `analysis_pilot/`: the pilot.
- `docs/USAGE.md`: more detail on how `pilot.py` downloads and labels a repository.
