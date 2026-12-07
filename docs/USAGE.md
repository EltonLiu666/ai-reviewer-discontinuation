# How to run the pipeline

## Repository structure

```
README.md            progress report (Deliverable 3)
pilot.py             data collection, AI reviewer detection, labelling, features, chart
test_pilot.py        tests of the labelling rules on synthetic data
requirements.txt     Python libraries
docs/USAGE.md        this file
output/<owner>__<repo>/
    raw.json.gz      downloaded GitHub data (compressed)
    prs.csv          one row per PR: eligibility, reviewed or not, reviewer comments, other AI reviewers
    summary.txt      label, window dates and features
    coverage.png     monthly review coverage chart
    *_<reviewer>.*   the same three files for a reviewer other than CodeRabbit
                     (e.g. summary_greptile-apps.txt); raw.json.gz is shared
```

## Setup

```
python -m pip install -r requirements.txt
```

## Reproduce our results without internet

Uses the saved data in `output/`; no GitHub token needed.

```
python pilot.py --repo flightctl/flightctl --offline
python pilot.py --repo NousResearch/hermes-agent --offline
python pilot.py --repo novuhq/novu --offline
python pilot.py --repo formbricks/formbricks --offline
python pilot.py --repo appsmithorg/appsmith --offline
python pilot.py --repo novuhq/novu --offline --reviewer greptile-apps
python pilot.py --repo NousResearch/hermes-agent --offline --reviewer greptile-apps
python test_pilot.py
```

## Collect a new repository

Create a GitHub token (Settings → Developer settings → Personal access tokens → Tokens (classic), no scopes needed for public data), then:

```
# PowerShell
$env:GITHUB_TOKEN = "ghp_..."
# macOS/Linux
export GITHUB_TOKEN=ghp_...

python pilot.py --repo owner/name --max-prs 5000
```

| Option | Meaning |
| --- | --- |
| `--repo owner/name` | Repository to analyse |
| `--reviewer coderabbitai` | Reviewer login without `[bot]` (default `coderabbitai`); other reviewers write reviewer-suffixed output files |
| `--max-prs 1500` | Maximum PRs to download, newest first |
| `--offline` | Reuse `output/<owner>__<repo>/raw.json` or `raw.json.gz` |

## Windows and switching (changed after Deliverable 3)

- **Adoption = start of sustained use**, not the first review: the first calendar month in which the reviewer reviewed at least 50% of at least 5 eligible PRs. The 90-day observation window starts at the reviewer's first review of a PR from that month. The first review is still reported in `summary.txt` as `First review`. This stops a low-use trial period (novu in 2025) from hiding a later discontinuation.
- **Switching:** another AI reviewer counts as a switch only if it is *active* in the outcome window and was not active in the observation window. Active = reviewed at least 5 eligible PRs **and** at least 20% of the window's eligible PRs.
- The thresholds are constants at the top of `pilot.py` (`MIN_MONTH_PRS`, `MIN_COVERAGE`, `SWITCH_MIN_PRS`, `SWITCH_MIN_SHARE`).

## Labels

`Continued`, `Discontinued`, `Transitional`, `Excluded` (Deliverable 2, Section 4.a), plus `Not included` (the reviewer never reached sustained use, fewer than 10 eligible PRs in a window, or coverage below 50%), `Not yet labelled` (outcome window not finished), `Not labelled` (only skip notices), `Adoption not reached` (download stopped and sustained use already holds in the oldest downloaded month; raise `--max-prs`) and `No activity`.

## Known limitations

- Skip notices are matched by the phrases "review skipped" and "rate limit exceeded".
- Draft status is the PR's current state, not its full history.
- PRs are assigned to windows by creation date.
- Each repository gets one observation/outcome pair, so the label depends on where the windows fall: novu stopped using CodeRabbit 10 days after its outcome window ended and is labelled Continued.
- Only the first 30 reviews and 40 conversation comments of each PR are downloaded.
- Human reply rate and configuration edits (Deliverable 2, Section 4.c) are not computed yet.
