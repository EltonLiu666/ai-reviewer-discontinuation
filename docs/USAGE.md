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
| `--reviewer coderabbitai` | Reviewer login without `[bot]` (default `coderabbitai`) |
| `--max-prs 1500` | Maximum PRs to download, newest first |
| `--offline` | Reuse `output/<owner>__<repo>/raw.json` or `raw.json.gz` |

## Labels

`Continued`, `Discontinued`, `Transitional`, `Excluded` (Deliverable 2, Section 4.a), plus `Not included` (fewer than 10 eligible PRs in a window or coverage below 50%), `Not yet labelled` (outcome window not finished), `Not labelled` (only skip notices), `Adoption not reached` (download stopped before the first review; raise `--max-prs`) and `No activity`.

## Known limitations

- Skip notices are matched by the phrases "review skipped" and "rate limit exceeded".
- Draft status is the PR's current state, not its full history.
- PRs are assigned to windows by creation date.
- Only the first 30 reviews and 40 conversation comments of each PR are downloaded.
- Human reply rate and configuration edits (Deliverable 2, Section 4.c) are not computed yet.
