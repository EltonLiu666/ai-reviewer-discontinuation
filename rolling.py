# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Build the rolling prediction points (a design change after the batch labelling run).
#             pilot.py gives each repository ONE observation/outcome pair, placed at the start of
#             sustained use. The batch run showed why that is not enough: all 7 labelled
#             Discontinued candidates (e.g. cosmos-sdk, ethereum-optimism) were "Continued" in
#             their first 6 months and stopped using CodeRabbit later. This script slides the same
#             window pair forward through each repository's history, every --step days, starting
#             at the beginning of sustained use, until the outcome window would end after the data
#             cut-off. Every position is labelled with pilot.py's own rules (label_window) and gets
#             pilot.py's observation-window features, so a later discontinuation becomes a
#             Discontinued sample. Works OFFLINE on the data pilot.py already downloaded
#             (<out>/<repo>/raw.json or raw.json.gz): no token, no downloads.
# How-to-run: python rolling.py                        every repository in output/
#             python rolling.py --repos novuhq/novu    only these
#             python rolling.py --out output_codage --samples samples_codage.csv    the CodAGE data
# Command line parameters:
#     --out      - pilot.py output folder (default output)
#     --repos    - only these owner/name repositories
#     --step     - days between window start dates (default 30)
#     --reviewer - reviewer login without [bot] (default coderabbitai)
#     --samples  - output file with every repository's windows (default samples.csv)
# Output files:
#     <out>/<repo>/rolling.csv - one row per window position
#     samples.csv (--samples)  - the windows of all repositories
# Notes:
#     Important for the analysis (see docs/USAGE.md, "Rolling prediction points"): samples from the
#     same repository overlap and are NOT independent, so evaluate models with repositories (not
#     samples) split between training and testing. One stop usually gives 1-2 Discontinued samples
#     (neighbouring start dates see the same stop).
# Dependencies (pip install -r requirements.txt):
#     pandas   - data tables
#     pilot.py - this repository's script, for the PR table, labelling rules and features
# Standard libraries required:
#     argparse - command line parameters
#     gzip     - reads a compressed raw.json.gz
#     json     - reads raw.json
#     datetime - window start dates
#     pathlib  - file paths

import argparse
import gzip
import json
from datetime import timedelta
from pathlib import Path

import pandas as pd

import pilot

LABELLED = ["Continued", "Discontinued", "Transitional"]   # the classes used for RQ2/RQ3


# Function: load_raw
# Purpose:  Load a repository's saved download, raw.json or the compressed raw.json.gz.
#
# Parameters:
#     @param repo_dir - the repository's folder in the pilot.py output folder
#
# @return the downloaded data, or None when neither file exists
def load_raw(repo_dir):
    raw_path, gz_path = repo_dir / "raw.json", repo_dir / "raw.json.gz"
    if raw_path.exists():
        return json.loads(raw_path.read_text(encoding="utf-8"))
    if gz_path.exists():
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return None


# Function: rolling_start
# Purpose:  Decide where the first window starts, and whether that is the true start of
#           sustained use. Unlike label_pair, a capped download whose first month already shows
#           sustained use is NOT discarded: the rolling windows start at the first complete
#           downloaded month instead. No feature depends on the time since adoption, so this only
#           loses the earliest windows, and adoption_known=False records it.
#
# Parameters:
#     @param df      - the PR table from pilot.build_pr_table
#     @param hit_cap - True if the download stopped before the start of the history
#
# @return a tuple (start, adoption_known), or (None, reason) when there is no sustained use
def rolling_start(df, hit_cap):
    if df.empty or not df["reviewed"].any():
        return None, "The reviewer never reviewed a PR in the downloaded data."
    month, first_month = pilot.sustained_start(df)
    if month is None:
        return None, "The reviewer never reached sustained use."
    if hit_cap and month == first_month:
        # The oldest month is only partly downloaded: start at the first complete month
        start = (first_month + 1).start_time.tz_localize("UTC")
        return start, False
    return pilot.first_review_in(df, month), True


# Function: rolling_samples
# Purpose:  Label every window position, step_days apart, from the start of sustained use until
#           the outcome window passes the data cut-off. Pure function (no files), tested in
#           test_rolling.py.
#
# Parameters:
#     @param df        - the PR table from pilot.build_pr_table
#     @param cutoff    - data cut-off (the download time)
#     @param hit_cap   - True if the download stopped before the start of the history
#     @param step_days - days between window start dates
#
# @return a tuple (DataFrame with one row per window position, note explaining an empty result)
def rolling_samples(df, cutoff, hit_cap, step_days=30):
    start, info = rolling_start(df, hit_cap)
    if start is None:
        return pd.DataFrame(), info
    rows, k = [], 0
    while True:
        window_start = start + timedelta(days=k * step_days)
        result = pilot.label_window(df, window_start, cutoff)
        if result["label"] == "Not yet labelled":                 # outcome window passes the cut-off
            break
        rows.append({"window_start": result["adoption"], "prediction_point": result["prediction_point"],
                     "outcome_end": result["outcome_end"], "label": result["label"],
                     "switched": result["switched"], "reason": result["reason"],
                     "adoption_known": info, **pilot.features(df, result)})
        k += 1
    if not rows:
        return pd.DataFrame(), "Not enough history after the start of sustained use for one window pair."
    return pd.DataFrame(rows), ""


# Main program
def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Rolling prediction points over downloaded repositories")
    parser.add_argument("--out", default="output", help="pilot.py output folder")
    parser.add_argument("--repos", nargs="+", help="only these owner/name repositories")
    parser.add_argument("--step", type=int, default=30, help="days between window start dates")
    parser.add_argument("--reviewer", default=pilot.DEFAULT_REVIEWER)
    parser.add_argument("--samples", default="samples.csv")
    args = parser.parse_args()

    # Repository folders to process
    dirs = sorted(d for d in Path(args.out).iterdir() if d.is_dir())
    if args.repos:
        wanted = {r.replace("/", "__") for r in args.repos}
        dirs = [d for d in dirs if d.name in wanted]

    # Windows of each repository
    all_samples, overview = [], []
    for repo_dir in dirs:
        raw = load_raw(repo_dir)
        if raw is None:
            continue
        repo = raw["repo"]["name_with_owner"]
        df = pilot.build_pr_table(raw, args.reviewer)
        samples, note = rolling_samples(df, pilot.parse_time(raw["fetched_at"]), raw.get("hit_cap", False), args.step)
        counts = samples["label"].value_counts() if not samples.empty else pd.Series(dtype=int)
        overview.append({"repo": repo, "windows": len(samples), **{l: int(counts.get(l, 0)) for l in LABELLED},
                         "note": note})
        print(f"{repo}: {len(samples)} windows, "
              + ", ".join(f"{l} {int(counts.get(l, 0))}" for l in LABELLED) + (f"  ({note})" if note else ""))
        if not samples.empty:
            samples.to_csv(repo_dir / "rolling.csv", index=False)
            all_samples.append(samples.assign(repo=repo))

    # Save all windows in one file and report the labels
    if all_samples:
        out = pd.concat(all_samples)
        out = out[["repo"] + [c for c in out.columns if c != "repo"]]
        out.to_csv(args.samples, index=False)
        used = out[out["label"].isin(LABELLED)]
        print(f"\n{len(out)} windows in {args.samples}; {len(used)} labelled "
              f"({', '.join(f'{l} {int((used.label == l).sum())}' for l in LABELLED)}).")
        print(f"Repositories with at least one Discontinued window: "
              f"{used[used.label == 'Discontinued'].repo.nunique()} of {out.repo.nunique()}")


if __name__ == "__main__":
    main()
