# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Take CodeRabbit's review activity per repository from the CodAGE dataset. CodAGE
#             (Ghaleb, 2026, https://huggingface.co/datasets/taher-ghaleb/CodAGE) lists GitHub
#             events by AI coding agents, mined from GH Archive (2024-01-01 to 2026-04-15). This
#             script replaces the slow, sampled search in find_repos.py.
# How-to-run: python codage_coderabbit.py                both stages
#             python codage_coderabbit.py --summarize    stage 2 only, from the saved files
# Command line parameters:
#     --out-dir   - where to save the extracted files (default data/codage)
#     --source    - folder holding CodAGE's Parquet files (default the Hugging Face dataset)
#     --summarize - only rebuild the CSVs from the saved files
# Output files (in --out-dir):
#     coderabbit_<event>.parquet - CodeRabbit's rows for each event type (stage 1)
#     coderabbit_monthly.csv     - one row per repository per month: reviews, review comments,
#                                  conversation comments and DISTINCT PRs CodeRabbit touched
#     coderabbit_repos.csv       - one row per repository: first and last active month, active
#                                  months, PRs touched, months of silence before the end of the data
# Notes:
#     Stage 1 (extract) needs internet and runs once. For each of the 3 event types where
#     CodeRabbit reviews pull requests, DuckDB reads ONLY four columns of the online Parquet file
#     (repo, time, account, PR number) and keeps only CodeRabbit's rows. Each result is saved as a
#     local Parquet file before the next one starts, so a dropped connection never means starting
#     over: rerunning skips files that are already saved.
#     Stage 2 (summarize) works offline and takes seconds. Repositories whose NAME looks like a
#     GitHub access token are dropped (someone named a public repository after a token; GitHub's
#     push protection blocks publishing it again).
# Dependencies (pip install -r requirements.txt):
#     duckdb   - reads the online Parquet files and runs the SQL
#     pandas   - data tables
# Standard libraries required:
#     argparse - command line parameters
#     os       - renames a finished file
#     pathlib  - file paths

import argparse
import os
from pathlib import Path

import duckdb
import pandas as pd

# Where CodAGE is, and where its data ends
SOURCE = "hf://datasets/taher-ghaleb/CodAGE/Data"   # one Parquet file per event type
DATA_END = "2026-04"                                 # CodAGE snapshot ends 2026-04-15
# CodeRabbit's bot accounts (CodAGE's own login signals). Matching the exact login is more precise
# than CodAGE's agent_type label, which is a candidate attribution with expected false positives
LOGINS = ["coderabbitai[bot]", "coderabbit[bot]"]
# GitHub's token formats: ghp_/gho_/ghu_/ghs_/ghr_ + 36 letters or digits (classic tokens), and
# github_pat_ + a long string (fine-grained tokens). A normal repository name does not look like this
TOKEN_PATTERN = r"(gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})"

# Event type -> (short name used in outputs, column holding the PR number)
EVENTS = {
    "PullRequestReviewEvent": ("review", '"pull_request.number"'),            # submitted a review
    "PullRequestReviewCommentEvent": ("review_comment", '"pull_request.number"'),  # comment on a code line
    "IssueCommentEvent": ("conversation_comment", '"issue.number"'),         # comment in the PR conversation
}


# Stage 1 -- extract CodeRabbit rows, one event type at a time


# Function: extract
# Purpose:  Read one event type's Parquet file, keep only CodeRabbit's rows and the four columns
#           we need, and save them as a local Parquet file. Skips an event type that is already
#           saved.
#
# Parameters:
#     @param con        - DuckDB connection
#     @param event      - CodAGE event type, such as "PullRequestReviewEvent"
#     @param number_col - column holding the PR number for this event type
#     @param source     - folder holding CodAGE's Parquet files
#     @param out_dir    - folder to save the extracted file in
def extract(con, event, number_col, source, out_dir):
    target = out_dir / f"coderabbit_{event}.parquet"
    if target.exists():
        print(f"  {event}: already saved, skipping")
        return
    logins = ", ".join(f"'{login}'" for login in LOGINS)
    part = target.with_suffix(".part")                  # written first, renamed when complete
    con.sql(f"""
        COPY (
            SELECT repo_name, created_at, actor_login,{number_col} AS pr_number
            FROM '{source}/{event}.parquet'
            WHERE actor_login IN ({logins})
        ) TO '{part}' (FORMAT parquet)
    """)
    os.replace(part, target)                             # only a complete file gets the real name
    rows = con.sql(f"SELECT count(*) FROM '{target}'").fetchall()[0][0]
    print(f"  {event}: {rows:,} CodeRabbit rows saved")


# Stage 2 -- monthly activity per repository, and one summary row per repository


# Function: summarize
# Purpose:  Combine the saved event files, drop repositories whose name looks like a GitHub
#           token, and save the monthly activity and the summary per repository as CSV files.
#
# Parameters:
#     @param con     - DuckDB connection
#     @param out_dir - folder holding the extracted files, where the CSVs are saved
#
# @return a tuple (monthly activity, summary per repository)
def summarize(con, out_dir):
    parts = []
    for event, (kind, _) in EVENTS.items():
        path = out_dir / f"coderabbit_{event}.parquet"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run without --summarize first.")
        # created_at is an ISO 8601 text like 2025-03-14T09:12:00Z, so its first 7 characters are
        # the month. Taking them as text avoids time-zone parsing
        parts.append(f"SELECT repo_name, substr(created_at, 1, 7) AS month, pr_number, "
                     f"'{kind}' AS kind FROM '{path}'")
    con.sql("CREATE OR REPLACE TEMP VIEW all_activity AS " + " UNION ALL ".join(parts))
    # Drop repositories whose name contains something shaped like a GitHub token, so the CSVs
    # never republish what may be someone's working credential
    dropped = con.sql(f"SELECT count(DISTINCT repo_name) FROM all_activity "
                      f"WHERE regexp_matches(repo_name, '{TOKEN_PATTERN}')").fetchall()[0][0]
    con.sql(f"CREATE OR REPLACE TEMP VIEW activity AS SELECT * FROM all_activity "
            f"WHERE NOT regexp_matches(repo_name, '{TOKEN_PATTERN}')")
    if dropped:
        print(f"Dropped {dropped} repositories whose name looks like a GitHub access token.")

    # Activity per repository and month
    monthly = con.sql("""
        SELECT repo_name AS repo,
               month,
               count(*) FILTER (WHERE kind = 'review')               AS reviews,
               count(*) FILTER (WHERE kind = 'review_comment')       AS review_comments,
               count(*) FILTER (WHERE kind = 'conversation_comment') AS conversation_comments,
               -- PRs with a review or a code-line comment: certainly pull requests
               count(DISTINCT pr_number) FILTER (WHERE kind <> 'conversation_comment') AS reviewed_prs,
               -- adds numbers that only got a conversation comment (almost always PRs, but an
               -- issue comment by CodeRabbit would also be counted here)
               count(DISTINCT pr_number)                             AS touched_numbers
        FROM activity
        GROUP BY repo_name, month
        ORDER BY repo_name, month
    """).df()
    monthly.to_csv(out_dir / "coderabbit_monthly.csv", index=False)

    # Distinct PRs over the WHOLE history: summing monthly counts would count a PR reviewed in two
    # different months twice
    totals = con.sql("""
        SELECT repo_name AS repo,
               count(DISTINCT pr_number) FILTER (WHERE kind <> 'conversation_comment') AS reviewed_prs
        FROM activity GROUP BY repo_name
    """).df()
    repos = repo_summary(monthly, totals)
    repos.to_csv(out_dir / "coderabbit_repos.csv", index=False)
    print(f"\n{len(repos):,} repositories with CodeRabbit activity, {len(monthly):,} repository-months.")
    print(f"Saved {out_dir / 'coderabbit_monthly.csv'} and {out_dir / 'coderabbit_repos.csv'}")
    return monthly, repos


# Function: repo_summary
# Purpose:  Build one summary row per repository from the monthly activity: first and last
#           active month, active months, reviews, reviewed PRs and months of silence at the end
#           of the data. Pure function (pandas only), tested in test_codage_coderabbit.py.
#
# Parameters:
#     @param monthly  - activity per repository and month
#     @param totals   - distinct reviewed PRs per repository over the whole history
#     @param data_end - last month of CodAGE data ("YYYY-MM")
#
# @return a DataFrame with one row per repository, largest first
def repo_summary(monthly, totals, data_end=DATA_END):
    months = pd.PeriodIndex(monthly["month"], freq="M")
    m = monthly.assign(period=months)
    out = m.groupby("repo").agg(
        first_month=("period", "min"),
        last_month=("period", "max"),
        active_months=("period", "nunique"),
        reviews=("reviews", "sum"),
    ).reset_index().merge(totals, on="repo", how="left")
    end = pd.Period(data_end, freq="M")
    # Whole months between the last active month and the end of the data. A long silence in a
    # repository that is still active elsewhere is what a Discontinued candidate looks like
    out["months_silent_at_end"] = [(end - last).n for last in out["last_month"]]
    out["first_month"] = out["first_month"].astype(str)
    out["last_month"] = out["last_month"].astype(str)
    return out.sort_values("reviewed_prs", ascending=False).reset_index(drop=True)


# Main program
def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="CodeRabbit activity per repository from CodAGE")
    parser.add_argument("--out-dir", default="data/codage", help="where to save the extracted files")
    parser.add_argument("--source", default=SOURCE, help="folder holding CodAGE's Parquet files")
    parser.add_argument("--summarize", action="store_true", help="only rebuild the CSVs from saved files")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    # Stage 1 (skipped with --summarize), then stage 2
    if not args.summarize:
        print(f"Extracting CodeRabbit rows from {args.source} ...")
        for event, (_, number_col) in EVENTS.items():
            extract(con, event, number_col, args.source, out_dir)
    summarize(con, out_dir)


if __name__ == "__main__":
    main()
