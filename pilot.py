# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Label ONE GitHub repository for the pilot study (Deliverable 2, Section 3.e). The
#             script:
#             1. downloads its pull requests (PRs) with their reviews and comments (GitHub GraphQL API)
#             2. finds AI reviewer activity using the rule in Section 3.c
#             3. marks eligible PRs using Section 4.b
#             4. applies the 90-day window labelling rules of Section 4.a, with the windows starting
#                at the beginning of SUSTAINED use (Deliverable 3, Section 4) rather than at the
#                very first review
#             5. computes the observation-window features of Section 4.c that the pilot can measure
#             6. saves a table of PRs, a monthly coverage chart and a text summary
# How-to-run: $env:GITHUB_TOKEN = "ghp_your_token_here"    (PowerShell; macOS/Linux: export GITHUB_TOKEN=...)
#             python pilot.py --repo owner/name
#             python pilot.py --repo owner/name --offline   reuse the saved download, no internet
# Command line parameters:
#     --repo     - repository as owner/name, e.g. NousResearch/hermes-agent (required)
#     --reviewer - reviewer login without [bot] (default coderabbitai)
#     --max-prs  - most PRs to download, newest first (default 1500)
#     --since    - also stop downloading once PRs are older than this date (YYYY-MM-DD)
#     --offline  - reuse <out>/<repo>/raw.json instead of downloading
#     --out      - output folder (default output)
# Output files (in <out>/<owner>__<name>/):
#     raw.json     - the downloaded data (lets --offline work without internet; --offline also
#                    reads a gzip-compressed raw.json.gz)
#     prs.csv      - one row per PR
#     coverage.png - monthly review coverage chart
#     summary.txt  - label, window dates and features
#     For a reviewer other than CodeRabbit the last three files get the reviewer as a suffix
#     (e.g. summary_greptile-apps.txt), so CodeRabbit results are never overwritten. raw.json is
#     shared: the downloaded PRs are the same whichever reviewer is analysed.
# Dependencies (pip install -r requirements.txt):
#     pandas     - data tables
#     requests   - GitHub GraphQL API calls
#     matplotlib - the coverage chart
# Standard libraries required:
#     argparse   - command line parameters
#     gzip       - reads a compressed raw.json.gz
#     json       - saves and loads raw.json
#     os         - environment variables
#     re         - finds skip notices in comments
#     sys        - stops the script on an error
#     time       - waits before a retry
#     datetime   - window dates and the data cut-off
#     pathlib    - file paths

import argparse
import gzip
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

import matplotlib
matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt


# Settings taken from Deliverable 2
WINDOW_DAYS = 90        # 4.a: observation window and outcome window are 90 days each
FINAL_DAYS = 30         # 4.a: "final 30 days" of the outcome window
MIN_ELIGIBLE_PRS = 10   # 4.a: both windows need at least 10 eligible PRs
MIN_COVERAGE = 0.5      # 4.a: reviewer reviewed at least half of eligible PRs in the observation window

# Deliverable 3, Section 4 (design changes)
MIN_MONTH_PRS = 5       # sustained use starts in the first calendar month with >= 5 eligible PRs ...
                        # ... of which the reviewer reviewed >= MIN_COVERAGE
SWITCH_MIN_PRS = 5      # another AI reviewer is "active" in a window if it reviewed >= 5 eligible PRs ...
SWITCH_MIN_SHARE = 0.2  # ... and >= 20% of the window's eligible PRs
DEFAULT_REVIEWER = "coderabbitai"

# 3.c: known AI reviewer accounts, compared without the "[bot]" suffix.
# Only the first two are named in Deliverable 2; the rest are candidates to verify in the pilot
KNOWN_AI_REVIEWERS = {
    "coderabbitai": "CodeRabbit",
    "copilot-pull-request-reviewer": "GitHub Copilot code review",
    "gemini-code-assist": "Gemini Code Assist (candidate)",
    "sourcery-ai": "Sourcery (candidate)",
    "greptile-apps": "Greptile (candidate)",
}

# 4.a: a "skip notice" means the tool is installed but chose not to review.
# These phrases were a first guess, to be checked against real CodeRabbit comments
SKIP_PATTERNS = [r"review skipped", r"rate limit exceeded"]

# GitHub GraphQL API address and page size
GRAPHQL_URL = "https://api.github.com/graphql"
PAGE_SIZE = 25  # PRs per request (small pages keep each request well under GitHub's limits)

# One page of PRs, newest first, with their first 30 reviews and first 40 comments
QUERY = """
query($owner: String!, $name: String!, $cursor: String, $pageSize: Int!) {
  repository(owner: $owner, name: $name) {
    nameWithOwner
    isFork
    isArchived
    defaultBranchRef { name }
    pullRequests(first: $pageSize, after: $cursor, orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        createdAt
        isDraft
        baseRefName
        author { login __typename }
        reviews(first: 30) {
          nodes { author { login __typename } submittedAt state comments { totalCount } }
        }
        comments(first: 40) {
          nodes { author { login __typename } createdAt body }
        }
      }
    }
  }
}
"""


# Step 1 -- download


# Function: fetch_repo
# Purpose:  Download up to max_prs PRs (newest first) with their reviews and comments. With
#           since, the download also stops once the PRs reach back before that date. since is
#           used for the CodAGE pairs, whose adoption month is known: a repository that kept
#           getting PRs after it stopped using the reviewer is still downloaded back to its
#           adoption, which a fixed --max-prs could miss. Either way the history is cut, so
#           hit_cap is True and label_pair still reports "Adoption not reached" if sustained use
#           already holds in the oldest downloaded month.
#
# Parameters:
#     @param owner   - repository owner
#     @param name    - repository name
#     @param token   - GitHub access token
#     @param max_prs - most PRs to download
#     @param since   - "YYYY-MM-DD" date to download back to (optional)
#
# @return a dict with the repository details, download time, whether the history was cut, and the PRs
def fetch_repo(owner, name, token, max_prs, since=None):
    headers = {"Authorization": f"bearer {token}"}
    prs, cursor, repo_info, hit_cap, stopped_at = [], None, None, False, None

    # One page per request until the history ends or a limit is reached
    while True:
        variables = {"owner": owner, "name": name, "cursor": cursor, "pageSize": PAGE_SIZE}
        data = None
        for attempt in range(3):  # GitHub sometimes returns a temporary 502; retry a few times
            resp = requests.post(GRAPHQL_URL, json={"query": QUERY, "variables": variables},
                                 headers=headers, timeout=60)
            if resp.status_code == 200:
                data = resp.json()
                break
            if resp.status_code == 401:
                sys.exit("GitHub rejected the token (401). Check GITHUB_TOKEN.")
            print(f"  GitHub returned {resp.status_code}, retrying ...")
            time.sleep(5 * (attempt + 1))
        if data is None:
            sys.exit("Could not download data from GitHub after 3 attempts.")
        if data.get("errors"):
            sys.exit(f"GitHub API error: {data['errors'][0].get('message')}")

        # Repository details and this page of PRs
        repo = data["data"]["repository"]
        if repo is None:
            sys.exit(f"Repository {owner}/{name} not found or not public.")
        repo_info = {
            "name_with_owner": repo["nameWithOwner"],
            "is_fork": repo["isFork"],
            "is_archived": repo["isArchived"],
            "default_branch": (repo["defaultBranchRef"] or {}).get("name"),
        }
        conn = repo["pullRequests"]
        prs.extend(conn["nodes"])
        print(f"  downloaded {len(prs)} PRs ...")

        if not conn["pageInfo"]["hasNextPage"]:
            break                                      # the whole history: nothing was cut
        # createdAt looks like 2025-03-14T09:12:00Z, so comparing it as text with "YYYY-MM-DD" works
        if since and prs and prs[-1]["createdAt"] < since:
            hit_cap, stopped_at = True, "since"
            break
        if len(prs) >= max_prs:
            hit_cap, stopped_at = True, "max_prs"
            break
        cursor = conn["pageInfo"]["endCursor"]

    return {
        "repo": repo_info,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "hit_cap": hit_cap,
        "since": since,
        "stopped_at": stopped_at,
        "pull_requests": prs[:max_prs],
    }


# Step 2 -- find AI reviewer activity (Section 3.c)


# Function: parse_time
# Purpose:  Turn a GitHub time such as 2026-03-01T12:00:00Z into a datetime. Older Pythons need
#           +00:00 instead of Z.
#
# Parameters:
#     @param text - the time as GitHub writes it
#
# @return the time as a datetime in UTC
def parse_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


# Function: account
# Purpose:  Read the login and account type of a PR, review or comment author.
#
# Parameters:
#     @param author - author data from GitHub (None for a deleted account)
#
# @return a tuple (login in lower case without [bot], True if the account is a bot)
def account(author):
    if not author:
        return None, False
    login = author["login"].lower()
    if login.endswith("[bot]"):
        login = login[: -len("[bot]")]
    return login, author.get("__typename") == "Bot"


# Function: ai_events
# Purpose:  Find every event on a PR that passes the 3.c rule: a Bot account, a known AI reviewer,
#           and a review or comment. Comments matching SKIP_PATTERNS are marked as skip notices.
#
# Parameters:
#     @param pr - one PR from the download
#
# @return a list of events, each with the login, time, skip flag and number of comments
def ai_events(pr):
    events = []
    # Submitted reviews
    for review in pr["reviews"]["nodes"]:
        login, is_bot = account(review["author"])
        if is_bot and login in KNOWN_AI_REVIEWERS and review.get("submittedAt"):
            events.append({"login": login, "time": parse_time(review["submittedAt"]),
                           "skip": False, "comments": 1 + review["comments"]["totalCount"]})
    # Comments in the PR conversation, which may be skip notices
    for comment in pr["comments"]["nodes"]:
        login, is_bot = account(comment["author"])
        if is_bot and login in KNOWN_AI_REVIEWERS:
            body = comment.get("body") or ""
            skip = any(re.search(p, body, re.IGNORECASE) for p in SKIP_PATTERNS)
            events.append({"login": login, "time": parse_time(comment["createdAt"]),
                           "skip": skip, "comments": 0 if skip else 1})
    return events


# Step 3 -- one row per PR, with eligibility (Section 4.b)


# Function: build_pr_table
# Purpose:  Build one row per PR: whether it is eligible (not a draft, not by a bot, targets the
#           default branch), whether the reviewer reviewed it, its comments, and other AI reviewers.
#
# Parameters:
#     @param raw      - the downloaded data from fetch_repo (or raw.json)
#     @param reviewer - reviewer login without [bot]
#
# @return a DataFrame with one row per PR, oldest first
def build_pr_table(raw, reviewer):
    default_branch = raw["repo"]["default_branch"]
    rows = []
    for pr in raw["pull_requests"]:
        author, author_is_bot = account(pr["author"])
        events = ai_events(pr)
        real = [e for e in events if not e["skip"]]          # actual reviews/comments
        target_real = [e for e in real if e["login"] == reviewer]
        target_skip = [e for e in events if e["login"] == reviewer and e["skip"]]

        # Reasons a PR is not eligible
        reasons = []
        if pr["isDraft"]:
            reasons.append("draft")  # note: API only shows the current draft state
        if author_is_bot:
            reasons.append("bot author")
        if pr["baseRefName"] != default_branch:
            reasons.append("not default branch")

        rows.append({
            "number": pr["number"],
            "created_at": parse_time(pr["createdAt"]),
            "author": author,
            "eligible": not reasons,
            "ineligible_reason": ", ".join(reasons),
            "reviewed": bool(target_real),
            "skip_only": bool(target_skip) and not target_real,
            "reviewer_comments": sum(e["comments"] for e in target_real),
            "first_event": min((e["time"] for e in target_real), default=None),
            "last_event": max((e["time"] for e in target_real), default=None),
            "other_ai_reviewers": ";".join(sorted({e["login"] for e in real if e["login"] != reviewer})),
            # (time, comments) of each review by the target reviewer; used so that features only
            # count reviews that happened BEFORE the prediction point (no data leakage)
            "_events": [(e["time"], e["comments"]) for e in target_real],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("created_at").reset_index(drop=True)


# Step 4 -- windows and label (Section 4.a)


# Function: others_active
# Purpose:  Find the other AI reviewers that reviewed at least one of these PRs.
#
# Parameters:
#     @param prs - rows of the PR table
#
# @return a set of reviewer logins
def others_active(prs):
    found = set()
    for value in prs["other_ai_reviewers"]:
        if value:
            found.update(value.split(";"))
    return found


# Function: active_reviewers
# Purpose:  Find the other AI reviewers that are active on these PRs: they reviewed at least
#           SWITCH_MIN_PRS of them and at least SWITCH_MIN_SHARE of them.
#
# Parameters:
#     @param prs - rows of the PR table (one window)
#
# @return a set of reviewer logins
def active_reviewers(prs):
    counts = {}
    for value in prs["other_ai_reviewers"]:
        for login in (value.split(";") if value else []):
            counts[login] = counts.get(login, 0) + 1
    return {login for login, n in counts.items()
            if n >= SWITCH_MIN_PRS and n >= SWITCH_MIN_SHARE * len(prs)}


# Function: sustained_start
# Purpose:  Find the first calendar month in which the reviewer reviewed at least MIN_COVERAGE of
#           at least MIN_MONTH_PRS eligible PRs (the start of sustained use).
#
# Parameters:
#     @param df - the PR table
#
# @return a tuple (first sustained month or None, first month of data or None)
def sustained_start(df):
    table = monthly_coverage(df)
    if table.empty:
        return None, None
    sustained = table[(table["eligible_prs"] >= MIN_MONTH_PRS) & (table["coverage"] >= MIN_COVERAGE)]
    return (sustained.index.min() if len(sustained) else None), table.index.min()


# Function: reviewed_before
# Purpose:  Mark each PR that the reviewer had reviewed before a given time.
#
# Parameters:
#     @param prs  - rows of the PR table
#     @param when - the time
#
# @return a Series of True or False, one per PR
def reviewed_before(prs, when):
    return prs["_events"].apply(lambda events: any(t < when for t, _ in events))


# Function: label_pair
# Purpose:  Apply the 4.a rules to the repository's one observation/outcome pair, placed at the
#           start of sustained use. PRs are placed in a window by their creation date (4.b:
#           "opened within the window").
#
# Parameters:
#     @param df      - the PR table
#     @param cutoff  - data cut-off (the download time)
#     @param hit_cap - True if the download stopped before the start of the history
#
# @return a dict with the label, the reason and the window dates
def label_pair(df, cutoff, hit_cap=False):
    result = {"label": None, "reason": "", "first_review": None, "adoption": None,
              "prediction_point": None, "outcome_end": None, "switched": None}
    if df.empty or not df["reviewed"].any():
        result.update(label="No activity", reason="The reviewer never reviewed a PR in the downloaded data.")
        return result
    result["first_review"] = df["first_event"].dropna().min()   # first observed review (reported only)

    # Deliverable 3 design change: the windows start at the beginning of SUSTAINED use, not at the
    # first review, so a low-use trial period (novu in 2025) does not hide a later discontinuation
    month, first_month = sustained_start(df)
    if month is None:
        result.update(label="Not included",
                      reason=f"The reviewer never reached sustained use (>= {MIN_COVERAGE:.0%} of "
                             f">= {MIN_MONTH_PRS} eligible PRs in a calendar month).")
        return result

    # If the download stopped early (--max-prs) and sustained use already holds in the first downloaded
    # month, it may have started earlier than the data, so the windows cannot be placed
    if hit_cap and month == first_month:
        result.update(label="Adoption not reached",
                      reason="Sustained use already holds in the oldest downloaded month, so it may have "
                             "started earlier. Rerun with a larger --max-prs.")
        return result

    return label_window(df, first_review_in(df, month), cutoff, result)


# Function: first_review_in
# Purpose:  Find the first review of an eligible PR created in a calendar month (used for the
#           start of sustained use).
#
# Parameters:
#     @param df    - the PR table
#     @param month - the calendar month (pandas Period)
#
# @return the time of the first review
def first_review_in(df, month):
    eligible = df[df["eligible"]]
    in_month = eligible[eligible["created_at"].dt.tz_convert(None).dt.to_period("M") == month]
    return in_month["first_event"].dropna().min()


# Function: label_window
# Purpose:  Apply the 4.a rules to ONE observation/outcome pair whose observation window starts
#           at adoption: the inclusion rules, the switching attribute, then the label. label_pair
#           uses it once per repository; rolling.py uses it at many start dates.
#
# Parameters:
#     @param df       - the PR table
#     @param adoption - start of the observation window
#     @param cutoff   - data cut-off (the download time)
#     @param result   - dict to fill in (a new one when not given)
#
# @return the dict with the label, the reason, the window dates and the switching attribute
def label_window(df, adoption, cutoff, result=None):
    if result is None:
        result = {"label": None, "reason": "", "first_review": None, "adoption": None,
                  "prediction_point": None, "outcome_end": None, "switched": None}
    # Window dates
    prediction_point = adoption + timedelta(days=WINDOW_DAYS)
    outcome_end = prediction_point + timedelta(days=WINDOW_DAYS)
    final_start = outcome_end - timedelta(days=FINAL_DAYS)
    result.update(adoption=adoption, prediction_point=prediction_point, outcome_end=outcome_end)

    # Eligible PRs in the observation window, the outcome window and its final 30 days
    eligible = df[df["eligible"]]
    obs = eligible[(eligible["created_at"] >= adoption) & (eligible["created_at"] < prediction_point)]
    out = eligible[(eligible["created_at"] >= prediction_point) & (eligible["created_at"] < outcome_end)]
    final = out[out["created_at"] >= final_start]

    # Inclusion rules
    if outcome_end > cutoff:
        result.update(label="Not yet labelled",
                      reason=f"Outcome window ends {outcome_end:%Y-%m-%d}, after the data cut-off {cutoff:%Y-%m-%d}.")
        return result
    if len(obs) < MIN_ELIGIBLE_PRS or len(out) < MIN_ELIGIBLE_PRS:
        result.update(label="Not included",
                      reason=f"Needs >= {MIN_ELIGIBLE_PRS} eligible PRs per window "
                             f"(observation {len(obs)}, outcome {len(out)}).")
        return result
    coverage = reviewed_before(obs, prediction_point).mean()
    if coverage < MIN_COVERAGE:
        result.update(label="Not included",
                      reason=f"Observation coverage {coverage:.0%} is below {MIN_COVERAGE:.0%}.")
        return result

    # Switching (separate attribute): another AI reviewer active in the outcome window but not in the
    # observation window; "active" = >= SWITCH_MIN_PRS PRs and >= SWITCH_MIN_SHARE of the window's PRs
    new_reviewers = active_reviewers(out) - active_reviewers(obs)
    result["switched"] = int(bool(new_reviewers))

    # Labels (Excluded is checked first so a pair cannot be both Excluded and Discontinued)
    if final.empty:
        result.update(label="Excluded", reason="No eligible PRs in the final 30 days of the outcome window.")
    elif not out["reviewed"].any():
        if out["skip_only"].any():
            result.update(label="Not labelled",
                          reason="Only skip notices in the outcome window: the tool is still installed.")
        else:
            result.update(label="Discontinued", reason="No reviews on any eligible PR in the outcome window.")
    elif final["reviewed"].any():
        result.update(label="Continued", reason="At least one review in the final 30 days.")
    else:
        result.update(label="Transitional", reason="Reviews early in the outcome window but none in the final 30 days.")
    if new_reviewers:
        result["reason"] += f" New AI reviewer(s) in the outcome window: {', '.join(sorted(new_reviewers))}."
    return result


# Step 5 -- observation-window features (Section 4.c, the ones the pilot can measure)


# Function: features
# Purpose:  Compute the observation-window features: PR count and trend, review coverage and its
#           trend, comments per reviewed PR, skipped reviews, days since the last review, other AI
#           reviewers and contributors. Only reviews before the prediction point count.
#
# Parameters:
#     @param df     - the PR table
#     @param result - the dict from label_window or label_pair
#
# @return a dict of feature values (empty when there is no window)
def features(df, result):
    if result["adoption"] is None:
        return {}
    adoption, pred = result["adoption"], result["prediction_point"]
    mid = adoption + timedelta(days=WINDOW_DAYS / 2)
    eligible = df[df["eligible"]]
    obs = eligible[(eligible["created_at"] >= adoption) & (eligible["created_at"] < pred)].copy()
    if obs.empty:   # possible for a rolling window placed over a gap in activity (rolling.py)
        return {"pr_count": 0, "pr_trend": 0, "review_coverage": None, "coverage_first_half": None,
                "coverage_second_half": None, "coverage_trend": None, "comments_per_reviewed_pr": None,
                "skipped_review_rate": None, "days_since_last_review": None, "other_ai_reviewers": 0,
                "contributors": 0}
    # Only reviews that happened before the prediction point count (no leakage from the future)
    obs["events_before"] = obs["_events"].apply(lambda events: [(t, c) for t, c in events if t < pred])
    obs["reviewed_before"] = obs["events_before"].apply(bool)
    first, second = obs[obs["created_at"] < mid], obs[obs["created_at"] >= mid]
    reviewed = obs[obs["reviewed_before"]]

    # Function: cov
    # Purpose:  Share of PRs reviewed before the prediction point.
    #
    # Parameters:
    #     @param part - rows of the observation window
    #
    # @return the share, rounded to 2 places, or None for no PRs
    def cov(part):
        return round(part["reviewed_before"].mean(), 2) if len(part) else None

    # Time of the last review, and comments per reviewed PR
    times = [t for events in reviewed["events_before"] for t, _ in events]
    last = max(times) if times else None
    comments = reviewed["events_before"].apply(lambda events: sum(c for _, c in events))
    return {
        "pr_count": len(obs),
        "pr_trend": len(second) - len(first),
        "review_coverage": cov(obs),
        "coverage_first_half": cov(first),
        "coverage_second_half": cov(second),
        "coverage_trend": round(cov(second) - cov(first), 2) if len(first) and len(second) else None,
        "comments_per_reviewed_pr": round(comments.mean(), 2) if len(reviewed) else None,
        "skipped_review_rate": round(obs["skip_only"].mean(), 2) if len(obs) else None,
        "days_since_last_review": round((pred - last).total_seconds() / 86400, 1) if last is not None else None,
        "other_ai_reviewers": len(others_active(obs)),
        "contributors": obs["author"].nunique(),
        # Not measured in the pilot: human reply rate, configuration edits
    }


# Step 6 -- outputs


# Function: monthly_coverage
# Purpose:  Count the eligible and reviewed PRs in each calendar month, and the share reviewed.
#
# Parameters:
#     @param df - the PR table
#
# @return a DataFrame with one row per month: eligible_prs, reviewed, coverage
def monthly_coverage(df):
    eligible = df[df["eligible"]].copy()
    eligible["month"] = eligible["created_at"].dt.tz_convert(None).dt.to_period("M")
    table = eligible.groupby("month").agg(eligible_prs=("number", "count"), reviewed=("reviewed", "sum"))
    table["coverage"] = table["reviewed"] / table["eligible_prs"]
    return table


# Function: draw_chart
# Purpose:  Draw the monthly eligible PRs as bars and the review coverage as a line, shade the
#           observation and outcome windows, and save the chart.
#
# Parameters:
#     @param df       - the PR table
#     @param result   - the dict from label_pair
#     @param repo     - repository name for the title
#     @param reviewer - reviewer login for the labels
#     @param path     - output image file path
#
# @return True if a chart was drawn, False when there are no eligible PRs
def draw_chart(df, result, repo, reviewer, path):
    table = monthly_coverage(df)
    if table.empty:
        return False
    months = table.index.to_timestamp() + pd.Timedelta(days=14)  # draw each month at its middle
    fig, ax_count = plt.subplots(figsize=(10, 4.5))
    ax_count.bar(months, table["eligible_prs"], width=20, color="#d9d9d9", label="Eligible PRs")
    ax_count.set_ylabel("Eligible PRs per month")
    # Coverage on a second axis
    ax_cov = ax_count.twinx()
    ax_cov.plot(months, table["coverage"], marker="o", color="#1f77b4", label="Review coverage")
    ax_cov.set_ylim(0, 1.05)
    ax_cov.set_ylabel(f"Share reviewed by {reviewer}")

    # Shade the two windows
    if result["adoption"] is not None:
        start = result["adoption"].replace(tzinfo=None)
        pred = result["prediction_point"].replace(tzinfo=None)
        end = result["outcome_end"].replace(tzinfo=None)
        ax_cov.axvspan(start, pred, color="#2ca02c", alpha=0.15,
                       label=f"Observation window (features)  {start:%Y-%m-%d} to {pred:%Y-%m-%d}")
        ax_cov.axvspan(pred, end, color="#ff7f0e", alpha=0.15,
                       label=f"Outcome window (label)  {pred:%Y-%m-%d} to {end:%Y-%m-%d}")

    # One legend for both axes
    lines = ax_count.get_legend_handles_labels()
    spans = ax_cov.get_legend_handles_labels()
    ax_cov.legend(lines[0] + spans[0], lines[1] + spans[1], loc="lower right", fontsize=8)
    ax_count.set_title(f"{reviewer} review coverage in {repo}  -  label: {result['label']}")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# Function: write_summary
# Purpose:  Write the label, reason, window dates, features and any warnings to summary.txt.
#
# Parameters:
#     @param path     - output text file path
#     @param raw      - the downloaded data
#     @param df       - the PR table
#     @param result   - the dict from label_pair
#     @param feats    - the dict from features
#     @param reviewer - reviewer login without [bot]
#
# @return the summary text
def write_summary(path, raw, df, result, feats, reviewer):
    # Function: fmt
    # Purpose:  Show a date as YYYY-MM-DD and leave any other value as it is.
    #
    # Parameters:
    #     @param value - the value to show
    #
    # @return the value to write
    def fmt(value):
        return value.strftime("%Y-%m-%d") if hasattr(value, "strftime") else value

    lines = [
        f"Repository:        {raw['repo']['name_with_owner']}",
        f"Reviewer:          {reviewer} ({KNOWN_AI_REVIEWERS.get(reviewer, 'unknown')})",
        f"Data cut-off:      {raw['fetched_at'][:10]}",
    ]
    if raw.get("since"):
        lines.append(f"Downloaded since:  {raw['since']}")
    lines += [
        f"PRs downloaded:    {len(df)}  (eligible: {int(df['eligible'].sum()) if len(df) else 0})",
        f"PRs reviewed:      {int(df['reviewed'].sum()) if len(df) else 0}",
        "",
        f"LABEL:             {result['label']}",
        f"Reason:            {result['reason']}",
        f"Switched:          {result['switched']}",
        f"First review:      {fmt(result['first_review'])}",
        f"Adoption:          {fmt(result['adoption'])}"
        + ("  (start of sustained use)" if result["adoption"] is not None else ""),
        f"Prediction point:  {fmt(result['prediction_point'])}",
        f"Outcome window end:{' '}{fmt(result['outcome_end'])}",
        "",
        "Observation-window features (Section 4.c):",
    ]
    lines += [f"  {key:26s} {value}" for key, value in feats.items()]
    # Warnings about a cut history or a repository Section 4.b would exclude
    warnings = []
    if raw.get("hit_cap"):
        where = f"--since {raw['since']}" if raw.get("stopped_at") == "since" else "--max-prs"
        warnings.append(f"Download stopped at {where}; reviews on PRs older than the oldest downloaded "
                        "PR are not seen, so 'First review' may be earlier.")
    if raw["repo"]["is_fork"] or raw["repo"]["is_archived"]:
        warnings.append("Repository is a fork or archived; Section 4.b would exclude it.")
    if warnings:
        lines += ["", "Warnings:"] + [f"  - {w}" for w in warnings]
    text = "\n".join(lines)
    Path(path).write_text(text + "\n", encoding="utf-8")
    return text


# Main program
def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="COIS-3060H pilot: AI reviewer activity in one repository")
    parser.add_argument("--repo", required=True, help="owner/name, e.g. NousResearch/hermes-agent")
    parser.add_argument("--reviewer", default=DEFAULT_REVIEWER, help="reviewer login without [bot]")
    parser.add_argument("--max-prs", type=int, default=1500, help="maximum PRs to download (newest first)")
    parser.add_argument("--since", help="also stop downloading once PRs are older than this date (YYYY-MM-DD)")
    parser.add_argument("--offline", action="store_true", help="reuse output/<repo>/raw.json instead of downloading")
    parser.add_argument("--out", default="output", help="output folder")
    args = parser.parse_args()

    # Check the arguments and build the output paths
    if "/" not in args.repo:
        sys.exit("--repo must look like owner/name")
    if args.since:
        try:
            datetime.strptime(args.since, "%Y-%m-%d")
        except ValueError:
            sys.exit("--since must look like YYYY-MM-DD")
    owner, name = args.repo.split("/", 1)
    reviewer = args.reviewer.lower().replace("[bot]", "")
    out_dir = Path(args.out) / f"{owner}__{name}"
    raw_path = out_dir / "raw.json"

    # Load the saved download, or download now
    if args.offline:
        gz_path = out_dir / "raw.json.gz"   # compressed copy, as stored in the GitHub repository
        if raw_path.exists():
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            print(f"Using saved data from {raw_path}")
        elif gz_path.exists():
            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                raw = json.load(f)
            print(f"Using saved data from {gz_path}")
        else:
            sys.exit(f"No saved data at {raw_path}. Run once without --offline first.")
    else:
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            sys.exit('Set a token first, e.g. in PowerShell:  $env:GITHUB_TOKEN = "ghp_..."')
        print(f"Downloading PRs from {args.repo} ...")
        raw = fetch_repo(owner, name, token, args.max_prs, args.since)
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(json.dumps(raw), encoding="utf-8")

    # PR table, label and features
    df = build_pr_table(raw, reviewer)
    cutoff = parse_time(raw["fetched_at"])
    result = label_pair(df, cutoff, raw.get("hit_cap", False))
    feats = features(df, result)

    # Save the outputs
    suffix = "" if reviewer == DEFAULT_REVIEWER else f"_{reviewer}"   # never overwrite CodeRabbit results
    if not df.empty:
        df.drop(columns=["_events"]).to_csv(out_dir / f"prs{suffix}.csv", index=False)
        draw_chart(df, result, raw["repo"]["name_with_owner"], reviewer, out_dir / f"coverage{suffix}.png")
    print()
    print(write_summary(out_dir / f"summary{suffix}.txt", raw, df, result, feats, reviewer))
    print(f"\nFiles saved in {out_dir}")


if __name__ == "__main__":
    main()
