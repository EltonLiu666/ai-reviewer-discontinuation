# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Find candidate repositories for pilot.py with GitHub search (used for the pilot; the
#             final data came from CodAGE through codage_coderabbit.py instead).
#             Step 1 (discover) samples pull requests that the AI reviewer commented on, spread
#             over a date range, and counts how often each repository appears.
#             Step 2 (screen) uses cheap GitHub search counts on each repository seen often enough
#             to decide whether a full pilot.py download is worth it: not a fork and not archived
#             (Deliverable 2, 4.b), reviewer first seen early enough that both 90-day windows can
#             have ended (4.a), and enough reviewed PRs to fill two windows. It also flags
#             repositories where the reviewer seems to have STOPPED (Discontinued candidates), the
#             rare class the study needs most.
# How-to-run: export GITHUB_TOKEN=ghp_...   (macOS/Linux; PowerShell: $env:GITHUB_TOKEN = "ghp_...")
#             python find_repos.py --start 2024-01-01 --samples 30
#             A second search (other days, smaller repositories, nothing screened before):
#             python find_repos.py --start 2024-01-16 --samples 40 --min-hits 2 --skip candidates.csv --out candidates_2.csv
# Command line parameters:
#     --reviewer  - reviewer app name without [bot] (default coderabbitai)
#     --start     - first day to sample, YYYY-MM-DD (default 2024-01-01)
#     --end       - last day to sample (default 180 days before today)
#     --samples   - number of days to sample (default 30)
#     --pages     - pages of 100 PRs per sampled day, at most 10 (default 3)
#     --min-hits  - fewest sampled PRs for a repository to be screened (default 3)
#     --max-repos - most repositories to screen (default 150)
#     --out       - output file (default candidates.csv)
#     --skip      - candidates files whose repositories are not screened again
# Output files:
#     candidates.csv - one row per screened repository, saved after every repository so an
#                      interrupted run keeps its results
# Notes:
#     All counts are approximations from GitHub search (see docs/USAGE.md, "Finding repositories").
#     pilot.py does the exact labelling; this script only picks what to download, and gives the
#     --max-prs needed to reach the reviewer's first review.
# Dependencies (pip install -r requirements.txt):
#     pandas      - data tables
#     requests    - GitHub REST API calls
# Standard libraries required:
#     argparse    - command line parameters
#     os          - environment variables and file paths
#     sys         - stops the script on an error
#     time        - pacing and waiting for rate limits
#     collections - Counter for sampled PRs per repository
#     datetime    - dates of the sampled days and the windows

import argparse
import os
import sys
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

# GitHub API address, and the rules shared with pilot.py
API = "https://api.github.com"
WINDOW_DAYS = 90          # same as pilot.py
MIN_PRS = 10              # same as pilot.py: eligible PRs needed in each window
GONE_DAYS = 90            # no reviewer activity for this long = Discontinued candidate
RECENT_DAYS = 30          # reviewer active in the last 30 days = still using
SEARCH_INTERVAL = 3.0     # starting seconds between searches (GitHub allows 30 per minute) ...
MAX_INTERVAL = 12.0       # ... slowed by 2 s after each burst-limit hit, up to this
# Common bot authors left out of PR counts (approximation of the 4.b bot-author rule)
BOT_AUTHORS = ["app/dependabot", "app/renovate", "app/github-actions", "app/pre-commit-ci"]

# One HTTP session for every request, with the token when there is one
session = requests.Session()
session.headers["Accept"] = "application/vnd.github+json"
if os.environ.get("GITHUB_TOKEN"):
    session.headers["Authorization"] = f"bearer {os.environ['GITHUB_TOKEN']}"
# Time of the last search and the current pace (lists so the functions can change them)
_last_search = [0.0]
_interval = [SEARCH_INTERVAL]   # current pace; grows when GitHub's burst (secondary) limit is hit


# GitHub REST helpers


# Function: get
# Purpose:  Send a GET request to the GitHub REST API, waiting and retrying when a rate limit is
#           hit. Searches are paced to stay under GitHub's limit. Stops the script on an access
#           error (a 401, or a 403 that is not a rate limit).
#
# Parameters:
#     @param path   - API path, such as "/repos/owner/name"
#     @param params - query parameters (optional)
#
# @return the JSON response, or None for a repository that is gone or a query GitHub rejects
def get(path, params=None):
    for attempt in range(6):
        if path.startswith("/search"):            # pace searches to stay under 30 per minute
            time.sleep(max(0.0, _last_search[0] + _interval[0] - time.time()))
            _last_search[0] = time.time()
        resp = session.get(API + path, params=params, timeout=60)
        if resp.status_code == 200:
            return resp.json()
        # Rate limited: wait as long as GitHub asks, then try again
        limited = (resp.headers.get("x-ratelimit-remaining") == "0" or "retry-after" in resp.headers
                   or "rate limit" in resp.text.lower())
        if resp.status_code in (403, 429) and limited:
            if "retry-after" in resp.headers:
                wait = int(resp.headers["retry-after"]) + 1
            elif resp.headers.get("x-ratelimit-remaining") == "0":
                wait = max(int(resp.headers.get("x-ratelimit-reset", time.time() + 60)) - time.time(), 0) + 1
            else:                                  # secondary (burst) limit: wait once, then go slower
                wait = 60
                _interval[0] = min(_interval[0] + 2, MAX_INTERVAL)
            print(f"  rate limited, waiting {wait:.0f}s (now {_interval[0]:.0f}s between searches) ...")
            time.sleep(wait)
            continue
        # Errors that retrying cannot fix
        if resp.status_code == 401:
            sys.exit("GitHub rejected the token (401). Check GITHUB_TOKEN.")
        if resp.status_code == 403:
            sys.exit(f"Access refused (403) for {path}: {resp.text[:200]}")
        if resp.status_code in (404, 410, 422, 451):
            return None
        # Other errors: wait a little longer each time and retry
        print(f"  GitHub returned {resp.status_code}, retrying ...")
        time.sleep(5 * (attempt + 1))
    sys.exit(f"Could not get {path} after several attempts.")


# Function: search
# Purpose:  Run a GitHub issue search (pull requests are issues to the search API).
#
# Parameters:
#     @param query    - GitHub search query
#     @param order    - "asc" or "desc" to sort by creation date (optional)
#     @param per_page - results per page
#     @param page     - page number
#
# @return the search result, or an empty result when GitHub rejects the query
def search(query, order=None, per_page=1, page=1):
    params = {"q": query, "per_page": per_page, "page": page}
    if order:
        params.update(sort="created", order=order)
    return get("/search/issues", params) or {"total_count": 0, "items": []}


# Function: count
# Purpose:  Count the results of a GitHub search without downloading them.
#
# Parameters:
#     @param query - GitHub search query
#
# @return the number of results
def count(query):
    return search(query)["total_count"]


# Function: day
# Purpose:  Format a date as "YYYY-MM-DD" for a search query.
#
# Parameters:
#     @param d - the date
#
# @return the date as text
def day(d):
    return d.strftime("%Y-%m-%d")


# Function: first_human
# Purpose:  Find the first item in a search result whose author is a person, not a bot. Search
#           can only exclude bots by name, and many projects have their own (e.g. prel-bot), so
#           this checks the account type.
#
# Parameters:
#     @param result - a search result from search
#
# @return the first item by a person, or None
def first_human(result):
    return next((i for i in result["items"] if (i.get("user") or {}).get("type") != "Bot"), None)


# Function: created_date
# Purpose:  Read the creation date of a search result item.
#
# Parameters:
#     @param item - one item of a search result
#
# @return the creation date
def created_date(item):
    return datetime.fromisoformat(item["created_at"].replace("Z", "+00:00")).date()


# Step 1 -- discover repositories


# Function: discover
# Purpose:  Sample evenly spaced days and, on each, take up to pages * 100 PRs the reviewer
#           commented on, counting how often each repository appears.
#
# Parameters:
#     @param reviewer - reviewer app name without [bot]
#     @param start    - first day to sample
#     @param end      - last day to sample
#     @param samples  - number of days to sample
#     @param pages    - pages of 100 PRs per sampled day
#
# @return a Counter mapping each repository to its number of sampled PRs
def discover(reviewer, start, end, samples, pages):
    span = (end - start).days
    days = sorted({start + timedelta(days=round(i * span / max(samples - 1, 1))) for i in range(samples)})
    hits = Counter()
    for d in days:
        for page in range(1, pages + 1):
            res = search(f"is:pr commenter:app/{reviewer} created:{day(d)}", per_page=100, page=page)
            for item in res["items"]:
                hits[item["repository_url"].split("/repos/")[1]] += 1
            if len(res["items"]) < 100:
                break
        print(f"  {day(d)}: {len(hits)} repositories so far")
    return hits


# Step 2 -- screen one repository


# Function: screen
# Purpose:  Collect the search counts and dates for one repository and decide what it is worth
#           to the study (see classify).
#
# Parameters:
#     @param repo     - repository as "owner/name"
#     @param reviewer - reviewer app name without [bot]
#     @param cutoff   - date the search is run (today)
#     @param info     - GitHub /repos data for the repository (downloaded when not given)
#
# @return a dict with the counts, dates and status of the repository
def screen(repo, reviewer, cutoff, info=None):
    info = info or get(f"/repos/{repo}")
    if info is None:
        return {"repo": repo, "status": "not found"}
    repo = info["full_name"]                       # follows renames
    base = f"repo:{repo} is:pr"
    eligible = (f"{base} draft:false base:{info['default_branch']} "
                + " ".join(f"-author:{b}" for b in BOT_AUTHORS))
    by_reviewer = f"commenter:app/{reviewer}"
    row = {"repo": repo, "stars": info.get("stargazers_count"), "fork": info["fork"],
           "archived": info["archived"], "default_branch": info["default_branch"]}

    # PRs opened by people only, so a reviewer that now only reviews bot PRs (e.g. Renovate updates)
    # is not counted as still in use. The 100 oldest/newest results are checked for a human author
    first = search(f"{eligible} {by_reviewer}", order="asc", per_page=100)
    row["reviewed_prs"] = first["total_count"]
    last = search(f"{eligible} {by_reviewer}", order="desc", per_page=100)
    first_item, last_item = first_human(first), first_human(last)
    if first_item is None or last_item is None:
        return {**row, "status": "no reviewer activity on human PRs"}
    first_seen, last_seen = created_date(first_item), created_date(last_item)
    # Dates are PR CREATION dates: an old PR the reviewer commented on later makes first_reviewed_pr
    # earlier than the real first review (flightctl: July 2024 vs 25 Dec 2024). The error is always
    # early, so the script may download a little more than needed but never skips a usable repository
    row.update(
        first_reviewed_pr=day(first_seen),
        last_reviewed_pr=day(last_seen),
        # pilot.py downloads newest first: this many PRs reaches the first reviewed PR
        max_prs_needed=count(f"{base} created:>={day(first_seen)}"),
        last90_prs=count(f"{eligible} created:{day(cutoff - timedelta(days=WINDOW_DAYS))}..{day(cutoff)}"),
    )
    row["status"] = classify(row, cutoff)
    return row


# Function: classify
# Purpose:  Decide what a screened repository is worth to the study: skipped (and why), a
#           Discontinued candidate, a continued candidate, or unclear. Low coverage in the first
#           90 days is NOT a reason to skip: pilot.py starts the windows at sustained use, so a
#           trial period followed by real use (novu) is still labelled. Pure function, tested in
#           test_find_repos.py.
#
# Parameters:
#     @param row    - the counts and dates from screen
#     @param cutoff - date the search is run (today)
#
# @return the status text
def classify(row, cutoff):
    if row.get("fork") or row.get("archived"):
        return "skip: fork or archived"
    first_seen = date.fromisoformat(row["first_reviewed_pr"])
    last_seen = date.fromisoformat(row["last_reviewed_pr"])
    if first_seen + timedelta(days=2 * WINDOW_DAYS) > cutoff:
        return "skip: too recent"
    if row["reviewed_prs"] < 2 * MIN_PRS:
        return "skip: too few reviewed PRs"
    if (cutoff - last_seen).days >= GONE_DAYS:
        if row["last90_prs"] >= MIN_PRS:
            return "DISCONTINUED CANDIDATE"
        return "skip: repository inactive"
    if (cutoff - last_seen).days <= RECENT_DAYS:
        return "continued candidate"
    return "unclear (check with pilot.py)"


# Function: load_skip
# Purpose:  Read the repositories already screened (the "repo" column of earlier candidates
#           files). Pure function apart from reading the files, tested in test_find_repos.py.
#
# Parameters:
#     @param paths - earlier candidates files (may be None)
#
# @return a set of repository names in lower case
def load_skip(paths):
    skip = set()
    for path in paths or []:
        skip |= {str(r).lower() for r in pd.read_csv(path)["repo"].dropna()}
    return skip


# Main program
def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Find candidate repositories for pilot.py")
    parser.add_argument("--reviewer", default="coderabbitai", help="reviewer app name without [bot]")
    parser.add_argument("--start", default="2024-01-01", help="first day to sample (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="last day to sample (default: 180 days before today)")
    parser.add_argument("--samples", type=int, default=30, help="number of days to sample")
    parser.add_argument("--pages", type=int, default=3, help="pages of 100 PRs per sampled day (max 10)")
    parser.add_argument("--min-hits", type=int, default=3, help="minimum sampled PRs for a repository to be screened")
    parser.add_argument("--max-repos", type=int, default=150, help="maximum repositories to screen")
    parser.add_argument("--out", default="candidates.csv")
    parser.add_argument("--skip", nargs="+", help="candidates files whose repositories are not screened again")
    args = parser.parse_args()

    # Check the arguments and the token
    if args.skip and os.path.abspath(args.out) in {os.path.abspath(p) for p in args.skip}:
        sys.exit(f"--out {args.out} is also a --skip file; choose a new name, e.g. candidates_2.csv")
    if not os.environ.get("GITHUB_TOKEN"):
        print("Warning: no GITHUB_TOKEN set. GitHub allows only 10 searches per minute and 60 other "
              "requests per hour without one, so screening will stop early.")
    # Today is the cutoff; by default, sample up to 180 days before it
    cutoff = datetime.now(timezone.utc).date()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else cutoff - timedelta(days=2 * WINDOW_DAYS)

    # Step 1: discover, then pick the repositories to screen
    print(f"Discovering repositories reviewed by {args.reviewer} between {start} and {end} ...")
    hits = discover(args.reviewer, start, end, args.samples, min(args.pages, 10))
    skip = load_skip(args.skip)
    eligible = [r for r, n in hits.most_common() if n >= args.min_hits]
    chosen = [r for r in eligible if r.lower() not in skip][: args.max_repos]
    if skip:
        print(f"Skipping {len(eligible) - len([r for r in eligible if r.lower() not in skip])} "
              f"repositories already in {', '.join(args.skip)}.")
    print(f"{len(hits)} repositories found; screening the {len(chosen)} with >= {args.min_hits} sampled PRs "
          f"(at least {len(chosen) * 4 * SEARCH_INTERVAL / 60:.0f} minutes) ...")

    # Step 2: screen each chosen repository
    rows = []
    for i, repo in enumerate(chosen, 1):
        row = screen(repo, args.reviewer, cutoff)
        row.update(sampled_prs=hits[repo], cutoff=day(cutoff))
        rows.append(row)
        print(f"  [{i}/{len(chosen)}] {row['repo']}: {row['status']}")
        pd.DataFrame(rows).to_csv(args.out, index=False)      # save as we go

    df = pd.DataFrame(rows)
    if not df.empty:
        print("\n" + df["status"].value_counts().to_string())
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
