# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Find the CodAGE repositories with sustained CodeRabbit use, split them into stopped
#             and still-active groups, and match each stopped repository 1:1 with an active one.
#             Works offline and takes seconds.
# How-to-run: python candidates_codage.py
# Command line parameters:
#     --data-dir - folder holding coderabbit_monthly.csv and coderabbit_repos.csv, made by
#                  codage_coderabbit.py (default data/codage)
# Output files:
#     data/codage/candidates_codage.csv - one row per matched repository
# Notes:
#     1. Sustained use (B1): at least MIN_PRS_PER_MONTH PRs reviewed by CodeRabbit in each of at
#        least MIN_RUN_MONTHS months IN A ROW. The first such run is the repository's adoption:
#        adoption_month is the first month of that run, and prs_per_month the mean reviewed PRs per
#        month during that run (the repository's size). This is the first half of pilot.py's
#        sustained-use rule. The second half (CodeRabbit reviewed at least 50% of the PRs) needs
#        every PR of the repository, which CodAGE does not have.
#     2. Groups, from the last month with any CodeRabbit review (CodAGE ends 2026-04-15):
#        "stopped" has no review for at least STOP_SILENT_MONTHS months before 2026-04, and
#        "active" has a review in 2026-03 or 2026-04. Repositories in between (last review in
#        2026-02) are left out: too early to tell.
#     3. Matching is 1:1, and each active repository is used at most once. Every stopped repository
#        gets the active repository that adopted within ADOPTION_WINDOW months and has the closest
#        size (closest on a log scale, so 10 vs 20 PRs/month counts as far apart as 100 vs 200), if
#        its size is within SIZE_RATIO times. Stopped repositories are matched largest first,
#        because large repositories have the fewest similar partners. Ties are broken by name, so
#        the same input always gives the same pairs.
# Dependencies (pip install -r requirements.txt):
#     pandas   - data tables
# Standard libraries required:
#     argparse - command line parameters
#     math     - log scale for the size gap
#     pathlib  - file paths

import argparse
import math
from pathlib import Path

import pandas as pd

# Last month of CodAGE data, and the rules for sustained use, groups and matching
DATA_END = "2026-04"
MIN_PRS_PER_MONTH = 5      # same monthly threshold as pilot.py's sustained-use windows
MIN_RUN_MONTHS = 3
STOP_SILENT_MONTHS = 3
ADOPTION_WINDOW = 3        # months, either side
SIZE_RATIO = 1.5           # partner's size within 1.5x (either way)
PRS_PER_MINUTE = (1000, 1300)   # pilot.py's measured download speed, per GitHub token


# Function: month_index
# Purpose:  Turn a "YYYY-MM" month into a whole number that goes up by 1 each month, so months
#           can be subtracted.
#
# Parameters:
#     @param month - month text such as "2025-03"
#
# @return the month number (year * 12 + month - 1)
def month_index(month):
    year, mon = month.split("-")
    return int(year) * 12 + int(mon) - 1


# Function: month_text
# Purpose:  Turn a month number from month_index back into "YYYY-MM" text.
#
# Parameters:
#     @param index - month number from month_index
#
# @return the month as "YYYY-MM"
def month_text(index):
    return f"{index // 12}-{index % 12 + 1:02d}"


# Function: first_sustained_run
# Purpose:  Find the first run of at least min_run months in a row, each with at least min_prs
#           reviewed PRs.
#
# Parameters:
#     @param months  - month numbers, sorted
#     @param counts  - reviewed PRs in each month
#     @param min_prs - fewest reviewed PRs a month needs
#     @param min_run - fewest months in a row
#
# @return a tuple (start month, number of months, mean PRs per month), or None if there is no run
def first_sustained_run(months, counts, min_prs, min_run):
    run = []
    for m, n in zip(months, counts):
        # Extend the run when this month follows the last one
        if n >= min_prs and run and m == run[-1][0] + 1:
            run.append((m, n))
        # Start a new run, unless the current one is already long enough
        elif n >= min_prs:
            if len(run) >= min_run:
                break
            run = [(m, n)]
        # A month below the threshold ends the run
        else:
            if len(run) >= min_run:
                break
            run = []
    if len(run) < min_run:
        return None
    return run[0][0], len(run), sum(n for _, n in run) / len(run)


# Function: classify
# Purpose:  Find every repository with sustained use and put it in the stopped or active group.
#           Repositories in neither group are left out.
#
# Parameters:
#     @param monthly     - CodeRabbit reviewed PRs per repository and month
#     @param data_end    - last month of CodAGE data ("YYYY-MM")
#     @param min_prs     - fewest reviewed PRs a month needs for sustained use
#     @param min_run     - fewest months in a row for sustained use
#     @param stop_silent - fewest months without a review for the stopped group
#
# @return a DataFrame with one row per repository: group, adoption, size, last review
def classify(monthly, data_end=DATA_END, min_prs=MIN_PRS_PER_MONTH, min_run=MIN_RUN_MONTHS,
             stop_silent=STOP_SILENT_MONTHS):
    end = month_index(data_end)
    rows = []
    for repo, g in monthly.groupby("repo", sort=True):
        g = g.assign(m=g["month"].map(month_index)).sort_values("m")
        run = first_sustained_run(list(g["m"]), list(g["reviewed_prs"]), min_prs, min_run)
        if run is None:
            continue
        # Months since the last review decide the group
        reviewed = g[g["reviewed_prs"] > 0]
        last = int(reviewed["m"].max())
        silent = end - last
        if silent >= stop_silent:
            group = "stopped"
        elif silent <= 1:
            group = "active"
        else:
            continue
        start, length, size = run
        rows.append({"repo": repo, "group": group, "adoption": start, "run_months": length,
                     "prs_per_month": round(size, 2), "last_review": last, "months_silent": silent})
    return pd.DataFrame(rows, columns=["repo", "group", "adoption", "run_months", "prs_per_month",
                                       "last_review", "months_silent"])


# Function: match
# Purpose:  Match each stopped repository 1:1 with the active repository of the nearest size
#           that adopted within the adoption window. Each active repository is used once.
#
# Parameters:
#     @param repos  - the table from classify
#     @param window - largest difference in adoption month, either side
#     @param ratio  - largest size ratio between partners, either way
#
# @return a list of (stopped repository, active repository or None)
def match(repos, window=ADOPTION_WINDOW, ratio=SIZE_RATIO):
    # Largest stopped repositories first: they have the fewest similar partners
    stopped = repos[repos["group"] == "stopped"].sort_values(["prs_per_month", "repo"],
                                                             ascending=[False, True])
    pool = repos[repos["group"] == "active"].set_index("repo")
    used = set()
    max_gap = math.log(ratio)
    pairs = []
    for s in stopped.itertuples():
        near = pool[(pool["adoption"] - s.adoption).abs() <= window]
        # Closest size on a log scale, among the unused partners within the ratio
        best = None
        for name, a in sorted(near.iterrows()):          # sorted: ties go to the first name
            if name in used:
                continue
            gap = abs(math.log(a["prs_per_month"]) - math.log(s.prs_per_month))
            if gap <= max_gap and (best is None or gap < best[0]):
                best = (gap, name)
        if best:
            used.add(best[1])
        pairs.append((s.repo, best[1] if best else None))
    return pairs


# Function: build
# Purpose:  Classify and match the repositories, then build the candidate table with one row per
#           matched repository, its pair number and its partner.
#
# Parameters:
#     @param monthly - CodeRabbit reviewed PRs per repository and month
#     @param totals  - reviewed PRs per repository over all of CodAGE
#
# @return a tuple (table from classify, candidate table, list of unmatched stopped repositories)
def build(monthly, totals):
    repos = classify(monthly)
    pairs = match(repos)
    info = repos.set_index("repo")
    rows = []
    # Two rows per pair: the stopped repository, then its active partner
    for pair_id, (s, a) in enumerate([p for p in pairs if p[1]], start=1):
        for repo, partner in ((s, a), (a, s)):
            r = info.loc[repo]
            rows.append({"pair": pair_id, "repo": repo, "group": r["group"],
                         "adoption_month": month_text(int(r["adoption"])),
                         "run_months": int(r["run_months"]), "prs_per_month": r["prs_per_month"],
                         "last_review_month": month_text(int(r["last_review"])),
                         "months_silent": int(r["months_silent"]), "partner": partner})
    out = pd.DataFrame(rows)
    if len(out):
        out = out.merge(totals[["repo", "reviewed_prs"]], on="repo", how="left")
    unmatched = [s for s, a in pairs if a is None]
    return repos, out, unmatched


# Main program
def main():
    # Parse command line arguments and load the CodAGE tables
    parser = argparse.ArgumentParser(description="Stopped and matched active CodeRabbit repositories")
    parser.add_argument("--data-dir", default="data/codage")
    args = parser.parse_args()
    data = Path(args.data_dir)
    monthly = pd.read_csv(data / "coderabbit_monthly.csv")
    totals = pd.read_csv(data / "coderabbit_repos.csv")

    # Build and save the candidates
    repos, out, unmatched = build(monthly, totals)
    out.to_csv(data / "candidates_codage.csv", index=False)

    # Report the groups, pairs and balance
    counts = repos["group"].value_counts()
    pairs = out["pair"].nunique() if len(out) else 0
    print(f"Sustained use (>= {MIN_PRS_PER_MONTH} reviewed PRs/month for >= {MIN_RUN_MONTHS} months in a row): "
          f"{counts.get('stopped', 0):,} stopped, {counts.get('active', 0):,} active")
    print(f"Matched pairs: {pairs:,}   stopped repositories with no partner: {len(unmatched):,}")
    if pairs:
        print("\nBalance (medians)          stopped    active")
        for col, label in (("prs_per_month", "reviewed PRs/month"), ("run_months", "months in first run")):
            med = out.groupby("group")[col].median()
            print(f"  {label:<24} {med['stopped']:>8.1f} {med['active']:>9.1f}")
        adopt = out.assign(m=out["adoption_month"].map(month_index)).groupby("group")["m"].median()
        print(f"  {'adoption month':<24} {month_text(int(adopt['stopped'])):>8} {month_text(int(adopt['active'])):>9}")
        # Estimate the download time from the reviewed PRs
        prs = int(out["reviewed_prs"].sum())
        lo, hi = (prs / speed / 60 for speed in reversed(PRS_PER_MINUTE))
        print(f"\nPRs reviewed by CodeRabbit in these {len(out):,} repositories: {prs:,}")
        print(f"(a lower bound on all their PRs; at pilot.py's speed about {lo:.1f}-{hi:.1f} hours per token)")
    print(f"\nSaved {data / 'candidates_codage.csv'}")


if __name__ == "__main__":
    main()
