"""
candidates_codage.py - COIS-3060H: stopped and matched still-active CodeRabbit repositories, from CodAGE

Reads data/codage/coderabbit_monthly.csv and coderabbit_repos.csv (made by codage_coderabbit.py).
Offline, takes seconds.

1. Sustained use (B1): at least MIN_PRS_PER_MONTH PRs reviewed by CodeRabbit in each of at least
   MIN_RUN_MONTHS months IN A ROW. The first such run is the repository's adoption:
       adoption_month  first month of that run
       prs_per_month   mean reviewed PRs per month during that run (the repository's size)
   This is the first half of pilot.py's sustained-use rule. The second half (CodeRabbit reviewed at
   least 50% of the PRs) needs every PR of the repository, which CodAGE does not have.

2. Groups, from the last month with any CodeRabbit review (CodAGE ends 2026-04-15):
       stopped   no review for at least STOP_SILENT_MONTHS months before 2026-04
       active    a review in 2026-03 or 2026-04
   Repositories in between (last review in 2026-02) are left out: too early to tell.

3. Matching, 1:1, each active repository used at most once. For every stopped repository, the
   active repository that adopted within ADOPTION_WINDOW months and has the closest size
   (closest on a log scale, so 10 vs 20 PRs/month counts as far apart as 100 vs 200), if its size
   is within SIZE_RATIO times. Stopped repositories are matched largest first, because large
   repositories have the fewest similar partners. Ties are broken by name, so the same input
   always gives the same pairs.

Output: data/codage/candidates_codage.csv, one row per matched repository.

Usage:
    python candidates_codage.py
"""

import argparse
import math
from pathlib import Path

import pandas as pd

DATA_END = "2026-04"
MIN_PRS_PER_MONTH = 5      # same monthly threshold as pilot.py's sustained-use windows
MIN_RUN_MONTHS = 3
STOP_SILENT_MONTHS = 3
ADOPTION_WINDOW = 3        # months, either side
SIZE_RATIO = 1.5           # partner's size within 1.5x (either way)
PRS_PER_MINUTE = (1000, 1300)   # pilot.py's measured download speed, per GitHub token


def month_index(month):
    """'2025-03' -> a whole number that goes up by 1 each month."""
    year, mon = month.split("-")
    return int(year) * 12 + int(mon) - 1


def month_text(index):
    return f"{index // 12}-{index % 12 + 1:02d}"


def first_sustained_run(months, counts, min_prs, min_run):
    """(start month, number of months, mean PRs/month) of the first run of at least min_run months
    in a row with at least min_prs reviewed PRs each, or None. months must be sorted."""
    run = []
    for m, n in zip(months, counts):
        if n >= min_prs and run and m == run[-1][0] + 1:
            run.append((m, n))
        elif n >= min_prs:
            if len(run) >= min_run:
                break
            run = [(m, n)]
        else:
            if len(run) >= min_run:
                break
            run = []
    if len(run) < min_run:
        return None
    return run[0][0], len(run), sum(n for _, n in run) / len(run)


def classify(monthly, data_end=DATA_END, min_prs=MIN_PRS_PER_MONTH, min_run=MIN_RUN_MONTHS,
             stop_silent=STOP_SILENT_MONTHS):
    """One row per repository with sustained use, labelled stopped or active."""
    end = month_index(data_end)
    rows = []
    for repo, g in monthly.groupby("repo", sort=True):
        g = g.assign(m=g["month"].map(month_index)).sort_values("m")
        run = first_sustained_run(list(g["m"]), list(g["reviewed_prs"]), min_prs, min_run)
        if run is None:
            continue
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


def match(repos, window=ADOPTION_WINDOW, ratio=SIZE_RATIO):
    """1:1 nearest-size matching within the adoption window, each active repository used once.
    Returns a list of (stopped repo, active repo or None)."""
    stopped = repos[repos["group"] == "stopped"].sort_values(["prs_per_month", "repo"],
                                                             ascending=[False, True])
    pool = repos[repos["group"] == "active"].set_index("repo")
    used = set()
    max_gap = math.log(ratio)
    pairs = []
    for s in stopped.itertuples():
        near = pool[(pool["adoption"] - s.adoption).abs() <= window]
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


def build(monthly, totals):
    repos = classify(monthly)
    pairs = match(repos)
    info = repos.set_index("repo")
    rows = []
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


def main():
    parser = argparse.ArgumentParser(description="Stopped and matched active CodeRabbit repositories")
    parser.add_argument("--data-dir", default="data/codage")
    args = parser.parse_args()
    data = Path(args.data_dir)
    monthly = pd.read_csv(data / "coderabbit_monthly.csv")
    totals = pd.read_csv(data / "coderabbit_repos.csv")

    repos, out, unmatched = build(monthly, totals)
    out.to_csv(data / "candidates_codage.csv", index=False)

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
        prs = int(out["reviewed_prs"].sum())
        lo, hi = (prs / speed / 60 for speed in reversed(PRS_PER_MINUTE))
        print(f"\nPRs reviewed by CodeRabbit in these {len(out):,} repositories: {prs:,}")
        print(f"(a lower bound on all their PRs; at pilot.py's speed about {lo:.1f}-{hi:.1f} hours per token)")
    print(f"\nSaved {data / 'candidates_codage.csv'}")


if __name__ == "__main__":
    main()
