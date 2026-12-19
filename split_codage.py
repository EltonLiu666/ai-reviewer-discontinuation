"""
split_codage.py - COIS-3060H: split the CodAGE pairs into one download list per team member

Reads data/codage/candidates_codage.csv (from candidates_codage.py) and writes
data/codage/codage_part1.csv, codage_part2.csv, ... in the format label_candidates.py reads.

How the pairs are split:
    - Pairs are shuffled at random (fixed seed, so anyone rerunning this gets the same files).
      Random order, NOT smallest first: smallest first is where our earlier size bias came from.
      If the download is stopped at the data freeze, the pairs finished so far are still a random
      sample of all pairs.
    - Each pair, in that random order, goes to the part with the fewest estimated PRs so far, so
      everyone downloads about the same amount.
    - Both repositories of a pair are always in the same part, next to each other (stopped first),
      so a pair is never split between two people or broken by the freeze.

since: pilot.py downloads each repository newest first back to 3 months before its adoption month
(the first day of that month). A fixed number of PRs is not enough: a repository that kept getting
PRs after it stopped using CodeRabbit may need thousands of PRs to reach back to when it used it.

max_prs_needed is only used to balance the parts: twice the PRs CodeRabbit reviewed, at least 300
(repositories also have PRs CodeRabbit did not review, and PRs before adoption and after a stop).

Usage:
    python split_codage.py                 # 3 parts
    python split_codage.py --parts 2
Then each person runs:
    python label_candidates.py --candidates data/codage/codage_part1.csv --all
"""

import argparse
from pathlib import Path

import pandas as pd

from label_candidates import CONTINUED, DISCONTINUED

SEED = 42
MIN_PRS = 300
MONTHS_BEFORE_ADOPTION = 3
STATUS = {"stopped": DISCONTINUED, "active": CONTINUED}


def estimate_prs(reviewed_prs):
    return max(MIN_PRS, 2 * int(reviewed_prs))


def since_date(adoption_month, months_before=MONTHS_BEFORE_ADOPTION):
    """'2025-04' -> '2025-01-01': the first day of the month 3 months before adoption."""
    return str((pd.Period(adoption_month, freq="M") - months_before).start_time.date())


def split(cands, parts=3, seed=SEED):
    """One DataFrame per part, in label_candidates.py's format plus pair and group.
    Pure function, tested in test_split_codage.py."""
    c = cands.copy()
    c["max_prs_needed"] = c["reviewed_prs"].map(estimate_prs)
    c["status"] = c["group"].map(STATUS)
    c["since"] = c["adoption_month"].map(since_date)
    c["stopped_first"] = (c["group"] != "stopped").astype(int)
    pair_prs = c.groupby("pair")["max_prs_needed"].sum()
    order = pair_prs.sample(frac=1, random_state=seed)              # random pair order
    load = [0] * parts
    rows = [[] for _ in range(parts)]
    for pair, prs in order.items():
        k = min(range(parts), key=lambda i: (load[i], i))          # least loaded part; ties -> lowest number
        load[k] += prs
        rows[k].append(c[c["pair"] == pair].sort_values("stopped_first"))
    cols = ["repo", "status", "max_prs_needed", "since", "pair", "group"]
    return [pd.concat(r)[cols].reset_index(drop=True) if r else pd.DataFrame(columns=cols) for r in rows]


def main():
    parser = argparse.ArgumentParser(description="Split the CodAGE pairs into download lists")
    parser.add_argument("--candidates", default="data/codage/candidates_codage.csv")
    parser.add_argument("--parts", type=int, default=3)
    parser.add_argument("--out-dir", default="data/codage")
    args = parser.parse_args()

    cands = pd.read_csv(args.candidates)
    for i, part in enumerate(split(cands, args.parts), start=1):
        path = Path(args.out_dir) / f"codage_part{i}.csv"
        part.to_csv(path, index=False)
        print(f"{path}: {part['pair'].nunique():,} pairs, {len(part):,} repositories, "
              f"about {int(part['max_prs_needed'].sum()):,} PRs to download at most")


if __name__ == "__main__":
    main()
