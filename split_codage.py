# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Split the CodAGE pairs into one download list per team member, in the format
#             label_candidates.py reads.
# How-to-run: python split_codage.py               3 parts
#             python split_codage.py --parts 2
#             Then each person runs:
#             python label_candidates.py --candidates data/codage/codage_part1.csv --all
# Command line parameters:
#     --candidates - matched pairs from candidates_codage.py (default data/codage/candidates_codage.csv)
#     --parts      - number of parts (default 3)
#     --out-dir    - folder to write the parts to (default data/codage)
# Output files:
#     data/codage/codage_part1.csv, codage_part2.csv, ... - one download list per person
# 
# Dependencies (pip install -r requirements.txt):
#     pandas              - data tables
#     label_candidates.py - this repository's script, for the status names
# Standard libraries required:
#     argparse            - command line parameters
#     pathlib             - file paths

import argparse
from pathlib import Path

import pandas as pd

from label_candidates import CONTINUED, DISCONTINUED

# Random seed, PR estimate floor, download start, and the status label_candidates.py expects
SEED = 42
MIN_PRS = 300
MONTHS_BEFORE_ADOPTION = 3
STATUS = {"stopped": DISCONTINUED, "active": CONTINUED}


# Function: estimate_prs
# Purpose:  Estimate how many PRs a repository has, to balance the parts: twice the PRs
#           CodeRabbit reviewed, at least MIN_PRS.
#
# Parameters:
#     @param reviewed_prs - PRs CodeRabbit reviewed in CodAGE
#
# @return the estimated number of PRs
def estimate_prs(reviewed_prs):
    return max(MIN_PRS, 2 * int(reviewed_prs))


# Function: since_date
# Purpose:  Find the date to download back to: the first day of the month months_before months
#           before adoption (e.g. "2025-04" gives "2025-01-01").
#
# Parameters:
#     @param adoption_month - adoption month as "YYYY-MM"
#     @param months_before  - months to go back before adoption
#
# @return the date as "YYYY-MM-DD"
def since_date(adoption_month, months_before=MONTHS_BEFORE_ADOPTION):
    return str((pd.Period(adoption_month, freq="M") - months_before).start_time.date())


# Function: split
# Purpose:  Split the pairs into parts: random pair order, each pair to the least loaded part,
#           both repositories of a pair together with the stopped one first. Pure function,
#           tested in test_split_codage.py.
#
# Parameters:
#     @param cands - matched pairs from candidates_codage.py
#     @param parts - number of parts
#     @param seed  - random seed for the pair order
#
# @return a list with one DataFrame per part, in label_candidates.py's format plus pair and group
def split(cands, parts=3, seed=SEED):
    c = cands.copy()
    c["max_prs_needed"] = c["reviewed_prs"].map(estimate_prs)
    c["status"] = c["group"].map(STATUS)
    c["since"] = c["adoption_month"].map(since_date)
    c["stopped_first"] = (c["group"] != "stopped").astype(int)
    # Give each pair, in random order, to the part with the fewest PRs so far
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


# Main program
def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Split the CodAGE pairs into download lists")
    parser.add_argument("--candidates", default="data/codage/candidates_codage.csv")
    parser.add_argument("--parts", type=int, default=3)
    parser.add_argument("--out-dir", default="data/codage")
    args = parser.parse_args()

    # Split and save each part
    cands = pd.read_csv(args.candidates)
    for i, part in enumerate(split(cands, args.parts), start=1):
        path = Path(args.out_dir) / f"codage_part{i}.csv"
        part.to_csv(path, index=False)
        print(f"{path}: {part['pair'].nunique():,} pairs, {len(part):,} repositories, "
              f"about {int(part['max_prs_needed'].sum()):,} PRs to download at most")


if __name__ == "__main__":
    main()
