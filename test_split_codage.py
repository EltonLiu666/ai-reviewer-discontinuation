# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Check split_codage.py on SYNTHETIC (made-up) pairs: balanced parts, pairs kept
#             together, and the format label_candidates.py reads. No internet or GitHub token is needed.
# How-to-run: python test_split_codage.py
# Command line parameters:
#     none
# Dependencies (pip install -r requirements.txt):
#     pandas              - data tables
#     label_candidates.py - the status names
#     split_codage.py     - the script being tested
# Standard libraries required:
#     tempfile            - a temporary folder
#     pathlib             - file paths

import tempfile
from pathlib import Path

import pandas as pd

import label_candidates as lc
import split_codage as sc


# Function: check
# Purpose:  Print PASS or FAIL for one check, with the expected and actual values.
#
# Parameters:
#     @param name     - what is being checked
#     @param got      - the value the code gave
#     @param expected - the value it should give
#
# @return True if got equals expected
def check(name, got, expected):
    status = "PASS" if got == expected else "FAIL"
    print(f"[{status}] {name}: expected {expected!r}, got {got!r}")
    return got == expected


# Main program -- runs every check and returns True if all of them pass
def main():
    ok = True
    sizes = [50, 400, 1200, 90, 3000, 160, 700, 220, 80, 950]       # reviewed PRs of each stopped repo
    rows = []
    for pair, n in enumerate(sizes, start=1):
        rows.append({"pair": pair, "repo": f"active/{pair}", "group": "active", "reviewed_prs": n + 10,
                     "adoption_month": "2025-02"})
        rows.append({"pair": pair, "repo": f"stopped/{pair}", "group": "stopped", "reviewed_prs": n,
                     "adoption_month": "2025-04"})
    cands = pd.DataFrame(rows)
    parts = sc.split(cands, parts=3)
    every = pd.concat(parts)

    # 1. Every repository exactly once; each pair whole, in one part, stopped first then its partner
    ok &= check("every repository once", sorted(every["repo"]), sorted(cands["repo"]))
    ok &= check("each pair in one part", all(every.groupby("pair").size() == 2) and
                all(sum(pair in p["pair"].values for p in parts) == 1 for pair in cands["pair"]), True)
    adjacent = all(p.loc[i, "pair"] == p.loc[i + 1, "pair"] and p.loc[i, "group"] == "stopped"
                   for p in parts for i in range(0, len(p), 2))
    ok &= check("pairs next to each other, stopped first", adjacent, True)

    # 2. Format label_candidates.py reads, and the PR estimate
    s1 = every.set_index("repo").loc["stopped/1"]
    ok &= check("status for label_candidates.py", (s1["status"], every.set_index("repo").loc["active/1", "status"]),
                (lc.DISCONTINUED, lc.CONTINUED))
    ok &= check("estimate: 2x reviewed, at least 300", (sc.estimate_prs(50), sc.estimate_prs(400)), (300, 800))

    ok &= check("since: first day, 3 months before the adoption month",
                (sc.since_date("2025-04"), sc.since_date("2025-02"), s1["since"]), ("2025-01-01", "2024-11-01", "2025-01-01"))

    # 3. Balanced: parts differ by at most the largest pair
    loads = [int(p["max_prs_needed"].sum()) for p in parts]
    largest = int(every.groupby("pair")["max_prs_needed"].sum().max())
    ok &= check("parts balanced within the largest pair", max(loads) - min(loads) <= largest, True)

    # 4. Random order, not smallest first, and the same every time
    first_pairs = [p["pair"].tolist() for p in parts]
    ok &= check("same seed, same split", [p["pair"].tolist() for p in sc.split(cands, parts=3)], first_pairs)
    smallest_first = sorted(every.drop_duplicates("pair")["pair"], key=lambda x: sizes[x - 1])
    ok &= check("not smallest first", every.drop_duplicates("pair")["pair"].tolist() != smallest_first, True)

    # 5. label_candidates.py --all reads a part in its order, pair and group survive collect
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "codage_part1.csv"
        parts[0].to_csv(path, index=False)
        plan = lc.in_file_order(lc.read_candidates([path]))
        ok &= check("label_candidates.py reads the part in order", plan["repo"].tolist(), parts[0]["repo"].tolist())

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
