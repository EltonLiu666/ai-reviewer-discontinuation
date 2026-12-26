# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Check candidates_codage.py on SYNTHETIC (made-up) monthly data: sustained use,
#             the groups, matching and the saved file. No internet is needed.
# How-to-run: python test_candidates_codage.py
# Command line parameters:
#     none
# Dependencies (pip install -r requirements.txt):
#     pandas               - data tables
#     candidates_codage.py - the script being tested
# Standard libraries required:
#     subprocess           - runs the script as a user would
#     sys                  - the Python executable
#     tempfile             - a temporary data folder
#     pathlib              - file paths

import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

import candidates_codage as cand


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


# Function: months
# Purpose:  Make consecutive monthly rows for one repository, one per count.
#
# Parameters:
#     @param repo   - repository name
#     @param start  - first month, such as "2025-01"
#     @param counts - reviewed PRs in each month
#
# @return a list of (repo, month, reviewed PRs)
def months(repo, start, counts):
    first = cand.month_index(start)
    return [(repo, cand.month_text(first + i), n) for i, n in enumerate(counts)]


# Main program -- runs every check and returns True if all of them pass
def main():
    ok = True
    rows = (
        months("s/one", "2025-01", [10, 10, 10])                  # stopped: 3 months at 10, then silent
        + months("s/two", "2025-01", [10, 10, 10])                # identical twin of s/one
        + months("a/close", "2025-02", [10, 11, 9, 5]) + months("a/close", "2026-04", [3])   # active, adopted 1 month later
        + months("a/big", "2025-01", [30, 30, 30]) + months("a/big", "2026-03", [8])         # active, 3x larger
        + months("a/late", "2025-09", [10, 10, 10]) + months("a/late", "2026-04", [4])       # active, adopted 8 months later
        + months("x/gap", "2025-01", [10, 10]) + months("x/gap", "2025-04", [10])            # no 3 months IN A ROW
        + months("x/small", "2025-01", [4, 4, 4]) + months("x/small", "2026-04", [4])        # below 5 PRs/month
        + months("x/unclear", "2025-01", [10, 10, 10]) + months("x/unclear", "2026-02", [6])  # last review 2026-02
        + months("x/late-run", "2025-01", [6, 10]) + months("x/late-run", "2025-05", [20, 20, 20, 1])  # first run starts 2025-05
    )
    monthly = pd.DataFrame(rows, columns=["repo", "month", "reviewed_prs"])

    # 1. The run rule
    ok &= check("first run: start, length, mean", cand.first_sustained_run([1, 2, 3, 4, 8], [5, 9, 7, 2, 50], 5, 3),
                (1, 3, 7.0))
    ok &= check("months must be in a row", cand.first_sustained_run([1, 2, 4], [9, 9, 9], 5, 3), None)
    ok &= check("first run, not the biggest", cand.first_sustained_run([1, 2, 3, 6, 7, 8], [5, 5, 5, 90, 90, 90], 5, 3),
                (1, 3, 5.0))

    # 2. Groups
    repos = cand.classify(monthly).set_index("repo")
    ok &= check("stopped and active repositories",
                sorted(repos.index[repos["group"] == "stopped"]), ["s/one", "s/two", "x/late-run"])
    ok &= check("active repositories", sorted(repos.index[repos["group"] == "active"]), ["a/big", "a/close", "a/late"])
    ok &= check("no run, too small, or too early to tell: left out",
                [r in repos.index for r in ("x/gap", "x/small", "x/unclear")], [False, False, False])
    ok &= check("adoption month and size from the first run",
                (cand.month_text(int(repos.loc["x/late-run", "adoption"])), repos.loc["x/late-run", "prs_per_month"]),
                ("2025-05", 20.0))

    # 3. Matching
    pairs = dict(cand.match(cand.classify(monthly)))
    ok &= check("closest size within the adoption window", pairs["s/one"], "a/close")
    ok &= check("each active repository used once; 3x size is too far", pairs["s/two"], None)
    ok &= check("adopted 8 months apart is too far", "a/late" in pairs.values(), False)
    ok &= check("largest stopped repository matched first", list(dict(cand.match(cand.classify(monthly))))[0], "x/late-run")

    # 4. The script end to end, and the same input gives the same output
    with tempfile.TemporaryDirectory() as tmp:
        monthly.to_csv(Path(tmp) / "coderabbit_monthly.csv", index=False)
        totals = monthly.groupby("repo", as_index=False)["reviewed_prs"].sum()
        totals.to_csv(Path(tmp) / "coderabbit_repos.csv", index=False)
        outs = []
        for _ in range(2):
            run = subprocess.run([sys.executable, "candidates_codage.py", "--data-dir", tmp],
                                 capture_output=True, text=True)
            ok &= check("script runs", run.returncode, 0)
            if run.returncode != 0:
                print(run.stderr)
                return False
            outs.append((Path(tmp) / "candidates_codage.csv").read_text())
        out = pd.read_csv(Path(tmp) / "candidates_codage.csv")
        ok &= check("one pair, two rows", (out["pair"].nunique(), len(out)), (1, 2))
        ok &= check("partners point at each other",
                    out.set_index("repo")["partner"].to_dict(), {"s/one": "a/close", "a/close": "s/one"})
        ok &= check("same input, same output", outs[0] == outs[1], True)

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
