# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Check find_repos.classify on SYNTHETIC (made-up) screening rows. No internet or
#             GitHub token is needed.
# How-to-run: python test_find_repos.py
# Command line parameters:
#     none
# Dependencies (pip install -r requirements.txt):
#     find_repos.py - the script being tested
# Standard libraries required:
#     datetime      - the cutoff date

from datetime import date

import find_repos

# Date the synthetic search is run
CUTOFF = date(2026, 12, 7)


# Function: row
# Purpose:  Make one screening row as find_repos.screen would.
#
# Parameters:
#     @param first    - date of the first reviewed PR
#     @param last     - date of the last reviewed PR
#     @param reviewed - number of reviewed PRs
#     @param last90   - eligible PRs in the last 90 days
#     @param fork     - True for a fork
#     @param archived - True for an archived repository
#
# @return a dict with the row's columns
def row(first="2025-01-01", last="2026-12-01", reviewed=100, last90=50, fork=False, archived=False):
    return {"fork": fork, "archived": archived, "first_reviewed_pr": first, "last_reviewed_pr": last,
            "reviewed_prs": reviewed, "last90_prs": last90}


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
    c = lambda r: find_repos.classify(r, CUTOFF)
    ok &= check("fork", c(row(fork=True)), "skip: fork or archived")
    ok &= check("archived", c(row(archived=True)), "skip: fork or archived")
    # First seen 2026-07-01: 180 days of windows end after the cut-off
    ok &= check("too recent", c(row(first="2026-07-01")), "skip: too recent")
    ok &= check("too few reviewed PRs", c(row(reviewed=19)), "skip: too few reviewed PRs")
    # Last reviewed PR 2026-06-23 (the novu case) and the repository is still active
    ok &= check("discontinued candidate", c(row(last="2026-06-23")), "DISCONTINUED CANDIDATE")
    ok &= check("stopped because the repository went quiet", c(row(last="2026-06-23", last90=3)),
                "skip: repository inactive")
    ok &= check("still using", c(row(last="2026-11-30")), "continued candidate")
    # Last seen 60 days ago: neither clearly still using nor clearly gone
    ok &= check("unclear", c(row(last="2026-10-08")), "unclear (check with pilot.py)")
    # Boundary: exactly 90 days without the reviewer counts as gone
    ok &= check("90-day boundary", c(row(last="2026-09-08")), "DISCONTINUED CANDIDATE")
    # Bot authors are skipped by account type, including a project's own bot (lirlia/prel: prel-bot)
    result = {"items": [{"user": {"login": "renovate[bot]", "type": "Bot"}, "created_at": "2026-12-06T00:00:00Z"},
                        {"user": {"login": "prel-bot[bot]", "type": "Bot"}, "created_at": "2024-12-01T00:00:00Z"},
                        {"user": {"login": "lirlia", "type": "User"}, "created_at": "2024-06-01T00:00:00Z"}]}
    ok &= check("newest PR by a person", find_repos.first_human(result)["user"]["login"], "lirlia")
    ok &= check("only bot PRs", find_repos.first_human({"items": result["items"][:2]}), None)

    # --skip: repositories from earlier candidates files are recognised case-insensitively
    import tempfile, os
    import pandas as pd
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "a.csv"), os.path.join(tmp, "b.csv")
        pd.DataFrame({"repo": ["Owner/Repo", "x/y"]}).to_csv(a, index=False)
        pd.DataFrame({"repo": ["z/w"]}).to_csv(b, index=False)
        ok &= check("skip files", sorted(find_repos.load_skip([a, b])), ["owner/repo", "x/y", "z/w"])
    ok &= check("no skip files", find_repos.load_skip(None), set())

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
