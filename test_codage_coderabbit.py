# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Check codage_coderabbit.py on SYNTHETIC (made-up) data shaped like CodAGE:
#             extraction, the monthly table and the summary per repository. No internet is needed.
# How-to-run: python test_codage_coderabbit.py
# Command line parameters:
#     none
# Dependencies (pip install -r requirements.txt):
#     duckdb               - writes the synthetic Parquet files
#     pandas               - data tables
#     codage_coderabbit.py - the script being tested
# Standard libraries required:
#     subprocess           - runs the script as a user would
#     sys                  - the Python executable
#     tempfile             - a temporary data folder
#     pathlib              - file paths

import subprocess
import sys
import tempfile
from pathlib import Path

import duckdb
import pandas as pd

import codage_coderabbit as cc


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


# Function: write
# Purpose:  Save rows as a Parquet file with CodAGE's dotted column names.
#
# Parameters:
#     @param con        - DuckDB connection
#     @param path       - Parquet file to write
#     @param rows       - rows of (repo_name, created_at, actor_login, PR number)
#     @param number_col - name of the PR number column for this event type
def write(con, path, rows, number_col):
    df = pd.DataFrame(rows, columns=["repo_name", "created_at", "actor_login", number_col])
    con.register("rows", df)
    con.sql(f"COPY (SELECT * FROM rows) TO '{path}' (FORMAT parquet)")
    con.unregister("rows")


# Main program -- runs every check and returns True if all of them pass
def main():
    ok = True
    con = duckdb.connect()
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "src", Path(tmp) / "out"
        src.mkdir()
        cr, old, human = "coderabbitai[bot]", "coderabbit[bot]", "copilot-pull-request-reviewer[bot]"
        # A repository named like a GitHub token. Built from pieces so this file never contains a
        # token-shaped string itself (GitHub's push protection would block the test file too)
        token_repo = "someone/" + "gh" + "p_" + "A1" * 18
        # a/active: reviews PR 1 twice and PR 2 in Jan 2026, PR 3 in Apr 2026 (still active at the end)
        # b/stopped: reviewed PR 7 in Jan 2025 by the old login, then silent
        write(con, src / "PullRequestReviewEvent.parquet", [
            ("a/active", "2026-01-05T10:00:00Z", cr, 1),
            ("a/active", "2026-01-06T10:00:00Z", cr, 1),
            ("a/active", "2026-01-20T10:00:00Z", cr, 2),
            ("a/active", "2026-04-02T10:00:00Z", cr, 3),
            ("a/active", "2026-04-03T10:00:00Z", cr, 1),          # PR 1 again, in another month
            ("a/active", "2026-01-07T10:00:00Z", human, 9),       # another bot: must be dropped
            ("b/stopped", "2025-01-15T10:00:00Z", old, 7),
            (token_repo, "2025-07-15T10:00:00Z", cr, 1),          # token-shaped name: must be dropped
        ], "pull_request.number")
        write(con, src / "PullRequestReviewCommentEvent.parquet", [
            ("a/active", "2026-01-05T10:01:00Z", cr, 1),
        ], "pull_request.number")
        write(con, src / "IssueCommentEvent.parquet", [
            ("a/active", "2026-01-25T10:00:00Z", cr, 4),          # conversation comment only
        ], "issue.number")

        run = subprocess.run([sys.executable, "codage_coderabbit.py", "--source", str(src), "--out-dir", str(out)],
                             capture_output=True, text=True)
        ok &= check("script runs", run.returncode, 0)
        if run.returncode != 0:
            print(run.stderr)
            return False

        monthly = pd.read_csv(out / "coderabbit_monthly.csv").set_index(["repo", "month"])
        jan = monthly.loc[("a/active", "2026-01")]
        # 1. Other bots are filtered out; events counted per kind
        ok &= check("January counts (reviews, review comments, conversation)",
                    (int(jan.reviews), int(jan.review_comments), int(jan.conversation_comments)), (3, 1, 1))
        # 2. Distinct PRs: PR 1 reviewed twice counts once; PR 4 (conversation only) is only in touched_numbers
        ok &= check("distinct reviewed PRs vs touched numbers", (int(jan.reviewed_prs), int(jan.touched_numbers)), (2, 3))
        # 3. The old login is kept
        ok &= check("old login kept", ("b/stopped", "2025-01") in monthly.index, True)

        repos = pd.read_csv(out / "coderabbit_repos.csv").set_index("repo")
        # 4. Per-repository summary: first/last month and months of silence before 2026-04
        ok &= check("active repo", (repos.loc["a/active", "first_month"], repos.loc["a/active", "last_month"],
                                    int(repos.loc["a/active", "months_silent_at_end"])), ("2026-01", "2026-04", 0))
        ok &= check("stopped repo silent 15 months", int(repos.loc["b/stopped", "months_silent_at_end"]), 15)
        ok &= check("PR reviewed in two months counted once", int(repos.loc["a/active", "reviewed_prs"]), 3)

        ok &= check("token-shaped repository name dropped",
                    (token_repo in repos.index, token_repo in monthly.index.get_level_values("repo")), (False, False))
        ok &= check("drop is reported", "Dropped 1 repositories" in run.stdout, True)

        # 5. Rerunning skips saved files (resume after a dropped connection)
        again = subprocess.run([sys.executable, "codage_coderabbit.py", "--source", str(src), "--out-dir", str(out)],
                               capture_output=True, text=True)
        ok &= check("rerun skips saved files", again.stdout.count("already saved"), 3)

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
