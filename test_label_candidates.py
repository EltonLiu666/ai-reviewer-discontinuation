# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Check label_candidates.py on SYNTHETIC (made-up) data: the plan, retries, output
#             paths, reading summary.txt and collecting labels. No internet or GitHub token is needed.
# How-to-run: python test_label_candidates.py
# Command line parameters:
#     none
# Dependencies (pip install -r requirements.txt):
#     pandas              - data tables
#     label_candidates.py - the script being tested
# Standard libraries required:
#     tempfile            - temporary output folders
#     pathlib             - file paths

import tempfile
from pathlib import Path

import pandas as pd

import label_candidates as lc

# A summary.txt as pilot.py writes it
SUMMARY = """Repository:        test/synthetic
Reviewer:          coderabbitai (CodeRabbit)
Data cut-off:      2026-11-23
PRs downloaded:    3844  (eligible: 3023)
PRs reviewed:      2472

LABEL:             Continued
Reason:            At least one review in the final 30 days.
Switched:          0
First review:      2024-12-25
Adoption:          2025-01-01  (start of sustained use)
Prediction point:  2025-04-01
Outcome window end: 2025-06-30

Observation-window features (Section 4.c):
  pr_count                   243
  pr_trend                   -57
  review_coverage            0.98
  days_since_last_review     0.0
"""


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

    # 1. summary.txt is parsed into fields, numbers and features
    row = lc.parse_summary(SUMMARY)
    ok &= check("label and dates", (row["label"], row["switched"], row["adoption"], row["outcome_end"]),
                ("Continued", "0", "2025-01-01", "2025-06-30"))
    ok &= check("counts", (row["prs_downloaded"], row["eligible_prs"], row["reviewed_prs"]), (3844, 3023, 2472))
    ok &= check("features", (row["pr_trend"], row["review_coverage"]), (-57.0, 0.98))

    # 2. An unlabelled summary: None stays None, Adoption without a date does not crash
    row = lc.parse_summary("LABEL:             No activity\nAdoption:          None\nSwitched:          None\n")
    ok &= check("missing values", (row["label"], row["adoption"], row["switched"]), ("No activity", None, None))

    # 3. Selection: every Discontinued candidate, 2 continued per Discontinued (smallest first),
    #    nothing above the PR limit, skipped/unclear left out
    cands = pd.DataFrame({
        "repo": ["d/small", "d/big", "d/huge", "c/1", "c/2", "c/3", "c/4", "c/5", "u/1", "s/1"],
        "status": [lc.DISCONTINUED] * 3 + [lc.CONTINUED] * 5 + [lc.UNCLEAR, "skip: too recent"],
        "max_prs_needed": [100, 5000, 50000, 900, 100, 700, 300, 500, 10, 10],
    })
    plan = lc.select(cands)
    ok &= check("selection order", plan["repo"].tolist(), ["d/small", "d/big", "c/2", "c/4", "c/5", "c/3"])
    ok &= check("include unclear", lc.select(cands, include_unclear=True)["repo"].tolist()[-1], "u/1")
    ok &= check("random continued is repeatable",
                lc.select(cands, random_continued=True)["repo"].tolist(),
                lc.select(cands, random_continued=True)["repo"].tolist())

    # 4. --max-prs gets a 10% margin
    ok &= check("max-prs margin", lc.max_prs_for(1000), 1150)

    # 5. "Adoption not reached" is retried once more with double --max-prs, up to the limit
    ok &= check("retry", [lc.retry_max_prs("Adoption not reached", 402, 20000),
                          lc.retry_max_prs("Adoption not reached", 15000, 20000),
                          lc.retry_max_prs("Adoption not reached", 20000, 20000),
                          lc.retry_max_prs("Continued", 402, 20000)], [804, 20000, None, None])

    # 6. Already done = a summary that is not "Adoption not reached" (that one is redone)
    with tempfile.TemporaryDirectory() as tmp:
        for repo, label in [("a/done", "Continued"), ("a/redo", "Adoption not reached")]:
            d = lc.out_dir(tmp, repo)
            d.mkdir(parents=True)
            (d / "summary.txt").write_text(f"Repository:        {repo}\nLABEL:             {label}\n")
        ok &= check("already done", [lc.already_done(tmp, r) for r in ["a/done", "a/redo", "a/new"]],
                    [True, False, False])
        df = lc.collect(tmp, "missing.csv", Path(tmp) / "labels.csv")
        ok &= check("collect", sorted(df["repo"]), ["a/done", "a/redo"])

    # 7. Several candidates files: combined, a repository in two files keeps the first row,
    #    a missing file is ignored
    with tempfile.TemporaryDirectory() as tmp:
        first, second = Path(tmp) / "c1.csv", Path(tmp) / "c2.csv"
        pd.DataFrame({"repo": ["a/1", "b/2"], "status": [lc.DISCONTINUED, lc.CONTINUED],
                      "max_prs_needed": [10, 20]}).to_csv(first, index=False)
        pd.DataFrame({"repo": ["b/2", "c/3"], "status": ["skip: too recent", lc.CONTINUED],
                      "max_prs_needed": [99, 30]}).to_csv(second, index=False)
        both = lc.read_candidates([first, second, Path(tmp) / "missing.csv"])
        ok &= check("several candidates files", (both["repo"].tolist(), both.set_index("repo").loc["b/2", "status"]),
                    (["a/1", "b/2", "c/3"], lc.CONTINUED))

    # 8. --all: every repository in file order, --max-prs capped at the limit (no repository dropped)
    cands = pd.DataFrame({"repo": ["z/1", "a/2", "m/3"], "status": [lc.DISCONTINUED, lc.CONTINUED, lc.CONTINUED],
                          "max_prs_needed": [100, 50000, 300]})
    plan = lc.in_file_order(cands)
    ok &= check("--all keeps file order", plan["repo"].tolist(), ["z/1", "a/2", "m/3"])
    ok &= check("--all caps instead of dropping", plan["max_prs"].tolist(), [lc.max_prs_for(100), 20000, lc.max_prs_for(300)])

    # 8b. Files with a since column: download by date, the PR limit only as a safety cap
    cands["since"] = ["2025-01-01", "2024-06-01", "2025-03-01"]
    plan = lc.in_file_order(cands)
    ok &= check("--all with since: date kept, limit as cap",
                (plan["since"].tolist(), plan["max_prs"].tolist()), (["2025-01-01", "2024-06-01", "2025-03-01"], [20000] * 3))
    ok &= check("CodAGE results never overwrite the pilot's",
                [lc.output_paths(None, None, True), lc.output_paths(None, None, False), lc.output_paths("x", "y.csv", True)],
                [("output_codage", "labels_codage.csv"), ("output", "labels.csv"), ("x", "y.csv")])

    # 8c. "Adoption not reached" with a date: once more without it; without a date: double --max-prs
    ok &= check("next attempt", [lc.next_attempt("Adoption not reached", 20000, 20000, "2025-01-01"),
                                 lc.next_attempt("Adoption not reached", 402, 20000, None),
                                 lc.next_attempt("Adoption not reached", 20000, 20000, None),
                                 lc.next_attempt("Continued", 20000, 20000, "2025-01-01")],
                [(20000, None), (804, None), None, None])
    with tempfile.TemporaryDirectory() as tmp:
        for repo, label in [("r/redo", "Adoption not reached"), ("r/done", "Continued")]:
            d = lc.out_dir(tmp, repo)
            d.mkdir(parents=True)
            (d / "summary.txt").write_text(f"Repository:        {repo}\nDownloaded since:  2025-01-01\nLABEL:             {label}\n")
        ok &= check("a rerun skips the date that already failed",
                    [lc.first_since(tmp, "r/redo", "2025-01-01"), lc.first_since(tmp, "r/redo", "2024-01-01"),
                     lc.first_since(tmp, "r/done", "2025-01-01"), lc.first_since(tmp, "r/new", "2025-01-01")],
                    [None, "2024-01-01", "2025-01-01", "2025-01-01"])

    # 9. collect keeps pair and group from the candidates file
    with tempfile.TemporaryDirectory() as tmp:
        d = lc.out_dir(tmp, "p/one")
        d.mkdir(parents=True)
        (d / "summary.txt").write_text("Repository:        p/one\nLABEL:             Discontinued\n")
        cfile = Path(tmp) / "part.csv"
        pd.DataFrame({"repo": ["p/one"], "status": [lc.DISCONTINUED], "max_prs_needed": [10],
                      "pair": [7], "group": ["stopped"]}).to_csv(cfile, index=False)
        renamed = lc.out_dir(tmp, "old/name")                      # GitHub now calls it new/name
        renamed.mkdir(parents=True)
        (renamed / "summary.txt").write_text("Repository:        new/name\nLABEL:             Continued\n")
        pd.DataFrame({"repo": ["p/one", "old/name"], "status": [lc.DISCONTINUED, lc.CONTINUED], "max_prs_needed": [10, 10],
                      "pair": [7, 7], "group": ["stopped", "active"]}).to_csv(cfile, index=False)
        df = lc.collect(tmp, [cfile], Path(tmp) / "labels.csv").set_index("requested_repo")
        ok &= check("collect keeps pair and group", (int(df.loc["p/one", "pair"]), df.loc["p/one", "group"]), (7, "stopped"))
        ok &= check("renamed repository matched by the name we asked for",
                    (df.loc["old/name", "repo"], df.loc["old/name", "group"]), ("new/name", "active"))

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
