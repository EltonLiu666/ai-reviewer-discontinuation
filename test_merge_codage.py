# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Check merge_codage.py on SYNTHETIC (made-up) folders: statuses, duplicate names,
#             complete pairs and renamed repositories. No internet or GitHub token is needed.
# How-to-run: python test_merge_codage.py
# Command line parameters:
#     none
# Dependencies (pip install -r requirements.txt):
#     pandas          - data tables
#     merge_codage.py - the script being tested
# Standard libraries required:
#     os              - environment for running the script
#     subprocess      - runs the script as a user would
#     sys             - the Python executable
#     tempfile        - temporary output folders
#     pathlib         - file paths

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

import merge_codage as mc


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


# Function: summary
# Purpose:  Write a minimal summary.txt for one repository, as pilot.py would.
#
# Parameters:
#     @param out     - output folder
#     @param repo    - name we asked for (the folder name)
#     @param current - GitHub's current name of the repository
#     @param label   - label to write
def summary(out, repo, current, label):
    d = Path(out) / repo.replace("/", "__", 1)
    d.mkdir(parents=True)
    (d / "summary.txt").write_text(f"Repository:        {current}\nLABEL:             {label}\n", encoding="utf-8")


# Main program -- runs every check and returns True if all of them pass
def main():
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        out, data = Path(tmp) / "output_codage", Path(tmp) / "data" / "codage"
        out.mkdir()
        data.mkdir(parents=True)
        # Pair 1 complete (stopped one renamed), pair 2 stopped repo deleted, pair 3 active not reached
        # before the freeze, pair 4 stopped adoption not reached, pair 5 download error
        summary(out, "s/one", "new/one", "Continued")
        summary(out, "a/one", "a/one", "Continued")
        summary(out, "a/two", "a/two", "Continued")
        summary(out, "s/three", "s/three", "Not included")
        summary(out, "s/four", "s/four", "Adoption not reached")
        summary(out, "a/four", "a/four", "Continued")
        summary(out, "a/five", "a/five", "Continued")
        (out / "label_candidates.log").write_text(
            "2026-12-19 01:00 s/two: FAILED (0.0 min): GitHub API error: Could not resolve to a Repository with the name 's/two'.\n"
            "2026-12-19 01:01 s/five: FAILED (0.5 min): Could not download data from GitHub after 3 attempts.\n")
        (out / "label_candidates_part2.log").write_text(
            "2026-12-19 02:00 a/one: FAILED (0.0 min): GitHub API error: something\n")   # failed once, later downloaded
        rows = []
        for pair in range(1, 6):
            word = ["one", "two", "three", "four", "five"][pair - 1]
            rows += [(f"s/{word}", "DISCONTINUED CANDIDATE", 300, "2025-01-01", pair, "stopped"),
                     (f"a/{word}", "continued candidate", 300, "2025-01-01", pair, "active")]
        # Pairs 6 and 7: CodAGE lists one repository twice (s/six and S/Six), once in each pair
        rows += [("s/six", "DISCONTINUED CANDIDATE", 300, "2025-01-01", 6, "stopped"),
                 ("a/six", "continued candidate", 300, "2025-01-01", 6, "active"),
                 ("s/seven", "DISCONTINUED CANDIDATE", 300, "2025-01-01", 7, "stopped"),
                 ("S/Six", "continued candidate", 300, "2025-01-01", 7, "active")]
        for repo in ("s/six", "a/six", "s/seven"):
            summary(out, repo, repo, "Continued")
        cands = pd.DataFrame(rows, columns=["repo", "status", "max_prs_needed", "since", "pair", "group"])
        cands.to_csv(data / "codage_part1.csv", index=False)

        summaries, failures = mc.read_summaries(out), mc.read_failures(out)
        # 1. Status of each repository
        ok &= check("statuses", [mc.repo_status(r, summaries, failures) for r in
                                 ["s/one", "s/two", "a/three", "s/four", "s/five", "a/one", "s/three"]],
                    ["downloaded", "deleted or private", "not downloaded", "adoption not reached",
                     "download failed", "downloaded", "downloaded"])
        # 2. Duplicate names (capitals ignored) are left out with their pairs; complete = both downloaded
        ok &= check("duplicate names found", sorted(mc.duplicate_names(cands)), ["S/Six", "s/six"])
        pairs = mc.pair_table(cands, summaries, failures)
        ok &= check("complete pairs", pairs.loc[pairs["complete"], "pair"].tolist(), [1])
        ok &= check("duplicate name status", pairs.set_index("pair").loc[[6, 7], ["stopped_status", "active_status"]].values.tolist(),
                    [["duplicate name", "downloaded"], ["downloaded", "duplicate name"]])

        # 3. Windows: matched to pairs through the requested name (renamed repo), incomplete pairs dropped
        samples = pd.DataFrame({"repo": ["new/one", "new/one", "a/one", "a/two", "s/four"],
                                "label": ["Continued", "Discontinued", "Continued", "Continued", "Continued"]})
        windows = mc.attach_pairs(samples, summaries, cands, {1})
        ok &= check("windows of complete pairs, renamed repo matched",
                    windows[["requested_repo", "pair", "group"]].values.tolist(),
                    [["s/one", 1, "stopped"], ["s/one", 1, "stopped"], ["a/one", 1, "active"]])

        # 4. The script end to end
        samples.to_csv(Path(tmp) / "samples_codage.csv", index=False)
        run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "merge_codage.py")],
                             cwd=tmp, capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent)})
        ok &= check("script runs", run.returncode, 0)
        if run.returncode != 0:
            print(run.stderr)
        else:
            ok &= check("outputs", (len(pd.read_csv(Path(tmp) / "pairs_codage.csv")),
                                    len(pd.read_csv(Path(tmp) / "samples_codage_pairs.csv"))), (7, 3))
            ok &= check("reports duplicate names", "Duplicate names (same repository twice in CodAGE): 2" in run.stdout, True)
            ok &= check("reports renamed repositories", "Renamed since CodAGE (matched by the name we asked for): 1" in run.stdout, True)

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
