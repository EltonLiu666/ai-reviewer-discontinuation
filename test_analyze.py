# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Check analyze.py on SYNTHETIC (made-up) data: ranks, the rank-sum test, the
#             repository table, stop rates, Kaplan-Meier and the renamed-folder lookup. No internet
#             or GitHub token is needed.
# How-to-run: python test_analyze.py
# Command line parameters:
#     none
# Dependencies (pip install -r requirements.txt):
#     pandas     - data tables
#     analyze.py - the script being tested
# Standard libraries required:
#     tempfile   - temporary folders for the renamed-repository check
#     pathlib    - file paths

import tempfile
from pathlib import Path

import pandas as pd

import analyze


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


# Function: window
# Purpose:  Make one rolling-window row that starts on the first day of a 2025 month, with every
#           feature set to 1.0 except review_coverage.
#
# Parameters:
#     @param repo     - repository name
#     @param month    - month of 2025 the window starts in
#     @param label    - window label
#     @param reason   - label reason
#     @param coverage - review_coverage of the window
#     @param switched - 1 if another AI reviewer became active
#
# @return a dict with the window's columns
def window(repo, month, label, reason="", coverage=0.9, switched=0):
    start = pd.Timestamp(f"2025-{month:02d}-01", tz="UTC")
    return {"repo": repo, "window_start": start, "prediction_point": start + pd.Timedelta(days=90),
            "outcome_end": start + pd.Timedelta(days=180), "label": label, "reason": reason,
            "switched": switched,
            **{f: 1.0 for f in analyze.FEATURES}, "review_coverage": coverage}


# Main program -- runs every check and returns True if all of them pass
def main():
    ok = True

    # 1. Ranks: ties share their mean rank
    ok &= check("ranks with ties", analyze.ranks([10, 20, 20, 30]), [1.0, 2.5, 2.5, 4.0])

    # 2. Exact rank-sum p: a=[1,2] vs b=[3,4,5] -> 2 of the 10 splits are as extreme -> 0.2
    ok &= check("exact p", analyze.rank_sum_p([1, 2], [3, 4, 5]), 0.2)
    ok &= check("too few values", analyze.rank_sum_p([1], [3, 4, 5]), None)

    # 3. Repository groups, months to first stop, switch parsing, and the normal-use profile
    #    uses only Continued windows up to the first stop (not the stop windows themselves)
    rows = [window("a/stop", 1, "Continued", coverage=0.95), window("a/stop", 2, "Continued", coverage=0.95),
            window("a/stop", 3, "Transitional",
                   "Reviews early ... New AI reviewer(s) in the outcome window: greptile-apps.", coverage=0.9),
            window("a/stop", 4, "Discontinued", coverage=0.2),
            window("b/never", 1, "Continued"), window("b/never", 2, "Continued"),
            window("c/final", 1, "Continued"), window("c/final", 2, "Transitional")]
    repos = analyze.repo_table(pd.DataFrame(rows)).set_index("repo")
    ok &= check("groups", repos["group"].to_dict(),
                {"a/stop": "stopped", "b/never": "never stopped", "c/final": "final 30 days"})
    ok &= check("months to first stop", repos.loc["a/stop", "months_to_first_stop"], 4.9)   # 1 Jan -> 31 May
    ok &= check("switched to", repos.loc["a/stop", "switched_to"], "greptile-apps")
    ok &= check("normal-use profile excludes stop windows",
                (repos.loc["a/stop", "normal_use_windows"], repos.loc["a/stop", "review_coverage"]), (2, 0.95))

    # 4. RQ1 additions: months observed, restart, second reviewer added while CodeRabbit continues
    ok &= check("months observed (1 Jan -> last prediction point 30 Jun = 180 days)",
                repos.loc["a/stop", "months_observed"], 5.9)
    ok &= check("no restart when no Continued window follows the stop", repos.loc["a/stop", "restarted"], False)
    rows2 = [window("r/restart", 1, "Continued",
                    "At least one review in the final 30 days. New AI reviewer(s) in the outcome window: "
                    "copilot-pull-request-reviewer.", switched=1),
             window("r/restart", 3, "Discontinued"),
             window("r/restart", 5, "Continued"),       # prediction point 30 Jul < 28 Aug: not after the silence
             window("r/restart", 7, "Continued")]       # prediction point 29 Sep >= 28 Aug: restart
    r = analyze.repo_table(pd.DataFrame(rows2)).set_index("repo").loc["r/restart"]
    ok &= check("restart after the 90-day silence", r["restarted"], True)
    ok &= check("added alongside (Continued window with a new reviewer)", r["added_alongside"],
                "copilot-pull-request-reviewer")
    ok &= check("reviewer names parsed", analyze.new_reviewers(pd.Series(
        ["x. New AI reviewer(s) in the outcome window: b-bot, a-bot.", None, "no switch"])), ["a-bot", "b-bot"])

    # 5. Stop rates: stopped group 1/2, active group 1/4; weighted by 100:300 -> (0.5*100 + 0.25*300)/400
    reps = pd.DataFrame({"repo": list("abcdef"),
                         "group": ["stopped", "never stopped", "stopped", "never stopped", "never stopped",
                                   "final 30 days"]})
    groups = dict(zip("abcdef", ["stopped", "stopped", "active", "active", "active", "active"]))
    table, weighted = analyze.stop_rates(reps, groups, {"stopped": 100, "active": 300})
    ok &= check("rate per CodAGE group", table["rate"].tolist(), [0.5, 0.25])
    ok &= check("population-weighted rate", weighted, 0.3125)

    # 6. Kaplan-Meier by hand: stop at 4, censored at 4, stop at 6, censored at 8
    #    t=4: 4 at risk, 1 stop -> 0.75 (the censored one leaves after); t=6: 2 at risk, 1 stop -> 0.375
    km = analyze.kaplan_meier(pd.DataFrame({
        "group": ["stopped", "never stopped", "stopped", "final 30 days"],
        "months_to_first_stop": [4.0, None, 6.0, 7.0],      # a final-30-days repository is censored
        "months_observed": [9.0, 4.0, 9.0, 8.0]}))
    ok &= check("KM still using", km["still_using"].tolist(), [0.75, 0.375, 0.375])
    ok &= check("KM at risk", km["at_risk"].tolist(), [4, 2, 1])
    ok &= check("survival before first event / mid-way", (analyze.survival_at(km, 2), analyze.survival_at(km, 5)),
                (1.0, 0.75))

    # 7. Renamed repository: its prs.csv is under the name we asked for
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "old__name"
        folder.mkdir()
        months = pd.date_range("2025-01-05", periods=4, freq="MS", tz="UTC") + pd.Timedelta(days=4)
        prs = pd.DataFrame([{"created_at": m + pd.Timedelta(hours=h), "eligible": True, "reviewed": True}
                            for m in months for h in range(5)])
        prs.to_csv(folder / "prs.csv", index=False)
        found = analyze.aligned_coverage(tmp, ["new/name"], folders={"new/name": "old/name"})
        missed = analyze.aligned_coverage(tmp, ["new/name"])
    ok &= check("renamed repository found through its requested name", (len(found), len(missed)), (1, 0))

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
