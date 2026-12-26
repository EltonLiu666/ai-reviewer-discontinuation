# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Check rolling.py on SYNTHETIC (made-up) data, built with test_pilot.py's helpers.
#             No internet or GitHub token is needed.
# How-to-run: python test_rolling.py
# Command line parameters:
#     none
# Dependencies (pip install -r requirements.txt):
#     pilot.py      - builds the PR table
#     rolling.py    - the script being tested
#     test_pilot.py - helpers that make synthetic PRs, and check

import pilot
import rolling
from test_pilot import CUTOFF, check, make_pr, make_raw


# Function: table
# Purpose:  Build pilot.py's PR table from synthetic PRs.
#
# Parameters:
#     @param prs - PRs made with make_pr
#
# @return the PR table
def table(prs):
    return pilot.build_pr_table(make_raw(prs), "coderabbitai")


# Main program -- runs every check and returns True if all of them pass
def main():
    ok = True

    # 1. Used for 300 days, then stopped while PRs continue (the cosmos-sdk / Checkmate case):
    #    early windows are Continued, later ones Discontinued; the single pair would only say Continued
    prs = [make_pr(d + 1, d, reviewers=("coderabbitai",) if d < 300 else ()) for d in range(0, 480)]
    df = table(prs)
    samples, _ = rolling.rolling_samples(df, CUTOFF, hit_cap=False)
    labels = samples["label"].tolist()
    ok &= check("single pair says Continued", pilot.label_pair(df, CUTOFF)["label"], "Continued")
    ok &= check("first window Continued", labels[0], "Continued")
    ok &= check("later stop found", "Discontinued" in labels, True)
    ok &= check("Continued before Discontinued", labels.index("Discontinued") > labels.index("Continued"), True)

    # 2. Every window ends before the cut-off, and windows are --step days apart
    ok &= check("all windows end before cut-off", bool((samples["outcome_end"] <= CUTOFF).all()), True)
    gaps = samples["window_start"].diff().dropna().dt.days.unique().tolist()
    ok &= check("30-day step", gaps, [30])

    # 3. No leakage: the Discontinued windows' features only use reviews before their prediction point,
    #    so days_since_last_review is the time from the last review (day 299.1) to the prediction point
    first_disc = samples[samples["label"] == "Discontinued"].iloc[0]
    expected = round((first_disc["prediction_point"] - pilot.parse_time(
        "2025-10-27T02:24:00Z")).total_seconds() / 86400, 1)   # day 299.1 after 2025-01-01
    ok &= check("no leakage in rolling features", first_disc["days_since_last_review"], expected)

    # 4. Capped download, reviewer already sustained in the oldest (partial) month: label_pair gives
    #    "Adoption not reached", rolling starts at the first complete month and records adoption_known=False
    prs = [make_pr(d + 1, d, reviewers=("coderabbitai",)) for d in range(10, 400)]   # data starts 11 Jan
    df = table(prs)
    samples, _ = rolling.rolling_samples(df, CUTOFF, hit_cap=True)
    ok &= check("capped: single pair", pilot.label_pair(df, CUTOFF, hit_cap=True)["label"], "Adoption not reached")
    ok &= check("capped: starts at first complete month",
                (samples["window_start"].iloc[0].date().isoformat(), bool(samples["adoption_known"].iloc[0])),
                ("2025-02-01", False))

    # 5. No reviewer activity -> no windows, with a reason
    samples, note = rolling.rolling_samples(table([make_pr(1, 0)]), CUTOFF, hit_cap=False)
    ok &= check("no activity", (samples.empty, "never reviewed" in note), (True, True))

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
