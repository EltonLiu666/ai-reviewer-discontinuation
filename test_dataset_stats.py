# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Check dataset_stats.py's counting functions on small hand-made tables.
# How-to-run: python test_dataset_stats.py
# Command line parameters:
#     none
# Dependencies (pip install -r requirements.txt):
#     pandas           - data tables
#     dataset_stats.py - the script being tested

import pandas as pd

import dataset_stats as ds


# Function: test_pair_losses
# Purpose:  Check the pair counts and the repositories dropped because their partner was lost.
def test_pair_losses():
    pairs = pd.DataFrame({
        "stopped_status": ["downloaded", "deleted or private", "downloaded"],
        "active_status": ["downloaded", "downloaded", "no CodeRabbit reviews"],
        "complete": [True, False, False]})
    out = ds.pair_losses(pairs)
    assert out["complete_pairs"] == 1 and out["complete_repositories"] == 2
    assert out["partner_lost"] == 2          # one usable repo in each broken pair
    assert out["by_status"]["downloaded"] == 4


# Function: test_download_totals
# Purpose:  Check the PR totals, the full-history count and the download dates.
def test_download_totals():
    labels = pd.DataFrame({"since": ["2025-01-01", None, "2024-06-01"],
                           "prs_downloaded": [10, 20, 30], "eligible_prs": [5, 10, 15],
                           "reviewed_prs": [1, 2, 3], "cutoff": ["2026-12-19", "2026-12-20", "2026-12-19"]})
    out = ds.download_totals(labels)
    assert out["prs_downloaded"] == 60 and out["eligible_prs"] == 30
    assert out["full_history"] == 1
    assert out["download_dates"] == ["2026-12-19", "2026-12-20"]


# Function: test_window_counts
# Purpose:  Check the window, label and repository counts.
def test_window_counts():
    samples = pd.DataFrame({
        "repo": ["a", "a", "b", "c"], "group": ["stopped", "stopped", "active", "active"],
        "label": ["Continued", "Discontinued", "Not included", "Continued"],
        "reason": ["", "", "Needs >=10 eligible PRs", ""],
        "prediction_point": pd.to_datetime(["2025-01-01", "2025-02-01", "2025-01-01", "2025-03-01"])})
    out = ds.window_counts(samples, complete_repositories=4)
    assert out["windows"] == 4 and out["labelled_windows"] == 3
    assert out["no_window"] == 1 and out["windows_but_none_labelled"] == 1
    assert out["analysed"] == 2 and out["analysed_by_group"] == {"stopped": 1, "active": 1}
    assert out["unlabelled_windows_too_few_prs"] == "100%"


# Function: test_rq1_details
# Purpose:  Check the RQ1 details: stops within 6 months, stops at the first point, stops after
#           CodAGE ended, and the range of months observed.
def test_rq1_details():
    repos = pd.DataFrame({"group": ["stopped", "stopped", "active"],
                          "months_to_first_stop": [3.0, 8.0, None], "months_observed": [3.0, 12.0, 20.0]})
    survival = pd.DataFrame({"months": [3.0, 8.0], "stopped": [1, 1]})
    samples = pd.DataFrame({"repo": ["x", "x", "y"], "group": ["active", "active", "stopped"],
                            "label": ["Discontinued"] * 3,
                            "prediction_point": pd.to_datetime(["2026-06-01", "2026-07-01", "2025-01-01"], utc=True)})
    out = ds.rq1_details(repos, survival, samples)
    assert out["stopped_within_6_months"] == 1
    assert out["stops_at_first_point"] == 1 and out["first_point_months"] == 3.0
    assert out["active_group_stops"] == 1 and out["active_stops_after_codage"] == 1
    assert (out["observed_months_min"], out["observed_months_max"]) == (3.0, 20.0)


# Main program -- runs every test_ function, stopping at the first failed check
if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} checks passed")
