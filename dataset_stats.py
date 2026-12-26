# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Print the numbers in the report that the other scripts do not print. Most numbers
#             are printed by analyze.py (RQ1, RQ2) and rq3_codage.py (RQ3); this script prints the
#             rest: the dataset numbers in Section 4 and a few RQ1 details in Sections 5.1 and 6.1.
#             Each line names the report section it belongs to.
# How-to-run: python dataset_stats.py
#             Run analyze.py first, because this script reads two of its output files.
# Command line parameters:
#     none
# Input files (all in the repository, no download and no output_codage/ needed):
#     data/codage/coderabbit_repos.csv, coderabbit_monthly.csv, candidates_codage.csv
#     pairs_codage.csv, labels_codage.csv, samples_codage_pairs.csv
#     analysis_codage/rq1_repos.csv, rq1_survival.csv (from analyze.py)
# Output files:
#     analysis_codage/dataset_stats.md - the same lines that are printed
# Dependencies (pip install -r requirements.txt):
#     pandas            - data tables
#     candidates_codage - this repository's script, for the sustained-use groups
# Standard libraries required:
#     pathlib           - file paths

from pathlib import Path

import pandas as pd

import candidates_codage

# Labels that count as a labelled window, and the day CodAGE ends
LABELLED = ["Continued", "Discontinued", "Transitional"]
CODAGE_END = pd.Timestamp("2026-04-15", tz="UTC")


# Pure functions -- one per group of numbers, tested in test_dataset_stats.py


# Function: pair_losses
# Purpose:  Count the repositories in the pairs, how each one ended up (downloaded, deleted or
#           private, and so on), the complete pairs, and the usable repositories dropped because
#           their partner was lost.
#
# Parameters:
#     @param pairs - pairs_codage.csv: one row per pair, with a status for each side
#
# @return a dict of the counts
def pair_losses(pairs):
    status = pd.concat([pairs["stopped_status"], pairs["active_status"]])
    incomplete = pairs[~pairs["complete"]]
    usable_side = pd.concat([incomplete["stopped_status"], incomplete["active_status"]])
    return {
        "pairs": len(pairs),
        "repositories": 2 * len(pairs),
        "complete_pairs": int(pairs["complete"].sum()),
        "complete_repositories": 2 * int(pairs["complete"].sum()),
        "by_status": status.value_counts().to_dict(),
        # Downloaded and usable, but dropped because the partner was lost
        "partner_lost": int((usable_side == "downloaded").sum()),
    }


# Function: download_totals
# Purpose:  Total the downloaded, eligible and reviewed pull requests, count the repositories
#           downloaded again without a date limit, and list the download dates.
#
# Parameters:
#     @param labels - labels_codage.csv: one row per downloaded repository
#
# @return a dict of the totals and dates
def download_totals(labels):
    since = pd.to_datetime(labels["since"], errors="coerce")
    return {
        "downloaded_repositories": len(labels),
        "prs_downloaded": int(labels["prs_downloaded"].sum()),
        "eligible_prs": int(labels["eligible_prs"].sum()),
        "reviewed_prs": int(labels["reviewed_prs"].sum()),
        "full_history": int(since.isna().sum()),           # no date limit: downloaded again in full
        "since_first": since.min(), "since_last": since.max(),
        "download_dates": sorted(labels["cutoff"].dropna().unique()),
    }


# Function: window_counts
# Purpose:  Count the windows and labels, the repositories with and without a labelled window,
#           and the analysed repositories in each CodAGE group.
#
# Parameters:
#     @param samples               - samples_codage_pairs.csv: one row per rolling window
#     @param complete_repositories - number of repositories in the complete pairs
#
# @return a dict of the counts
def window_counts(samples, complete_repositories):
    labelled = samples[samples["label"].isin(LABELLED)]
    with_window = samples["repo"].nunique()
    analysed = labelled["repo"].nunique()
    no_label = samples[~samples["repo"].isin(labelled["repo"])]
    few_prs = no_label["reason"].fillna("").str.startswith("Needs >=")
    return {
        "windows": len(samples),
        "labels": samples["label"].value_counts().to_dict(),
        "labelled_windows": len(labelled),
        "repositories_with_window": with_window,
        "no_window": complete_repositories - with_window,
        "windows_but_none_labelled": with_window - analysed,
        "unlabelled_windows_too_few_prs": f"{few_prs.mean():.0%}" if len(no_label) else "-",
        "analysed": analysed,
        "analysed_by_group": labelled.drop_duplicates("repo")["group"].value_counts().to_dict(),
        "last_labelled_prediction_point": labelled["prediction_point"].max(),
    }


# Function: rq1_details
# Purpose:  Compute the RQ1 numbers used in Sections 5.1 and 6.1 that analyze.py does not print:
#           the range of months observed, stops within 6 months, stops at the first possible
#           point, and CodAGE-active repositories that stopped after CodAGE ended.
#
# Parameters:
#     @param repos    - analysis_codage/rq1_repos.csv from analyze.py
#     @param survival - analysis_codage/rq1_survival.csv from analyze.py
#     @param samples  - samples_codage_pairs.csv: one row per rolling window
#
# @return a dict of the numbers
def rq1_details(repos, survival, samples):
    stopped = repos[repos["group"] == "stopped"]
    disc = samples[samples["label"] == "Discontinued"]
    first_disc = disc.groupby(["repo", "group"])["prediction_point"].min().reset_index()
    active_stops = first_disc[first_disc["group"] == "active"]
    return {
        "observed_months_min": repos["months_observed"].min(),
        "observed_months_max": repos["months_observed"].max(),
        "stopped_within_6_months": int((stopped["months_to_first_stop"] <= 6).sum()),
        "stops_at_first_point": int(survival["stopped"].iloc[0]),
        "first_point_months": float(survival["months"].iloc[0]),
        "active_group_stops": len(active_stops),
        "active_stops_after_codage": int((active_stops["prediction_point"] >= CODAGE_END).sum()),
    }


# Main program
def main():
    # Load the CodAGE tables and the candidates
    data = Path("data/codage")
    monthly = pd.read_csv(data / "coderabbit_monthly.csv")
    totals = pd.read_csv(data / "coderabbit_repos.csv")
    cands = pd.read_csv(data / "candidates_codage.csv")
    groups = candidates_codage.classify(monthly)["group"].value_counts()
    sizes = cands.groupby("group")["prs_per_month"].median()

    # Compute each group of numbers
    p = pair_losses(pd.read_csv("pairs_codage.csv"))
    d = download_totals(pd.read_csv("labels_codage.csv"))
    samples = pd.read_csv("samples_codage_pairs.csv", parse_dates=["prediction_point"])
    w = window_counts(samples, p["complete_repositories"])
    r = rq1_details(pd.read_csv("analysis_codage/rq1_repos.csv"),
                    pd.read_csv("analysis_codage/rq1_survival.csv"), samples)
    s = p["by_status"]

    # One line per number, grouped by report section
    lines = [
        "# Dataset and RQ1 numbers used in the report (dataset_stats.py)",
        "",
        "## 4.1 Selecting repositories from CodAGE",
        f"- CodAGE repositories with CodeRabbit activity: {len(totals):,}",
        f"- sustained use: {groups.sum():,} ({groups.get('stopped', 0):,} stopped, {groups.get('active', 0):,} active)",
        f"- matched pairs: {cands['pair'].nunique():,}; stopped repositories without a partner: "
        f"{groups.get('stopped', 0) - cands['pair'].nunique():,}",
        f"- median reviewed PRs per month after matching: stopped {sizes.get('stopped', float('nan')):.1f}, "
        f"active {sizes.get('active', float('nan')):.1f}",
        "",
        "## 4.2 Downloading the pull requests",
        f"- repositories in the pairs: {p['repositories']:,}",
        f"- deleted or private: {s.get('deleted or private', 0)}; download failed: {s.get('download failed', 0)}; "
        f"duplicate names: {s.get('duplicate name', 0)}",
        f"- downloaded repositories: {d['downloaded_repositories']:,}; pull requests: {d['prs_downloaded']:,}",
        f"- download dates (data cut-off): {', '.join(d['download_dates'])}",
        f"- download start dates (3 months before adoption): {d['since_first']:%Y-%m} to {d['since_last']:%Y-%m}; "
        f"downloaded again without a date limit: {d['full_history']}",
        f"- last labelled prediction point: {w['last_labelled_prediction_point']:%Y-%m-%d}",
        "",
        "## 4.3 Which pull requests count",
        f"- eligible pull requests: {d['eligible_prs']:,} of {d['prs_downloaded']:,} "
        f"({d['eligible_prs'] / d['prs_downloaded']:.0%}); reviewed by CodeRabbit: {d['reviewed_prs']:,}",
        "",
        "## 4.4 Rolling windows and labels",
        f"- windows: {w['windows']:,}; labelled: {w['labelled_windows']:,}",
        "- " + "; ".join(f"{k}: {v:,}" for k, v in w["labels"].items()),
        "",
        "## 4.5 Final dataset",
        f"- no CodeRabbit reviews in the download: {s.get('no CodeRabbit reviews', 0)}; "
        f"partner lost: {p['partner_lost']}",
        f"- complete pairs: {p['complete_pairs']:,} ({p['complete_repositories']:,} repositories)",
        f"- no window: {w['no_window']}; windows but none labelled: {w['windows_but_none_labelled']} "
        f"({w['unlabelled_windows_too_few_prs']} of their windows had too few eligible PRs)",
        f"- analysed repositories: {w['analysed']:,} "
        f"({w['analysed_by_group'].get('stopped', 0)} CodAGE stopped, {w['analysed_by_group'].get('active', 0)} active); "
        f"labelled windows: {w['labelled_windows']:,}",
        "",
        "## 5.1 and 6.1 RQ1 details (the rest is in summary.md from analyze.py)",
        f"- months observed per repository: {r['observed_months_min']} to {r['observed_months_max']}",
        f"- stopped within 6 months: {r['stopped_within_6_months']}",
        f"- stops at the first possible point ({r['first_point_months']} months): {r['stops_at_first_point']}",
        f"- CodAGE active repositories that stopped: {r['active_group_stops']}, "
        f"of which after CodAGE ended: {r['active_stops_after_codage']}",
    ]
    # Save and print
    text = "\n".join(lines) + "\n"
    Path("analysis_codage/dataset_stats.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
