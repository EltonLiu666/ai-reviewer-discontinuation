# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Produce the RQ1 and RQ2 results from the rolling-window samples. RQ1 measures how
#             often repositories stop using CodeRabbit, when they stop, and whether they switch to
#             another AI reviewer. RQ2 compares the normal use of repositories that later stopped
#             with repositories that never stopped.
# How-to-run: python analyze.py
#             python analyze.py --samples samples.csv --out output --dest analysis_pilot
#             The first runs the final data (the 780 CodAGE pairs), the second the 46-repository pilot.
# Command line parameters:
#     --samples - rolling-window samples to read (default samples_codage_pairs.csv, from merge_codage.py)
#     --out     - pilot.py output folder holding <repo>/prs.csv (default output_codage)
#     --dest    - folder to write the results to (default analysis_codage)
# Output files (in --dest):
#     rq1_repos.csv            - one row per repository: stopped or not, months to the first stop,
#                                months observed, switch to another AI reviewer, restart, second reviewer
#     rq1_rates.csv            - stop rate per CodAGE group and the population-weighted rate
#     rq1_survival.csv         - Kaplan-Meier table: share of repositories still using the reviewer
#     rq1_survival.png         - the same as a step chart
#     rq2_comparison.csv       - features of repositories that later stopped vs never stopped
#     coverage_before_stop.png - monthly coverage of the stopped repositories, aligned on the stop
#     summary.md               - the numbers above in a few lines, with the caveats
# Notes:
#     RQ2 counts the REPOSITORY, not the window. Rolling windows of one repository overlap, so each
#     repository is summarised by the median of its Continued windows BEFORE any stop (its normal-use
#     profile). Windows in which the stop has already begun are left out: their features describe
#     the stop, they do not predict it.
#     Groups: "stopped" has at least one Discontinued window; "final 30 days" has Transitional
#     windows only (reviews stopped in the last 30 days of an outcome window); "never stopped" has
#     only Continued windows. RQ2 compares "stopped" with "never stopped". The p-values come from a
#     two-sided exact permutation test on the Mann-Whitney rank sum (no scipy needed), with a normal
#     approximation for large groups.
#     RQ1 rates use the CodAGE samples only (they carry a "group" column). The denominator is the
#     repositories with at least one labelled window: a repository without one was never observable,
#     so it cannot count as "did not stop". The 1:1 matched sample has as many stopped as active
#     candidates, so pooling them overstates how common stopping is. The overall rate weights each
#     CodAGE group's rate by that group's size in the full candidate population (POPULATION).
#     Time to stop uses Kaplan-Meier: repositories that have not stopped count until their last
#     labelled prediction point and then leave the risk set (censored), so short observation periods
#     do not shorten the estimate. The earliest possible stop is 3 months (one 90-day observation window).
# Dependencies (pip install -r requirements.txt):
#     pandas     - data tables
#     matplotlib - charts
#     tabulate   - markdown tables in summary.md (optional)
# Standard libraries required:
#     argparse   - command line parameters
#     itertools  - every split of the pooled ranks for the exact test
#     math       - comb, sqrt and erfc for the rank-sum test
#     pathlib    - file paths

import argparse
import itertools
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Labels that count as a labelled window, and the RQ2 features
LABELLED = ["Continued", "Discontinued", "Transitional"]
FEATURES = ["pr_count", "pr_trend", "review_coverage", "coverage_trend", "comments_per_reviewed_pr",
            "skipped_review_rate", "days_since_last_review", "other_ai_reviewers", "contributors"]
# Size of each CodAGE group in the full candidate population, printed by candidates_codage.py
# (sustained use, before 1:1 matching). Used only to weight the overall stop rate
POPULATION = {"stopped": 1033, "active": 2195}
# Text rolling.py writes in a label reason before the names of new AI reviewers
SWITCH_TEXT = "New AI reviewer(s) in the outcome window:"
# Chart colours: reference palette (dataviz skill), light mode
BLUE, GREY, INK, INK2, GRID, AXIS = "#257de0", "#b3b3b3", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# Statistics -- the rank-sum test used by RQ2


# Function: ranks
# Purpose:  Give each value its rank (1-based) in the sorted order. Tied values share the mean
#           of the ranks they cover.
#
# Parameters:
#     @param values - list of numbers to rank
#
# @return a list of ranks, in the same order as values
def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        # Find the run of tied values starting at position i
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        # Give every tied value the mean rank of the run
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


# Function: rank_sum_p
# Purpose:  Compute the two-sided p-value of the Mann-Whitney rank-sum statistic of a vs b.
#           The test is exact (every split of the pooled ranks) when the number of splits is at
#           most max_exact, and uses the normal approximation otherwise. Missing values are dropped.
#
# Parameters:
#     @param a         - values of the first group
#     @param b         - values of the second group
#     @param max_exact - largest number of splits to enumerate for the exact test
#
# @return the p-value, or None when either group has fewer than 2 values
def rank_sum_p(a, b, max_exact=2_000_000):
    a, b = [x for x in a if pd.notna(x)], [x for x in b if pd.notna(x)]
    n, m = len(a), len(b)
    if n < 2 or m < 2:
        return None
    r = ranks(a + b)
    observed = sum(r[:n])
    expected = n * (n + m + 1) / 2
    dev = abs(observed - expected)
    # Exact test: count the splits at least as far from the expected rank sum as the observed one
    if math.comb(n + m, n) <= max_exact:
        extreme = total = 0
        for idx in itertools.combinations(range(n + m), n):
            total += 1
            if abs(sum(r[i] for i in idx) - expected) >= dev - 1e-9:
                extreme += 1
        return extreme / total
    # Normal approximation for large groups
    var = n * m * (n + m + 1) / 12
    z = dev / math.sqrt(var) if var else 0
    return math.erfc(z / math.sqrt(2))


# RQ1 and RQ2 -- one row per repository


# Function: new_reviewers
# Purpose:  Collect the AI reviewer names listed after SWITCH_TEXT in a set of label reasons.
#           Tested in test_analyze.py.
#
# Parameters:
#     @param reasons - pandas Series of label reasons (missing values are skipped)
#
# @return a sorted list of the reviewer names, each listed once
def new_reviewers(reasons):
    return sorted({part.strip(" .") for reason in reasons.dropna() if SWITCH_TEXT in reason
                   for part in reason.split(SWITCH_TEXT)[1].split(",")})


# Function: repo_table
# Purpose:  Build one row per repository with at least one labelled window: its group (stopped,
#           final 30 days, never stopped), months to the first stop, months observed, reviewer
#           switches, restart, and the median of each feature over its normal-use windows.
#           Pure function, tested in test_analyze.py.
#
# Parameters:
#     @param samples - rolling-window samples (one row per window)
#
# @return a DataFrame with one row per repository
def repo_table(samples):
    labelled = samples[samples["label"].isin(LABELLED)]
    rows = []
    for repo, g in labelled.groupby("repo"):
        g = g.sort_values("prediction_point")
        stops = g[g["label"] != "Continued"]
        group = ("stopped" if (g["label"] == "Discontinued").any()
                 else "final 30 days" if len(stops) else "never stopped")
        first_stop = stops["prediction_point"].min() if len(stops) else None
        # Normal use: Continued windows up to the first stop
        normal = g[g["label"] == "Continued"]
        if first_stop is not None:
            normal = normal[normal["prediction_point"] <= first_stop]
        start = samples.loc[samples["repo"] == repo, "window_start"].min()
        switched_to = new_reviewers(stops["reason"])
        # R3 restart: reviews came back (a Continued window) after the 90-day silence of the first
        # Discontinued window had ended
        disc = g[g["label"] == "Discontinued"]
        restarted = False
        if len(disc):
            after = g[(g["label"] == "Continued") & (g["prediction_point"] >= disc["outcome_end"].iloc[0])]
            restarted = not after.empty
        # R4 second reviewer added while CodeRabbit kept reviewing (Continued windows before any stop)
        alongside = normal[normal["switched"] == 1] if "switched" in normal else normal.iloc[0:0]
        rows.append({
            "repo": repo, "group": group, "labelled_windows": len(g), "normal_use_windows": len(normal),
            "months_to_first_stop": round((first_stop - start).days / 30.44, 1) if first_stop is not None else None,
            "months_observed": round((g["prediction_point"].max() - start).days / 30.44, 1),
            "switched_to": ", ".join(switched_to),
            "restarted": restarted,
            "added_alongside": ", ".join(new_reviewers(alongside["reason"])),
            **normal[FEATURES].median().round(2).to_dict(),
        })
    return pd.DataFrame(rows)


# Function: compare
# Purpose:  Compare each feature between the "stopped" and "never stopped" repositories (RQ2):
#           the median of each group, the number of repositories with a value, and the p-value.
#
# Parameters:
#     @param repos - the repository table from repo_table
#
# @return a DataFrame with one row per feature
def compare(repos):
    a, b = repos[repos["group"] == "stopped"], repos[repos["group"] == "never stopped"]
    rows = []
    for f in FEATURES:
        p = rank_sum_p(a[f].tolist(), b[f].tolist())
        rows.append({"feature": f, "stopped_median": a[f].median(), "never_stopped_median": b[f].median(),
                     "n_stopped": int(a[f].notna().sum()), "n_never_stopped": int(b[f].notna().sum()),
                     "p_exact": round(p, 4) if p is not None else None})
    return pd.DataFrame(rows)


# RQ1 -- how common stopping is, and when


# Function: stop_rates
# Purpose:  Compute the stop rate of each CodAGE group (denominator: repositories with a
#           labelled window) and the overall rate weighted by each group's size in the candidate
#           population. Pure function, tested in test_analyze.py.
#
# Parameters:
#     @param repos      - the repository table from repo_table
#     @param groups     - dict mapping each repository to its CodAGE group (stopped or active)
#     @param population - dict mapping each CodAGE group to its size in the candidate population
#
# @return a tuple (table of rates per group, weighted overall rate or None)
def stop_rates(repos, groups, population=POPULATION):
    cgroup = repos["repo"].map(groups)
    rows = []
    for name, size in population.items():
        sub = repos[cgroup == name]
        stopped = int((sub["group"] == "stopped").sum())
        rows.append({"codage_group": name, "labelled_repos": len(sub), "stopped": stopped,
                     "rate": round(stopped / len(sub), 4) if len(sub) else None, "population": size})
    table = pd.DataFrame(rows)
    # Weight each group's rate by its population size
    valid = table.dropna(subset=["rate"])
    weighted = (valid["rate"] * valid["population"]).sum() / valid["population"].sum() if len(valid) else None
    return table, weighted


# Function: kaplan_meier
# Purpose:  Build the Kaplan-Meier table, in months from the start of sustained use. The event is
#           the first stop of a "stopped" repository; every other repository is censored at its
#           last labelled prediction point. Events at a time are counted before censorings at the
#           same time (the usual convention). Tested in test_analyze.py.
#
# Parameters:
#     @param repos - the repository table from repo_table
#
# @return a DataFrame with one row per time point: at risk, stopped, censored, still using
def kaplan_meier(repos):
    event = repos["group"] == "stopped"
    time = repos["months_to_first_stop"].where(event, repos["months_observed"])
    at_risk, still, rows = len(repos), 1.0, []
    for t in sorted(time.unique()):
        d, c = int(((time == t) & event).sum()), int(((time == t) & ~event).sum())
        if d:
            still *= 1 - d / at_risk
        rows.append({"months": t, "at_risk": at_risk, "stopped": d, "censored": c,
                     "still_using": round(still, 4)})
        # Stopped and censored repositories leave the risk set after this time point
        at_risk -= d + c
    return pd.DataFrame(rows)


# Function: survival_at
# Purpose:  Read the share of repositories still using the reviewer at a given time from the
#           Kaplan-Meier table.
#
# Parameters:
#     @param km     - the table from kaplan_meier
#     @param months - time in months from the start of sustained use
#
# @return the share still using it (1.0 before the first time point)
def survival_at(km, months):
    before = km[km["months"] <= months]
    return float(before["still_using"].iloc[-1]) if len(before) else 1.0


# Function: draw_survival
# Purpose:  Draw the Kaplan-Meier table as a step chart (Figure 2 in the report) and save it.
#
# Parameters:
#     @param km   - the table from kaplan_meier
#     @param path - output image file path
def draw_survival(km, path):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    # Every repository is still using CodeRabbit at month 0
    xs = [0] + km["months"].tolist()
    ys = [100] + (km["still_using"] * 100).tolist()
    ax.step(xs, ys, where="post", color=BLUE, linewidth=2)
    # Mark the earliest stop the windows can detect
    ax.axvline(3, color=AXIS, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(3.2, 101, "earliest detectable stop (3 months)", color=INK2, fontsize=8, va="bottom")
    ax.set_xlim(0, max(xs) + 0.5)
    ax.set_ylim(min(ys) - 5, 106)
    ax.set_xlabel("Months since the start of sustained CodeRabbit use", color=INK2, fontsize=9)
    ax.set_ylabel("Repositories still using it (%)", color=INK2, fontsize=9)
    ax.set_title(f"Kaplan-Meier: CodeRabbit use over time ({int(km['at_risk'].iloc[0])} repositories, "
                 f"{int(km['stopped'].sum())} stops)", loc="left", color=INK, fontsize=11, pad=10)
    # Quiet frame: light grid, no box
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# Chart -- monthly coverage of stopped repositories, aligned on the last month of sustained use


# Function: aligned_coverage
# Purpose:  Compute the monthly CodeRabbit coverage of each repository, counted in months from
#           its last month with at least 5 eligible PRs and at least 50% coverage. Months with
#           fewer than 5 eligible PRs are left out.
#
# Parameters:
#     @param out_dir - pilot.py output folder holding <repo>/prs.csv
#     @param repos   - repositories to include
#     @param before  - number of months to keep before the last sustained month
#     @param after   - number of months to keep after it
#     @param folders - dict mapping a repository to the name its download folder was made with
#                      (renamed repositories keep the name we asked for, so their current name
#                      does not find the folder)
#
# @return a dict mapping each repository to a Series of coverage by relative month
def aligned_coverage(out_dir, repos, before=12, after=3, folders=None):
    folders = folders or {}
    lines = {}
    for repo in repos:
        path = Path(out_dir) / folders.get(repo, repo).replace("/", "__") / "prs.csv"
        if not path.exists():
            continue
        # Monthly share of eligible PRs reviewed
        df = pd.read_csv(path, parse_dates=["created_at"])
        df = df[df["eligible"]]
        df["month"] = df["created_at"].dt.tz_convert(None).dt.to_period("M")
        monthly = df.groupby("month")["reviewed"].agg(["count", "mean"])
        monthly = monthly[monthly["count"] >= 5]
        sustained = monthly[monthly["mean"] >= 0.5]
        if sustained.empty:
            continue
        # Last month with >= 50% coverage; a stray review months after the real stop must not move it
        last = sustained.index.max()
        rel = {(m - last).n: c for m, c in monthly["mean"].items() if -before <= (m - last).n <= after}
        lines[repo] = pd.Series(rel).sort_index()
    return lines


# Function: draw
# Purpose:  Draw the coverage of each stopped repository in grey and their median in blue
#           (Figure 3 in the report) and save the chart.
#
# Parameters:
#     @param lines - the dict from aligned_coverage
#     @param path  - output image file path
#     @param total - number of stopped repositories, shown in the label (optional)
def draw(lines, path, total=None):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    # One grey line per repository, then the median on top
    for s in lines.values():
        ax.plot(s.index, s.values * 100, color=GREY, linewidth=1, alpha=0.9, zorder=1)
    median = pd.DataFrame(lines).median(axis=1).sort_index()
    ax.plot(median.index, median.values * 100, color=BLUE, linewidth=2.2, zorder=2,
            marker="o", markersize=4, markeredgecolor="white", markeredgewidth=1.2)
    of = f" (of {total} stopped)" if total else ""
    ax.text(-6, 104, f"median of {len(lines)} repositories{of}", color=BLUE, fontsize=9, ha="center", va="bottom")
    ax.text(-6, 60, "grey: each repository", color=INK2, fontsize=8, ha="center")
    # Mark the stop, just after the last sustained month
    ax.axvline(0.5, color=AXIS, linewidth=1, linestyle=(0, (3, 3)), zorder=0)
    ax.text(0.65, 85, "stopped", color=INK2, fontsize=9, va="center")
    ax.set_xlim(median.index.min() - 0.3, median.index.max() + 0.3)
    ax.set_ylim(-3, 112)
    ax.set_xlabel("Months relative to the last month with >= 50% CodeRabbit coverage", color=INK2, fontsize=9)
    ax.set_ylabel("Eligible PRs reviewed (%)", color=INK2, fontsize=9)
    ax.set_title("CodeRabbit keeps reviewing almost every PR until it stops", loc="left",
                 color=INK, fontsize=11, pad=10)
    # Quiet frame: light grid, no box
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# Function: table_text
# Purpose:  Turn a table into text for summary.md: a markdown table when the optional tabulate
#           package is installed, otherwise plain text in a code block.
#
# Parameters:
#     @param df - the table to turn into text
#
# @return the table as text
def table_text(df):
    try:
        return df.to_markdown(index=False)        # needs the optional "tabulate" package
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


# Main program
def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="RQ1/RQ2 results from rolling-window samples")
    parser.add_argument("--samples", default="samples_codage_pairs.csv")
    parser.add_argument("--out", default="output_codage", help="pilot.py output folder (for prs.csv)")
    parser.add_argument("--dest", default="analysis_codage")
    args = parser.parse_args()

    # Load the samples and create the output folder
    samples = pd.read_csv(args.samples, parse_dates=["window_start", "prediction_point", "outcome_end"])
    dest = Path(args.dest)
    dest.mkdir(exist_ok=True)

    # Repository table, RQ2 comparison and the coverage chart
    repos = repo_table(samples)
    repos.to_csv(dest / "rq1_repos.csv", index=False)
    comparison = compare(repos)
    comparison.to_csv(dest / "rq2_comparison.csv", index=False)
    stopped = repos[repos["group"] == "stopped"]
    folders = (dict(zip(samples["repo"], samples["requested_repo"]))
               if "requested_repo" in samples else None)
    lines = aligned_coverage(args.out, stopped["repo"], folders=folders)
    if lines:
        draw(lines, dest / "coverage_before_stop.png", total=len(stopped))

    # Kaplan-Meier table and chart
    km = kaplan_meier(repos)
    km.to_csv(dest / "rq1_survival.csv", index=False)
    draw_survival(km, dest / "rq1_survival.png")
    below_half = km[km["still_using"] <= 0.5]
    km_median = f"{below_half['months'].iloc[0]:.1f} months" if len(below_half) else "not reached"

    # Stop rates per CodAGE group (CodAGE samples only)
    rate_lines = []
    if "group" in samples:
        groups = dict(zip(samples["repo"], samples["group"]))
        rates, weighted = stop_rates(repos, groups)
        rates.to_csv(dest / "rq1_rates.csv", index=False)
        rate_lines = [f"- CodAGE {r.codage_group}: {r.stopped} of {r.labelled_repos} stopped ({r.rate:.1%})"
                      for r in rates.itertuples()]
        rate_lines.append(f"- overall, weighted by the candidate population "
                          f"({POPULATION['stopped']:,} stopped : {POPULATION['active']:,} active): {weighted:.1%}")

    # Counts used in the summary
    counts = repos["group"].value_counts()
    months = stopped["months_to_first_stop"]
    switched = stopped[stopped["switched_to"] != ""]
    reviewer_counts = (switched["switched_to"].str.split(", ").explode().value_counts())
    alongside = repos[repos["added_alongside"] != ""]

    # Write summary.md and print it
    text = [
        "# First results (rolling prediction points)",
        "",
        f"Repositories with at least one labelled window: {len(repos)}",
        f"- stopped (a Discontinued window): {counts.get('stopped', 0)}",
        f"- reviews stopped only in a final 30-day period (Transitional): {counts.get('final 30 days', 0)}",
        f"- never stopped: {counts.get('never stopped', 0)}",
        "",
        *(["", "## RQ1: how common is stopping (denominator: repositories with a labelled window)", "",
           *rate_lines] if rate_lines else []),
        "",
        "## RQ1: when (months from the start of sustained use)",
        "",
        f"Kaplan-Meier, {len(repos)} repositories, {len(stopped)} stops, the rest censored at their last "
        f"labelled window (observed {repos['months_observed'].median():.1f} months, median):",
        *[f"- still using after {m} months: {survival_at(km, m):.1%}" for m in (6, 12, 18, 24)],
        f"- median time to stop: {km_median}",
        f"Among the {len(stopped)} that stopped only: median {months.median():.1f} months "
        f"(range {months.min():.1f}-{months.max():.1f}; 3 months is the earliest detectable stop).",
        f"Restarted (reviews back after the first 90-day silence): {int(stopped['restarted'].sum())} "
        f"of {len(stopped)}.",
        "",
        "## RQ1: switching",
        "",
        f"- replaced (another AI reviewer appears when CodeRabbit stops): {len(switched)} of {len(stopped)}"
        + (f" ({', '.join(f'{k} {v}' for k, v in reviewer_counts.items())})" if len(switched) else ""),
        f"- dropped (no new AI reviewer in the stop window): {len(stopped) - len(switched)} of {len(stopped)}",
        f"- added alongside (a second AI reviewer while CodeRabbit kept reviewing): {len(alongside)} of "
        f"{len(repos)} repositories",
        f"Coverage-before-stop chart: {len(lines)} of {len(stopped)} stopped repositories"
        + (" (the rest never had a month with >= 5 eligible PRs and >= 50% coverage)." if len(lines) < len(stopped)
           else "."),
        "",
        "## RQ2: normal-use profile, stopped vs never stopped (one row per repository)",
        "",
        table_text(comparison),
        "",
        "Caveats:",
        f"- Exploratory: {counts.get('stopped', 0)} vs {counts.get('never stopped', 0)} repositories; "
        f"p-values are not corrected for testing {len(FEATURES)} features.",
        *(["- Candidates are CodAGE repositories with sustained CodeRabbit use, matched 1:1 (stopped vs",
           "  active) on adoption month and size (candidates_codage.py); deleted, private and duplicate",
           "  repositories are left out with their pairs (merge_codage.py)."]
          if "group" in samples else
          ["- Never-stopped candidates were labelled smallest download first (label_candidates.py, default",
           "  order), so small repositories may be over-represented: check size differences (pr_count,",
           "  contributors, days_since_last_review) before treating them as findings.",
           "- Candidates come from a sample of busy CodeRabbit repositories (find_repos.py)."]),
    ]
    (dest / "summary.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
