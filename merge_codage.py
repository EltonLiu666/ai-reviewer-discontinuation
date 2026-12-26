# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Find which CodAGE pairs made it through the download, and give the rolling windows
#             of the complete pairs their pair number and group.
# How-to-run: Run after everyone's output_codage/ folders are copied into one output_codage/ and
#             rolling.py has made samples_codage.csv:
#             python label_candidates.py --collect-only --candidates data/codage/codage_part*.csv
#             python rolling.py --out output_codage --samples samples_codage.csv
#             python merge_codage.py
# Command line parameters:
#     --out        - pilot.py output folder (default output_codage)
#     --candidates - the part files from split_codage.py (default data/codage/codage_part*.csv)
#     --samples    - rolling windows from rolling.py --out output_codage (default samples_codage.csv)
# Output files:
#     pairs_codage.csv         - one row per pair: both repositories, their status and label, and
#                                whether the pair is complete
#     samples_codage_pairs.csv - rolling windows of complete pairs, with requested_repo, pair and
#                                group (RQ3 keeps a pair's windows in the same cross-validation fold)
# Notes:
#     1. Each repository of the part files gets a status:
#        downloaded            - a summary.txt with a usable result
#        deleted or private    - "Could not resolve to a Repository" in a log (GitHub has no such
#                                public repository any more)
#        download failed       - another error in a log
#        not downloaded        - no summary and no log line (not reached before the data freeze)
#        adoption not reached  - sustained use started before even the whole downloaded history
#        no CodeRabbit reviews - no CodeRabbit review in the downloaded PRs (e.g. archived, 0 PRs)
#        duplicate name        - CodAGE lists the same repository under two capitalisations (GitHub
#                                names are case-insensitive), e.g. sweetmantech/IN_PROCESS (stopped)
#                                and sweetmantech/in_process (active). Its activity was split in two,
#                                and on macOS both names share one folder, so these repositories and
#                                their pairs are left out.
#        The logs are every output_codage/label_candidates*.log (rename each person's log when
#        merging, e.g. label_candidates_part2.log, so they do not overwrite each other).
#     2. A pair is complete when BOTH repositories are "downloaded". Only complete pairs are used,
#        because the matched comparison needs both sides.
#     3. Renamed repositories: summary.txt and rolling.py use GitHub's CURRENT name (cosmos/ibc-go
#        is now lfdt-ibc/ibc-go); the folder name is the name we asked for. Windows are matched to
#        pairs through the folder name.
# Dependencies (pip install -r requirements.txt):
#     pandas              - data tables
#     label_candidates.py - this repository's script, for reading summaries and candidates files
# Standard libraries required:
#     argparse            - command line parameters
#     re                  - reads the FAILED lines of the logs
#     pathlib             - file paths

import argparse
import re
from pathlib import Path

import pandas as pd

from label_candidates import parse_summary, read_candidates

# Labels that mean a download cannot be used, and the labels that count as a labelled window
UNUSABLE = {"Adoption not reached": "adoption not reached", "No activity": "no CodeRabbit reviews"}
LABELLED = ["Continued", "Discontinued", "Transitional"]


# Function: read_summaries
# Purpose:  Read the current name and label of every downloaded repository from
#           <out>/<owner>__<name>/summary.txt.
#
# Parameters:
#     @param out - pilot.py output folder
#
# @return a dict mapping each requested repository to (current name, label)
def read_summaries(out):
    found = {}
    for path in Path(out).glob("*/summary.txt"):
        row = parse_summary(path.read_text(encoding="utf-8"))
        found[path.parent.name.replace("__", "/", 1)] = (row.get("repo"), row.get("label"))
    return found


# Function: read_failures
# Purpose:  Read the failed downloads from the FAILED lines of every <out>/label_candidates*.log.
#
# Parameters:
#     @param out - pilot.py output folder
#
# @return a dict mapping each failed repository to "deleted or private" or "download failed"
def read_failures(out):
    failures = {}
    for log in sorted(Path(out).glob("label_candidates*.log")):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^\S+ \S+ (\S+): FAILED", line)
            if m:
                failures[m.group(1)] = ("deleted or private" if "Could not resolve to a Repository" in line
                                        else "download failed")
    return failures


# Function: duplicate_names
# Purpose:  Find the repositories whose name appears more than once when capitals are ignored.
#           Tested in test_merge_codage.py.
#
# Parameters:
#     @param cands - the candidates table
#
# @return a set of the duplicated repository names, in every spelling
def duplicate_names(cands):
    lower = cands["repo"].str.lower()
    return set(cands.loc[lower.duplicated(keep=False), "repo"])


# Function: repo_status
# Purpose:  Give one requested repository its status (see Notes 1 at the top). Pure function,
#           tested in test_merge_codage.py.
#
# Parameters:
#     @param repo       - requested repository as "owner/name"
#     @param summaries  - the dict from read_summaries
#     @param failures   - the dict from read_failures
#     @param duplicates - the set from duplicate_names
#
# @return the status text
def repo_status(repo, summaries, failures, duplicates=frozenset()):
    if repo in duplicates:
        return "duplicate name"
    if repo in summaries:
        return UNUSABLE.get(summaries[repo][1], "downloaded")
    return failures.get(repo, "not downloaded")


# Function: pair_table
# Purpose:  Build one row per pair with both repositories' status and label, and whether the pair
#           is complete.
#
# Parameters:
#     @param cands     - the candidates table
#     @param summaries - the dict from read_summaries
#     @param failures  - the dict from read_failures
#
# @return a DataFrame with one row per pair
def pair_table(cands, summaries, failures):
    duplicates = duplicate_names(cands)
    rows = []
    for pair, g in cands.groupby("pair", sort=True):
        row = {"pair": pair}
        for group in ("stopped", "active"):
            repo = g.loc[g["group"] == group, "repo"].iloc[0]
            row[f"{group}_repo"] = repo
            row[f"{group}_status"] = repo_status(repo, summaries, failures, duplicates)
            row[f"{group}_label"] = summaries.get(repo, (None, None))[1]
        row["complete"] = row["stopped_status"] == "downloaded" and row["active_status"] == "downloaded"
        rows.append(row)
    return pd.DataFrame(rows)


# Function: attach_pairs
# Purpose:  Keep the rolling windows of complete pairs and add requested_repo, pair and group.
#           Windows carry GitHub's current name, so they are matched through the requested name.
#
# Parameters:
#     @param samples        - rolling windows from rolling.py
#     @param summaries      - the dict from read_summaries
#     @param cands          - the candidates table
#     @param complete_pairs - pair numbers of the complete pairs
#
# @return a DataFrame of the windows of complete pairs
def attach_pairs(samples, summaries, cands, complete_pairs):
    current_to_requested = {current: requested for requested, (current, _) in summaries.items()}
    info = cands.set_index("repo")[["pair", "group"]]
    s = samples.assign(requested_repo=samples["repo"].map(current_to_requested))
    s = s.join(info, on="requested_repo")
    return s[s["pair"].isin(complete_pairs)].reset_index(drop=True)


# Main program
def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Complete CodAGE pairs and their rolling windows")
    parser.add_argument("--out", default="output_codage")
    parser.add_argument("--candidates", nargs="+",
                        default=sorted(str(p) for p in Path("data/codage").glob("codage_part*.csv")))
    parser.add_argument("--samples", default="samples_codage.csv", help="from rolling.py --out output_codage")
    args = parser.parse_args()

    # Status of every repository and pair
    cands = read_candidates(args.candidates)
    summaries, failures = read_summaries(args.out), read_failures(args.out)
    pairs = pair_table(cands, summaries, failures)
    pairs.to_csv("pairs_codage.csv", index=False)

    # Report the pairs, statuses, renames and duplicates
    statuses = pd.concat([pairs["stopped_status"], pairs["active_status"]]).value_counts()
    print(f"{len(pairs)} pairs, {int(pairs['complete'].sum())} complete (both repositories downloaded).")
    print("Repositories by status:\n" + statuses.to_string())
    renamed = sum(1 for requested, (current, _) in summaries.items() if current and current != requested)
    print(f"Renamed since CodAGE (matched by the name we asked for): {renamed}")
    print(f"Duplicate names (same repository twice in CodAGE): {len(duplicate_names(cands))} "
          "repositories; their pairs are left out")

    # Windows of complete pairs, when rolling.py has made them
    if Path(args.samples).exists():
        out = attach_pairs(pd.read_csv(args.samples), summaries, cands, set(pairs.loc[pairs["complete"], "pair"]))
        out.to_csv("samples_codage_pairs.csv", index=False)
        used = out[out["label"].isin(LABELLED)]
        print(f"\n{len(out)} rolling windows from complete pairs; {len(used)} labelled:")
        print(used.groupby("group")["label"].value_counts().unstack(fill_value=0).to_string())
        stopped = used[used["label"] == "Discontinued"].groupby("group")["requested_repo"].nunique()
        print("Repositories with at least one Discontinued window: "
              + ", ".join(f"{g} {int(stopped.get(g, 0))}" for g in ("stopped", "active")))
        print("Saved pairs_codage.csv and samples_codage_pairs.csv")
    else:
        print(f"\n{args.samples} not found: run rolling.py --out output_codage --samples {args.samples} first.")
        print("Saved pairs_codage.csv")


if __name__ == "__main__":
    main()
