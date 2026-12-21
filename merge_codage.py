"""
merge_codage.py - COIS-3060H: which CodAGE pairs made it, and their rolling windows with pair ids

Run after everyone's output_codage/ folders are copied into one output_codage/ and rolling.py has
made samples_codage.csv:

    python label_candidates.py --collect-only --candidates data/codage/codage_part*.csv
    python rolling.py --out output_codage --samples samples_codage.csv
    python merge_codage.py

1. Each repository of the part files gets a status:
       downloaded                 a summary.txt with a usable result
       deleted or private         "Could not resolve to a Repository" in a log (GitHub has no such
                                  public repository any more)
       download failed            another error in a log
       not downloaded             no summary and no log line (not reached before the data freeze)
       adoption not reached       sustained use started before even the whole downloaded history
       no CodeRabbit reviews      no CodeRabbit review in the downloaded PRs (e.g. archived, 0 PRs)
       duplicate name             CodAGE lists the same repository under two capitalisations (GitHub
                                  names are case-insensitive), e.g. sweetmantech/IN_PROCESS (stopped)
                                  and sweetmantech/in_process (active). Its activity was split in two,
                                  and on macOS both names share one folder, so these repositories and
                                  their pairs are left out.
   Logs: every output_codage/label_candidates*.log (rename each person's log when merging, e.g.
   label_candidates_part2.log, so they do not overwrite each other).

2. A pair is complete when BOTH repositories are "downloaded". Only complete pairs are used, because
   the matched comparison needs both sides.

3. Renamed repositories: summary.txt and rolling.py use GitHub's CURRENT name (cosmos/ibc-go is now
   lfdt-ibc/ibc-go); the folder name is the name we asked for. Windows are matched to pairs through
   the folder name.

Outputs:
    pairs_codage.csv           one row per pair: both repositories, their status and label, complete
    samples_codage_pairs.csv   rolling windows of complete pairs, with requested_repo, pair, group
                               (RQ3: keep a pair's windows in the same cross-validation fold)
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from label_candidates import parse_summary, read_candidates

UNUSABLE = {"Adoption not reached": "adoption not reached", "No activity": "no CodeRabbit reviews"}
LABELLED = ["Continued", "Discontinued", "Transitional"]


def read_summaries(out):
    """{requested repo: (current name, label)} from every out/<owner>__<name>/summary.txt."""
    found = {}
    for path in Path(out).glob("*/summary.txt"):
        row = parse_summary(path.read_text(encoding="utf-8"))
        found[path.parent.name.replace("__", "/", 1)] = (row.get("repo"), row.get("label"))
    return found


def read_failures(out):
    """{repo: reason} from FAILED lines in every out/label_candidates*.log."""
    failures = {}
    for log in sorted(Path(out).glob("label_candidates*.log")):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^\S+ \S+ (\S+): FAILED", line)
            if m:
                failures[m.group(1)] = ("deleted or private" if "Could not resolve to a Repository" in line
                                        else "download failed")
    return failures


def duplicate_names(cands):
    """Repositories whose name appears more than once when capitals are ignored. Tested."""
    lower = cands["repo"].str.lower()
    return set(cands.loc[lower.duplicated(keep=False), "repo"])


def repo_status(repo, summaries, failures, duplicates=frozenset()):
    """Status of one requested repository. Pure function, tested in test_merge_codage.py."""
    if repo in duplicates:
        return "duplicate name"
    if repo in summaries:
        return UNUSABLE.get(summaries[repo][1], "downloaded")
    return failures.get(repo, "not downloaded")


def pair_table(cands, summaries, failures):
    """One row per pair with both repositories' status and first-window label."""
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


def attach_pairs(samples, summaries, cands, complete_pairs):
    """Rolling windows of complete pairs, with requested_repo, pair and group added."""
    current_to_requested = {current: requested for requested, (current, _) in summaries.items()}
    info = cands.set_index("repo")[["pair", "group"]]
    s = samples.assign(requested_repo=samples["repo"].map(current_to_requested))
    s = s.join(info, on="requested_repo")
    return s[s["pair"].isin(complete_pairs)].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Complete CodAGE pairs and their rolling windows")
    parser.add_argument("--out", default="output_codage")
    parser.add_argument("--candidates", nargs="+",
                        default=sorted(str(p) for p in Path("data/codage").glob("codage_part*.csv")))
    parser.add_argument("--samples", default="samples_codage.csv", help="from rolling.py --out output_codage")
    args = parser.parse_args()

    cands = read_candidates(args.candidates)
    summaries, failures = read_summaries(args.out), read_failures(args.out)
    pairs = pair_table(cands, summaries, failures)
    pairs.to_csv("pairs_codage.csv", index=False)

    statuses = pd.concat([pairs["stopped_status"], pairs["active_status"]]).value_counts()
    print(f"{len(pairs)} pairs, {int(pairs['complete'].sum())} complete (both repositories downloaded).")
    print("Repositories by status:\n" + statuses.to_string())
    renamed = sum(1 for requested, (current, _) in summaries.items() if current and current != requested)
    print(f"Renamed since CodAGE (matched by the name we asked for): {renamed}")
    print(f"Duplicate names (same repository twice in CodAGE): {len(duplicate_names(cands))} "
          "repositories; their pairs are left out")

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
