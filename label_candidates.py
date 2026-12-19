"""
label_candidates.py - COIS-3060H: run pilot.py on many candidate repositories, then collect labels

Reads candidates.csv (from find_repos.py), picks which repositories to label, and runs pilot.py on
them one after another. A repository that already has a summary.txt is skipped, so the script can
be stopped with Ctrl+C and started again; it continues where it left off. A failed download is
logged and the script moves on to the next repository.

Which repositories (default):
    - every "DISCONTINUED CANDIDATE" (the rare class)
    - 2 "continued candidate"s per Discontinued candidate, SMALLEST download first
      (--random-continued picks them at random instead; smallest-first is faster but favours
       smaller repositories, which the report must mention)
    - repositories needing more than --max-prs-limit PRs are left out
--max-prs for each repository = max_prs_needed from find_repos.py + 10% margin. If pilot.py still
answers "Adoption not reached" (the download stopped inside the reviewer's first month), the
repository is downloaded once more with double --max-prs (up to --max-prs-limit).

--all labels EVERY repository in the candidates file(s), in file order, with no selection. Used for
the CodAGE pairs (split_codage.py), whose files are already in random pair order. Their files have a
"since" column: each repository is downloaded back to that date (pilot.py --since, up to
--max-prs-limit PRs), and results go to output_codage/ and labels_codage.csv so the 46-repository
pilot in output/ and labels.csv is never overwritten. If a date-limited download says "Adoption not
reached" (sustained use already holds in the oldest month), the repository is downloaded once more
WITHOUT the date limit (its whole history, up to --max-prs-limit). A rerun goes straight to that
second download for repositories whose date-limited download already said so.

At the end (and with --collect-only) every output/<repo>/summary.txt is read into labels.csv:
one row per repository with its label, window dates and observation-window features. If the
candidates files have them, the pair and group columns are kept too (RQ3 keeps both repositories
of a pair in the same cross-validation fold).

Usage:
    python label_candidates.py --dry-run          # show the plan, download nothing
    python label_candidates.py                    # label the plan (needs GITHUB_TOKEN)
    python label_candidates.py --collect-only     # only rebuild labels.csv from output/
    python label_candidates.py --candidates candidates.csv candidates_2.csv   # several searches together
    python label_candidates.py --candidates data/codage/codage_part1.csv --all    # one person's CodAGE part
"""

import argparse
import math
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

DISCONTINUED = "DISCONTINUED CANDIDATE"
CONTINUED = "continued candidate"
UNCLEAR = "unclear (check with pilot.py)"
MARGIN = 1.10                 # extra PRs on top of max_prs_needed
RETRY_LABEL = "Adoption not reached"   # a summary with this label is redone with a larger --max-prs


# ---------------------------------------------------------------------------
# Choosing repositories
# ---------------------------------------------------------------------------
def max_prs_for(needed):
    return int(math.ceil(needed * MARGIN)) + 50


def select(cands, continued_per=2, include_unclear=False, max_prs_limit=20000, random_continued=False, seed=42):
    """Return a DataFrame of repositories to label (repo, status, max_prs), Discontinued first.
    Pure function, tested in test_label_candidates.py."""
    cands = cands.dropna(subset=["max_prs_needed"]).copy()
    cands["max_prs"] = cands["max_prs_needed"].map(max_prs_for)
    small = cands[cands["max_prs"] <= max_prs_limit]

    disc = small[small["status"] == DISCONTINUED].sort_values("max_prs")
    cont = small[small["status"] == CONTINUED]
    cont = cont.sample(frac=1, random_state=seed) if random_continued else cont.sort_values("max_prs")
    cont = cont.head(continued_per * len(disc))
    parts = [disc, cont]
    if include_unclear:
        parts.append(small[small["status"] == UNCLEAR].sort_values("max_prs"))
    return pd.concat(parts)[["repo", "status", "max_prs"]].reset_index(drop=True)


def in_file_order(cands, max_prs_limit=20000):
    """Every repository, in file order (--all). --max-prs is capped at the limit instead of leaving a
    repository out, so a pair is never broken. Pure function, tested in test_label_candidates.py."""
    plan = cands.dropna(subset=["max_prs_needed"]).copy()
    plan["max_prs"] = plan["max_prs_needed"].map(max_prs_for).clip(upper=max_prs_limit)
    if "since" in plan.columns:                  # download by date; the PR limit is only a safety cap
        plan["max_prs"] = max_prs_limit
        return plan[["repo", "status", "max_prs", "since"]].reset_index(drop=True)
    return plan[["repo", "status", "max_prs"]].reset_index(drop=True)


def output_paths(out, labels, by_date):
    """Where results go: output_codage/ and labels_codage.csv for date-based (CodAGE) downloads unless
    given, so the pilot's output/ and labels.csv are not overwritten. Tested in test_label_candidates.py."""
    return (out or ("output_codage" if by_date else "output"),
            labels or ("labels_codage.csv" if by_date else "labels.csv"))


def retry_max_prs(label, max_prs, limit):
    """--max-prs for one more attempt, or None. Pure function, tested in test_label_candidates.py."""
    if label != RETRY_LABEL or max_prs >= limit:
        return None
    return min(max_prs * 2, limit)


def next_attempt(label, max_prs, limit, since):
    """(max_prs, since) for one more download after the first, or None. A date-limited download that
    did not reach adoption is redone without the date; otherwise --max-prs doubles (retry_max_prs).
    Pure function, tested in test_label_candidates.py."""
    if label != RETRY_LABEL:
        return None
    if since:
        return limit, None
    more = retry_max_prs(label, max_prs, limit)
    return (more, None) if more else None


def first_since(out, repo, since):
    """The date for the first download: None if an earlier run already got 'Adoption not reached'
    with this same date, so the rerun goes straight to the whole history. Tested."""
    summary = out_dir(out, repo) / "summary.txt"
    if since and summary.exists():
        row = parse_summary(summary.read_text(encoding="utf-8"))
        if row.get("label") == RETRY_LABEL and row.get("since") == since:
            return None
    return since


def out_dir(out, repo):
    owner, name = repo.split("/")
    return Path(out) / f"{owner}__{name}"


def already_done(out, repo):
    """True if pilot.py already labelled this repository (a summary that is not 'Adoption not reached')."""
    summary = out_dir(out, repo) / "summary.txt"
    return summary.exists() and parse_summary(summary.read_text()).get("label") != RETRY_LABEL


# ---------------------------------------------------------------------------
# Reading pilot.py's summary.txt
# ---------------------------------------------------------------------------
FIELDS = {"Repository": "repo", "Data cut-off": "cutoff", "Downloaded since": "since", "LABEL": "label", "Reason": "reason",
          "Switched": "switched", "First review": "first_review", "Adoption": "adoption",
          "Prediction point": "prediction_point", "Outcome window end": "outcome_end"}


def parse_summary(text):
    """Turn a summary.txt into a dict. Pure function, tested in test_label_candidates.py."""
    row = {}
    for line in text.splitlines():
        m = re.match(r"^(\w[\w -]*?):\s+(.*)$", line)
        if m and m.group(1) in FIELDS:
            value = m.group(2).strip()
            if m.group(1) == "Adoption":
                value = value.split()[0] if value else value          # drop "(start of sustained use)"
            row[FIELDS[m.group(1)]] = None if value == "None" else value
            continue
        m = re.match(r"^PRs downloaded:\s+(\d+)\s+\(eligible:\s+(\d+)\)", line)
        if m:
            row["prs_downloaded"], row["eligible_prs"] = int(m.group(1)), int(m.group(2))
            continue
        m = re.match(r"^PRs reviewed:\s+(\d+)", line)
        if m:
            row["reviewed_prs"] = int(m.group(1))
            continue
        m = re.match(r"^  ([a-z_]+)\s+(-?[\d.]+|None)$", line)            # feature lines
        if m:
            row[m.group(1)] = None if m.group(2) == "None" else float(m.group(2))
    return row


def read_candidates(paths):
    """All candidates files in one table; a repository in several files keeps its first row."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    frames = [pd.read_csv(p) for p in paths if Path(p).exists()]
    if not frames:
        return pd.DataFrame(columns=["repo", "status", "max_prs_needed"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("repo", keep="first").reset_index(drop=True)


def collect(out, candidates_csvs, labels_csv):
    rows = []
    for summary in sorted(Path(out).glob("*/summary.txt")):
        row = parse_summary(summary.read_text(encoding="utf-8"))
        if row.get("repo"):
            # the name we asked for (the folder name). repo is GitHub's CURRENT name, which differs
            # for renamed repositories (cosmos/ibc-go is now lfdt-ibc/ibc-go)
            row["requested_repo"] = summary.parent.name.replace("__", "/", 1)
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        print("No summaries found.")
        return df
    screened = read_candidates(candidates_csvs)
    if not screened.empty:
        keep = ["repo", "status"] + [c for c in ("pair", "group") if c in screened.columns]
        screened = screened[keep].rename(columns={"status": "screening_status", "repo": "requested_repo"})
        df = df.merge(screened, on="requested_repo", how="left")
    df.to_csv(labels_csv, index=False)
    print(f"\n{len(df)} repositories in {labels_csv}:")
    print(df["label"].value_counts().to_string())
    return df


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Run pilot.py on candidate repositories and collect labels")
    parser.add_argument("--candidates", nargs="+", default=["candidates.csv"], help="one or more candidates files")
    parser.add_argument("--out", help="pilot.py output folder (default output/, or output_codage/ for --since files)")
    parser.add_argument("--labels", help="collected labels (default labels.csv, or labels_codage.csv)")
    parser.add_argument("--continued-per", type=int, default=2, help="continued candidates per Discontinued one")
    parser.add_argument("--random-continued", action="store_true", help="pick continued candidates at random (seed 42)")
    parser.add_argument("--include-unclear", action="store_true", help="also label 'unclear' candidates")
    parser.add_argument("--max-prs-limit", type=int, default=20000, help="leave out repositories needing more PRs")
    parser.add_argument("--repos", nargs="+", help="label exactly these owner/name repositories instead")
    parser.add_argument("--all", action="store_true", help="label every repository in the candidates file(s), in file order")
    parser.add_argument("--dry-run", action="store_true", help="show the plan only")
    parser.add_argument("--collect-only", action="store_true", help="only rebuild labels.csv from output/")
    args = parser.parse_args()

    cands = read_candidates(args.candidates)
    args.out, args.labels = output_paths(args.out, args.labels, "since" in cands.columns)
    if args.collect_only:
        collect(args.out, args.candidates, args.labels)
        return
    if args.repos:
        plan = cands[cands["repo"].isin(args.repos)].copy()
        plan["max_prs"] = plan["max_prs_needed"].map(max_prs_for)
        missing = set(args.repos) - set(plan["repo"])
        if missing:
            sys.exit(f"Not in {', '.join(args.candidates)}: {', '.join(sorted(missing))}")
        plan = plan[["repo", "status", "max_prs"]].reset_index(drop=True)
    elif args.all:
        plan = in_file_order(cands, args.max_prs_limit)
    else:
        plan = select(cands, args.continued_per, args.include_unclear, args.max_prs_limit, args.random_continued)
    plan["done"] = [already_done(args.out, r) for r in plan["repo"]]

    todo = plan[~plan["done"]]
    size = ("each downloaded back to its since date" if "since" in plan.columns
            else f"{int(todo['max_prs'].sum())} PRs to download at most")
    print(f"Plan: {len(plan)} repositories ({(plan['status'] == DISCONTINUED).sum()} Discontinued candidates), "
          f"{len(todo)} still to label, {size}.")
    print(plan.to_string(index=False))
    print(f"Saving to {args.out}/ and {args.labels}")
    if args.dry_run:
        return
    if not os.environ.get("GITHUB_TOKEN"):
        sys.exit("Set GITHUB_TOKEN first (see docs/USAGE.md).")

    log_path = Path(args.out) / "label_candidates.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(todo.itertuples(), 1):
        since = getattr(row, "since", None)
        since = first_since(args.out, row.repo, since if isinstance(since, str) and since else None)
        max_prs, attempt = row.max_prs, 0
        while max_prs:
            attempt += 1
            limit = f"--since {since}" if since else f"--max-prs {max_prs}"
            print(f"\n[{i}/{len(todo)}] {row.repo} ({row.status}), {limit} ...", flush=True)
            started = datetime.now()
            command = [sys.executable, "pilot.py", "--repo", row.repo, "--max-prs", str(max_prs), "--out", args.out]
            if since:
                command += ["--since", since]
            result = subprocess.run(command, capture_output=True, text=True)
            minutes = (datetime.now() - started).total_seconds() / 60
            summary = out_dir(args.out, row.repo) / "summary.txt"
            note = ""
            if result.returncode == 0 and summary.exists():
                label = parse_summary(summary.read_text(encoding="utf-8")).get("label")
                message = f"{row.repo}: {label} ({limit}, {minutes:.1f} min)"
                again = next_attempt(label, max_prs, args.max_prs_limit, since) if attempt == 1 else None
                if again:
                    note = "  -> retrying without the date limit" if since else "  -> retrying with a larger --max-prs"
                    max_prs, since = again
                else:
                    max_prs = None
            else:
                error = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["unknown error"]
                message = f"{row.repo}: FAILED ({minutes:.1f} min): {error[0]}"
                max_prs = None
            print("  " + message + note, flush=True)
            with open(log_path, "a") as log:
                log.write(f"{datetime.now():%Y-%m-%d %H:%M} {message}\n")

    collect(args.out, args.candidates, args.labels)


if __name__ == "__main__":
    main()
