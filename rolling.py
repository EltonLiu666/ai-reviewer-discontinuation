"""
rolling.py - COIS-3060H: rolling prediction points (design change after the batch labelling run)

pilot.py gives each repository ONE observation/outcome pair, placed at the start of sustained use.
The batch run showed why that is not enough: all 7 labelled Discontinued candidates (e.g. cosmos-sdk,
ethereum-optimism) were "Continued" in their first 6 months and stopped using CodeRabbit later.

This script slides the same window pair forward through each repository's history, every --step
days (default 30), starting at the beginning of sustained use, until the outcome window would end
after the data cut-off. Every position is labelled with pilot.py's own rules (label_window) and gets
pilot.py's observation-window features, so a later discontinuation becomes a Discontinued sample.

Works OFFLINE on the data pilot.py already downloaded (output/<repo>/raw.json or raw.json.gz).
No token, no downloads.

Important for the analysis (see docs/USAGE.md, "Rolling prediction points"):
  - samples from the same repository overlap and are NOT independent; evaluate models with
    repositories (not samples) split between training and testing
  - one stop usually gives 1-2 Discontinued samples (neighbouring start dates see the same stop)

Usage:
    python rolling.py                       # every repository in output/
    python rolling.py --repos novuhq/novu   # only these
Output: output/<repo>/rolling.csv (one row per window position) and samples.csv (all repositories).
"""

import argparse
import gzip
import json
from datetime import timedelta
from pathlib import Path

import pandas as pd

import pilot

LABELLED = ["Continued", "Discontinued", "Transitional"]   # the classes used for RQ2/RQ3


def load_raw(repo_dir):
    raw_path, gz_path = repo_dir / "raw.json", repo_dir / "raw.json.gz"
    if raw_path.exists():
        return json.loads(raw_path.read_text(encoding="utf-8"))
    if gz_path.exists():
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return None


def rolling_start(df, hit_cap):
    """Where the first window starts, and whether that is the true start of sustained use.

    Returns (start, adoption_known) or (None, reason). Unlike label_pair, a capped download whose
    first month already shows sustained use is NOT discarded: the rolling windows start at the first
    complete downloaded month instead. No feature depends on the time since adoption, so this only
    loses the earliest windows, and adoption_known=False records it."""
    if df.empty or not df["reviewed"].any():
        return None, "The reviewer never reviewed a PR in the downloaded data."
    month, first_month = pilot.sustained_start(df)
    if month is None:
        return None, "The reviewer never reached sustained use."
    if hit_cap and month == first_month:
        # the oldest month is only partly downloaded: start at the first complete month
        start = (first_month + 1).start_time.tz_localize("UTC")
        return start, False
    return pilot.first_review_in(df, month), True


def rolling_samples(df, cutoff, hit_cap, step_days=30):
    """One row per window position. Pure function (no files), tested in test_rolling.py."""
    start, info = rolling_start(df, hit_cap)
    if start is None:
        return pd.DataFrame(), info
    rows, k = [], 0
    while True:
        window_start = start + timedelta(days=k * step_days)
        result = pilot.label_window(df, window_start, cutoff)
        if result["label"] == "Not yet labelled":                 # outcome window passes the cut-off
            break
        rows.append({"window_start": result["adoption"], "prediction_point": result["prediction_point"],
                     "outcome_end": result["outcome_end"], "label": result["label"],
                     "switched": result["switched"], "reason": result["reason"],
                     "adoption_known": info, **pilot.features(df, result)})
        k += 1
    if not rows:
        return pd.DataFrame(), "Not enough history after the start of sustained use for one window pair."
    return pd.DataFrame(rows), ""


def main():
    parser = argparse.ArgumentParser(description="Rolling prediction points over downloaded repositories")
    parser.add_argument("--out", default="output", help="pilot.py output folder")
    parser.add_argument("--repos", nargs="+", help="only these owner/name repositories")
    parser.add_argument("--step", type=int, default=30, help="days between window start dates")
    parser.add_argument("--reviewer", default=pilot.DEFAULT_REVIEWER)
    parser.add_argument("--samples", default="samples.csv")
    args = parser.parse_args()

    dirs = sorted(d for d in Path(args.out).iterdir() if d.is_dir())
    if args.repos:
        wanted = {r.replace("/", "__") for r in args.repos}
        dirs = [d for d in dirs if d.name in wanted]

    all_samples, overview = [], []
    for repo_dir in dirs:
        raw = load_raw(repo_dir)
        if raw is None:
            continue
        repo = raw["repo"]["name_with_owner"]
        df = pilot.build_pr_table(raw, args.reviewer)
        samples, note = rolling_samples(df, pilot.parse_time(raw["fetched_at"]), raw.get("hit_cap", False), args.step)
        counts = samples["label"].value_counts() if not samples.empty else pd.Series(dtype=int)
        overview.append({"repo": repo, "windows": len(samples), **{l: int(counts.get(l, 0)) for l in LABELLED},
                         "note": note})
        print(f"{repo}: {len(samples)} windows, "
              + ", ".join(f"{l} {int(counts.get(l, 0))}" for l in LABELLED) + (f"  ({note})" if note else ""))
        if not samples.empty:
            samples.to_csv(repo_dir / "rolling.csv", index=False)
            all_samples.append(samples.assign(repo=repo))

    if all_samples:
        out = pd.concat(all_samples)
        out = out[["repo"] + [c for c in out.columns if c != "repo"]]
        out.to_csv(args.samples, index=False)
        used = out[out["label"].isin(LABELLED)]
        print(f"\n{len(out)} windows in {args.samples}; {len(used)} labelled "
              f"({', '.join(f'{l} {int((used.label == l).sum())}' for l in LABELLED)}).")
        print(f"Repositories with at least one Discontinued window: "
              f"{used[used.label == 'Discontinued'].repo.nunique()} of {out.repo.nunique()}")


if __name__ == "__main__":
    main()
