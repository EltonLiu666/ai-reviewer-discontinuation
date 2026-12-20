"""
test_pilot.py - checks the Section 4.a labelling rules on SYNTHETIC (made-up) data.
No internet or token needed.  Run:  python test_pilot.py

The data here is invented to exercise each rule; it is not real GitHub data
and must not be presented as a pilot result.
"""
import contextlib
import io
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pilot

START = datetime(2025, 1, 1, tzinfo=timezone.utc)
CUTOFF = datetime(2026, 11, 1, tzinfo=timezone.utc)


def iso(day):
    return (START + timedelta(days=day)).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_pr(number, day, reviewers=(), skip=False, author="alice", author_type="User",
            base="main", draft=False):
    """One PR in the same shape as the GitHub GraphQL answer."""
    reviews = [{"author": {"login": login, "__typename": "Bot"}, "submittedAt": iso(day + 0.1),
                "state": "COMMENTED", "comments": {"totalCount": 3}} for login in reviewers]
    comments = []
    if skip:
        comments.append({"author": {"login": "coderabbitai", "__typename": "Bot"}, "createdAt": iso(day + 0.1),
                         "body": "> [!IMPORTANT]\n> ## Review skipped\n> Auto reviews are disabled."})
    return {"number": number, "createdAt": iso(day), "isDraft": draft, "baseRefName": base,
            "author": {"login": author, "__typename": author_type},
            "reviews": {"nodes": reviews}, "comments": {"nodes": comments}}


def make_raw(pr_list):
    return {"repo": {"name_with_owner": "test/synthetic", "is_fork": False, "is_archived": False,
                     "default_branch": "main"},
            "fetched_at": CUTOFF.isoformat(), "hit_cap": False, "pull_requests": pr_list}


def scenario(outcome_rule, days=180, step=3):
    """Two PRs every `step` days for 180 days. CodeRabbit reviews every PR in the observation
    window (days 0-89); in the outcome window (days 90-179) outcome_rule(day) decides."""
    prs, n = [], 0
    for day in range(0, days, step):
        for _ in range(2):
            n += 1
            reviewers = ("coderabbitai",) if day < 90 else outcome_rule(day)
            prs.append(make_pr(n, day, reviewers=reviewers))
    return prs


def label_of(pr_list, reviewer="coderabbitai"):
    df = pilot.build_pr_table(make_raw(pr_list), reviewer)
    return pilot.label_pair(df, CUTOFF), df


def check(name, got, expected):
    status = "PASS" if got == expected else "FAIL"
    print(f"[{status}] {name}: expected {expected!r}, got {got!r}")
    return got == expected


def main():
    ok = True

    # 1. Continued: CodeRabbit keeps reviewing everything
    r, _ = label_of(scenario(lambda d: ("coderabbitai",)))
    ok &= check("continued", (r["label"], r["switched"]), ("Continued", 0))

    # 2. Discontinued: no reviews at all after day 90
    r, _ = label_of(scenario(lambda d: ()))
    ok &= check("discontinued", (r["label"], r["switched"]), ("Discontinued", 0))

    # 3. Transitional + switch (the D1 feedback case): CodeRabbit for the first 20 days of the
    #    outcome window, then Copilot only
    r, _ = label_of(scenario(lambda d: ("coderabbitai",) if d < 110 else ("copilot-pull-request-reviewer",)))
    ok &= check("transitional + switch", (r["label"], r["switched"]), ("Transitional", 1))

    # 4. Co-use, not a switch: Copilot already active in the observation window
    prs = scenario(lambda d: ())
    prs.append(make_pr(999, 10, reviewers=("coderabbitai", "copilot-pull-request-reviewer")))
    prs.append(make_pr(1000, 120, reviewers=("copilot-pull-request-reviewer",)))
    r, _ = label_of(prs)
    ok &= check("discontinued with co-use (switched=0)", (r["label"], r["switched"]), ("Discontinued", 0))

    # 5. Excluded: no eligible PRs in the final 30 days (PRs stop at day 150)
    r, _ = label_of(scenario(lambda d: (), days=150))
    ok &= check("excluded", r["label"], "Excluded")

    # 6. Skip notices only in the outcome window -> not labelled discontinued
    prs = [make_pr(i + 1, d, reviewers=("coderabbitai",) if d < 90 else (), skip=d >= 90)
           for i, d in enumerate(range(0, 180, 3))]
    r, _ = label_of(prs)
    ok &= check("skip notices only", r["label"], "Not labelled")

    # 7. Too few PRs -> not included
    r, _ = label_of(scenario(lambda d: (), step=20))
    ok &= check("too few PRs", r["label"], "Not included")

    # 8. Low coverage (< 50%) over the observation window -> not included. January is fully reviewed
    #    (so sustained use starts there), then February-March are not: 31 of 90 PRs = 34%.
    prs = [make_pr(d + 1, d, reviewers=("coderabbitai",) if d < 31 or d >= 90 else ()) for d in range(0, 180)]
    r, _ = label_of(prs)
    ok &= check("low coverage", (r["label"], "coverage" in r["reason"]), ("Not included", True))

    # 9. Outcome window not finished before the cut-off -> not yet labelled
    late = [make_pr(i + 1, 640 + d, reviewers=("coderabbitai",)) for i, d in enumerate(range(0, 30, 2))]
    r, _ = label_of(late)
    ok &= check("too recent", r["label"], "Not yet labelled")

    # 10. Eligibility rules (4.b): draft, bot author, other branch are ineligible
    _, df = label_of([make_pr(1, 0, draft=True), make_pr(2, 0, author="dependabot", author_type="Bot"),
                      make_pr(3, 0, base="dev"), make_pr(4, 0)])
    ok &= check("eligibility", df["eligible"].tolist(), [False, False, False, True])

    # 11. [bot] suffix and non-AI bots: REST-style login is matched, dependabot is ignored
    pr = make_pr(1, 0)
    pr["reviews"]["nodes"] = [
        {"author": {"login": "coderabbitai[bot]", "__typename": "Bot"}, "submittedAt": iso(0.1),
         "state": "COMMENTED", "comments": {"totalCount": 0}},
        {"author": {"login": "dependabot", "__typename": "Bot"}, "submittedAt": iso(0.1),
         "state": "COMMENTED", "comments": {"totalCount": 0}},
    ]
    ok &= check("[bot] suffix and non-AI bots", [e["login"] for e in pilot.ai_events(pr)], ["coderabbitai"])

    # 12. Human with a similar name is not counted (account type must be Bot)
    pr = make_pr(1, 0)
    pr["reviews"]["nodes"] = [{"author": {"login": "coderabbitai", "__typename": "User"},
                               "submittedAt": iso(0.1), "state": "COMMENTED", "comments": {"totalCount": 0}}]
    ok &= check("human with bot-like name", pilot.ai_events(pr), [])

    # 13. No leakage: a PR opened in the observation window but reviewed after the prediction
    #     point must not count. Here the last review before the prediction point (day 90.1)
    #     is on day 87.1, so days_since_last_review must be 3.0, not 0.
    r, df = label_of(scenario(lambda d: ("coderabbitai",)))
    f = pilot.features(df, r)
    ok &= check("no leakage in features", f["days_since_last_review"], 3.0)

    # 14. A PR opened just before the prediction point but reviewed only after it
    #     is NOT counted as reviewed in the observation window
    prs = scenario(lambda d: ("coderabbitai",))
    late_review = make_pr(2000, 89.9)
    late_review["reviews"]["nodes"] = [{"author": {"login": "coderabbitai", "__typename": "Bot"},
                                        "submittedAt": iso(95), "state": "COMMENTED",
                                        "comments": {"totalCount": 0}}]
    prs.append(late_review)
    r, df = label_of(prs)
    obs_pr = df[df["number"] == 2000]
    ok &= check("late review not counted", bool(pilot.reviewed_before(obs_pr, r["prediction_point"]).iloc[0]), False)

    # 15. Download stopped early and the reviewer is active on the oldest PRs -> no label
    df = pilot.build_pr_table(make_raw(scenario(lambda d: ("coderabbitai",))), "coderabbitai")
    r = pilot.label_pair(df, CUTOFF, hit_cap=True)
    ok &= check("adoption not reached", r["label"], "Adoption not reached")

    # --- Deliverable 3 design changes -------------------------------------------------------

    # 16. Trial then sustained use (the novu pattern): 20% coverage in January-March, full coverage
    #     from April. The windows start in April, not at the first review on day 0. A capped download
    #     still gets a label, because the low-use months before April are visible.
    prs = [make_pr(d + 1, d, reviewers=("coderabbitai",) if d >= 90 or d % 5 == 0 else ()) for d in range(0, 360)]
    df = pilot.build_pr_table(make_raw(prs), "coderabbitai")
    r = pilot.label_pair(df, CUTOFF, hit_cap=True)
    ok &= check("trial then sustained use: windows start in April",
                (r["label"], r["first_review"].date().isoformat(), r["adoption"].date().isoformat()),
                ("Continued", "2025-01-01", "2025-04-01"))

    # 17. Never sustained (25% coverage every month) -> not included, whatever the window
    prs = [make_pr(d + 1, d, reviewers=("coderabbitai",) if d % 4 == 0 else ()) for d in range(0, 360)]
    r, _ = label_of(prs)
    ok &= check("never sustained", (r["label"], "sustained" in r["reason"]), ("Not included", True))

    # 18. Switching threshold: Copilot on only 4 of ~60 outcome-window PRs is not a switch
    #     (the flightctl case: 5 of 188 PRs used to give switched = 1)
    r, _ = label_of(scenario(lambda d: ("coderabbitai", "copilot-pull-request-reviewer") if d in (99, 102)
                             else ("coderabbitai",)))
    ok &= check("few PRs by a new reviewer is not a switch", (r["label"], r["switched"]), ("Continued", 0))

    # 19. Switching threshold in both windows: Copilot on 2 observation-window PRs (below the
    #     threshold, the novu case for Greptile) and most outcome-window PRs -> still a switch
    prs = scenario(lambda d: ("coderabbitai", "copilot-pull-request-reviewer") if d >= 110 else ("coderabbitai",))
    prs += [make_pr(900 + i, 30, reviewers=("coderabbitai", "copilot-pull-request-reviewer")) for i in range(2)]
    r, _ = label_of(prs)
    ok &= check("minor use in observation, active in outcome = switch", (r["label"], r["switched"]), ("Continued", 1))

    # 20. A non-CodeRabbit reviewer writes suffixed files and never overwrites CodeRabbit's results
    with tempfile.TemporaryDirectory() as tmp:
        repo_dir = Path(tmp) / "test__synthetic"
        repo_dir.mkdir()
        (repo_dir / "raw.json").write_text(json.dumps(make_raw(scenario(lambda d: ("coderabbitai",)))))
        argv = sys.argv
        try:
            for reviewer in ("coderabbitai", "copilot-pull-request-reviewer"):
                sys.argv = ["pilot.py", "--repo", "test/synthetic", "--offline", "--out", tmp, "--reviewer", reviewer]
                with contextlib.redirect_stdout(io.StringIO()):   # keep the test output readable
                    pilot.main()
        finally:
            sys.argv = argv
        files = sorted(f.name for f in repo_dir.iterdir())
    ok &= check("per-reviewer output files", files,
                ["coverage.png", "coverage_copilot-pull-request-reviewer.png", "prs.csv",
                 "prs_copilot-pull-request-reviewer.csv", "raw.json", "summary.txt",
                 "summary_copilot-pull-request-reviewer.txt"])

    # 21. --since: downloading stops once PRs reach back before the date (no internet: fake GitHub pages)
    def fake_github(pages):
        """Replace requests.post with an answer per page of (createdAt dates, hasNextPage)."""
        calls = []

        class Answer:
            status_code = 200

            def __init__(self, page):
                dates, more = pages[page]
                nodes = [{"number": i, "createdAt": d} for i, d in enumerate(dates)]
                self.body = {"data": {"repository": {
                    "nameWithOwner": "test/synthetic", "isFork": False, "isArchived": False,
                    "defaultBranchRef": {"name": "main"},
                    "pullRequests": {"pageInfo": {"hasNextPage": more, "endCursor": str(page + 1)},
                                     "nodes": nodes}}}}

            def json(self):
                return self.body

        def post(url, json=None, headers=None, timeout=None):
            page = int(json["variables"]["cursor"] or 0)
            calls.append(page)
            return Answer(page)
        return post, calls

    pages = {0: (["2026-11-20T00:00:00Z", "2026-06-01T00:00:00Z"], True),
             1: (["2025-04-02T00:00:00Z", "2025-03-30T00:00:00Z"], True),
             2: (["2024-12-01T00:00:00Z"], True),
             3: (["2023-01-01T00:00:00Z"], False)}
    def fetch(page_answers, **kwargs):
        pilot.requests.post, calls = fake_github(page_answers)
        with contextlib.redirect_stdout(io.StringIO()):          # keep the test output readable
            raw = pilot.fetch_repo("test", "synthetic", "token", **kwargs)
        return raw, calls

    real_post = pilot.requests.post
    try:
        raw, calls = fetch(pages, max_prs=100, since="2025-04-01")
        ok &= check("--since stops at the first page reaching before the date",
                    (calls, len(raw["pull_requests"]), raw["hit_cap"], raw["stopped_at"]), ([0, 1], 4, True, "since"))
        raw, calls = fetch(pages, max_prs=3, since="2020-01-01")
        ok &= check("--max-prs still applies with --since", (raw["hit_cap"], raw["stopped_at"]), (True, "max_prs"))
        raw, calls = fetch({0: (["2026-01-01T00:00:00Z", "2024-01-01T00:00:00Z"], False)}, max_prs=100, since="2025-04-01")
        ok &= check("whole history downloaded: nothing cut", (raw["hit_cap"], raw["stopped_at"]), (False, None))
        raw, calls = fetch(pages, max_prs=100)
        ok &= check("without --since: everything up to --max-prs", (calls, raw["hit_cap"]), ([0, 1, 2, 3], False))
    finally:
        pilot.requests.post = real_post

    # 22. The summary records the --since date and says where the download stopped
    with tempfile.TemporaryDirectory() as tmp:
        raw = make_raw(scenario(lambda d: ("coderabbitai",)))
        raw.update(hit_cap=True, since="2025-01-01", stopped_at="since")
        df = pilot.build_pr_table(raw, "coderabbitai")
        result = pilot.label_pair(df, CUTOFF, True)
        text = pilot.write_summary(Path(tmp) / "summary.txt", raw, df, result, pilot.features(df, result), "coderabbitai")
    ok &= check("summary shows the --since date", ("Downloaded since:  2025-01-01" in text,
                                                   "stopped at --since 2025-01-01" in text), (True, True))

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
