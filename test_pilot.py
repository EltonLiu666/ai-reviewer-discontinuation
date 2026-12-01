"""
test_pilot.py - checks the Section 4.a labelling rules on SYNTHETIC (made-up) data.
No internet or token needed.  Run:  python test_pilot.py

The data here is invented to exercise each rule; it is not real GitHub data
and must not be presented as a pilot result.
"""
from datetime import datetime, timedelta, timezone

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

    # 8. Low coverage (< 50%) in the observation window -> not included
    prs = [make_pr(i + 1, d, reviewers=("coderabbitai",) if (d < 90 and i % 3 == 0) or d >= 90 else ())
           for i, d in enumerate(range(0, 180, 2))]
    r, _ = label_of(prs)
    ok &= check("low coverage", r["label"], "Not included")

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

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
