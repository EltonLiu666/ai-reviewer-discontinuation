"""
test_analyze.py - checks analyze.py on SYNTHETIC (made-up) data.
No internet or token needed.  Run:  python test_analyze.py
"""
import pandas as pd

import analyze


def check(name, got, expected):
    status = "PASS" if got == expected else "FAIL"
    print(f"[{status}] {name}: expected {expected!r}, got {got!r}")
    return got == expected


def window(repo, month, label, reason="", coverage=0.9):
    start = pd.Timestamp(f"2025-{month:02d}-01", tz="UTC")
    return {"repo": repo, "window_start": start, "prediction_point": start + pd.Timedelta(days=90),
            "outcome_end": start + pd.Timedelta(days=180), "label": label, "reason": reason,
            **{f: 1.0 for f in analyze.FEATURES}, "review_coverage": coverage}


def main():
    ok = True

    # 1. Ranks: ties share their mean rank
    ok &= check("ranks with ties", analyze.ranks([10, 20, 20, 30]), [1.0, 2.5, 2.5, 4.0])

    # 2. Exact rank-sum p: a=[1,2] vs b=[3,4,5] -> 2 of the 10 splits are as extreme -> 0.2
    ok &= check("exact p", analyze.rank_sum_p([1, 2], [3, 4, 5]), 0.2)
    ok &= check("too few values", analyze.rank_sum_p([1], [3, 4, 5]), None)

    # 3. Repository groups, months to first stop, switch parsing, and the normal-use profile
    #    uses only Continued windows up to the first stop (not the stop windows themselves)
    rows = [window("a/stop", 1, "Continued", coverage=0.95), window("a/stop", 2, "Continued", coverage=0.95),
            window("a/stop", 3, "Transitional",
                   "Reviews early ... New AI reviewer(s) in the outcome window: greptile-apps.", coverage=0.9),
            window("a/stop", 4, "Discontinued", coverage=0.2),
            window("b/never", 1, "Continued"), window("b/never", 2, "Continued"),
            window("c/final", 1, "Continued"), window("c/final", 2, "Transitional")]
    repos = analyze.repo_table(pd.DataFrame(rows)).set_index("repo")
    ok &= check("groups", repos["group"].to_dict(),
                {"a/stop": "stopped", "b/never": "never stopped", "c/final": "final 30 days"})
    ok &= check("months to first stop", repos.loc["a/stop", "months_to_first_stop"], 4.9)   # 1 Jan -> 31 May
    ok &= check("switched to", repos.loc["a/stop", "switched_to"], "greptile-apps")
    ok &= check("normal-use profile excludes stop windows",
                (repos.loc["a/stop", "normal_use_windows"], repos.loc["a/stop", "review_coverage"]), (2, 0.95))

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
