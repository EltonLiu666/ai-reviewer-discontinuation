"""
rq3.py - COIS-3060H: RQ3, can the observation-window features predict that the AI reviewer stops?

READING GUIDE
    This file holds the building blocks of RQ3. The final results in the report come from
    rq3_codage.py, which imports these blocks and runs them on the CodAGE pairs.
    Read the functions in this order:
        1. load()          -> decision 1: which windows count as "stops"
        2. models()        -> the two models: Logistic Regression and Random Forest
        3. loro_scores()   -> decision 2: training and testing never share a repository / pair
        4. repo_bootstrap()-> how the 95% intervals around AUC are computed
    main() at the bottom is the earlier pilot run on the original 46 repositories (samples.csv).
    It is kept for reference; the report does not use its numbers.

Task (one row per rolling window):
    positive (y = 1)  the reviewer stops in the 90-day outcome window (label Discontinued or Transitional)
    negative (y = 0)  the reviewer is still reviewing at the end of the outcome window (label Continued)
    Excluded and Not included windows are left out, as in analyze.py.

Feature sets:
    all              the 11 observation-window features (only information from before the prediction point)
    no_recency       all features except days_since_last_review: tests how much of the signal is only
                     "the bot has already been quiet for a while" (detecting a stop rather than predicting it)
    size_only        pr_count + contributors (the two features that differed most in RQ2)

Usage:  python rq3.py   (pilot on samples.csv; for the report run: python rq3_codage.py)
"""

# ---------------------------------------------------------------------------------------------
# Imports: other people's code that this file uses
#   numpy / pandas  -> working with tables of numbers (pandas "DataFrame" = a table like a CSV)
#   sklearn         -> scikit-learn, the machine-learning library (models, splits, metrics)
# ---------------------------------------------------------------------------------------------
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------------------------
# Settings used by the whole file
# ---------------------------------------------------------------------------------------------

# The 11 features. Each is a column in the samples CSV, computed by pilot.py ONLY from the
# 90-day observation window before the prediction point (no information from the future).
FEATURES = ["pr_count",                  # eligible PRs in the 90 days
            "pr_trend",                  # PRs in the 2nd half minus PRs in the 1st half (busier or quieter?)
            "review_coverage",           # share of eligible PRs the AI reviewer reviewed
            "coverage_first_half",       # coverage in the first 45 days
            "coverage_second_half",      # coverage in the last 45 days
            "coverage_trend",            # second half minus first half (negative = reviewing less)
            "comments_per_reviewed_pr",  # average AI comments on a reviewed PR ("noise")
            "skipped_review_rate",       # share of PRs where the bot only said "review skipped"
            "days_since_last_review",    # days between the last AI review and the prediction point
            "other_ai_reviewers",        # number of OTHER AI reviewers active in the project
            "contributors"]              # number of different PR authors

# Three versions of the feature list, to see which information actually helps.
FEATURE_SETS = {
    "all": FEATURES,
    "no_recency": [f for f in FEATURES if f != "days_since_last_review"],  # everything except recency
    "size_only": ["pr_count", "contributors"],                              # only project size
}

# Decision 1: these two labels both mean "the reviewer stops within the next 90 days".
POSITIVE = {"Discontinued", "Transitional"}

ALERT_RATE = 0.20  # used only by recall_at(): flag the 20% of windows with the highest scores


# ---------------------------------------------------------------------------------------------
# 1. load(): read the windows and create the answer column y
# ---------------------------------------------------------------------------------------------
def load(path="samples.csv"):
    """Labelled windows with a 0/1 target. Pure function, tested in test_rq3.py."""
    s = pd.read_csv(path)                                  # read the CSV into a table
    # keep only windows whose label is Discontinued, Transitional or Continued;
    # Excluded / Not included windows cannot be used (no clear answer)
    s = s[s["label"].isin(POSITIVE | {"Continued"})].copy()
    # y is the "answer key": 1 if the label is in POSITIVE (stops), 0 if Continued
    s["y"] = s["label"].isin(POSITIVE).astype(int)
    return s.reset_index(drop=True)                        # renumber the rows 0, 1, 2, ...


# ---------------------------------------------------------------------------------------------
# 2. models(): the two models, each as a "pipeline" = several steps run in order
# ---------------------------------------------------------------------------------------------
def models():
    return {
        # Logistic Regression = a "scoring sheet": one weight per feature, added up into a probability.
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),   # step 1: fill missing values with the column's median
                                                #   (e.g. comments_per_reviewed_pr is missing when the bot
                                                #   reviewed nothing in the window)
            StandardScaler(),                   # step 2: put all features on the same scale, so a feature
                                                #   measured in hundreds (pr_count) does not dominate one
                                                #   between 0 and 1 (coverage)
            LogisticRegression(class_weight="balanced",  # "stops" is rare, so mistakes on it count more
                               max_iter=2000)),          # allow enough steps for the fitting to finish
        # Random Forest = 300 decision trees that each vote; the share of "stops" votes is the probability.
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),   # same missing-value step (trees need no scaling)
            RandomForestClassifier(n_estimators=300,        # 300 trees
                                   min_samples_leaf=5,      # every final decision rests on >= 5 windows,
                                                            #   so trees cannot memorise single windows
                                   class_weight="balanced", # same reason as above
                                   random_state=0,          # fixed randomness: same result every run
                                   n_jobs=-1)),             # use all CPU cores (faster)
    }


# ---------------------------------------------------------------------------------------------
# 3. loro_scores(): decision 2, the "closed-book exam"
#    X = the feature table, y = the answers, groups = which repository (or CodAGE pair) each row is from.
#    Returns one "probability of stopping" per window, each produced by a model that never saw
#    that window's group during training.
# ---------------------------------------------------------------------------------------------
def loro_scores(model, X, y, groups, n_folds=None):
    """Out-of-fold scores. A test group (repository, or CodAGE pair) is never in the training data.
    n_folds=None: leave-one-group-out; otherwise GroupKFold with n_folds folds."""
    scores = np.full(len(y), np.nan)          # empty result list, filled in fold by fold
    # Choose how to cut the data into rounds:
    #   LeaveOneGroupOut -> each round tests ONE group (46 rounds for 46 repositories)
    #   GroupKFold       -> the groups are split into n_folds parts; each round tests one part
    # Either way, all rows of a group are on the same side: never in training AND testing.
    splitter = LeaveOneGroupOut() if n_folds is None else GroupKFold(n_splits=n_folds)
    for train, test in splitter.split(X, y, groups):   # one loop iteration = one round
        if y[train].sum() == 0:                        # no "stops" in training: nothing to learn from
            scores[test] = 0.0
            continue
        model.fit(X[train], y[train])                  # learn from the practice questions WITH answers
        # answer the exam questions WITHOUT seeing their answers;
        # predict_proba gives [P(continues), P(stops)] per row; [:, 1] takes P(stops)
        scores[test] = model.predict_proba(X[test])[:, 1]
    return scores


# ---------------------------------------------------------------------------------------------
# recall_at(): used by the pilot main() below and by test_rq3.py
# ---------------------------------------------------------------------------------------------
def recall_at(scores, y, rate=ALERT_RATE):
    """Share of real stops caught if we flag the top `rate` of windows."""
    k = max(1, int(round(rate * len(scores))))           # how many windows to flag
    flagged = np.argsort(-scores, kind="stable")[:k]     # the k windows with the highest scores
    return y[flagged].sum() / y.sum()                    # real stops among them / all real stops


# ---------------------------------------------------------------------------------------------
# 4. repo_bootstrap(): how sure are we about an AUC value?
#    Idea: pretend we had drawn a different sample of repositories. Draw the groups again at random
#    (with replacement, so some appear twice and some not at all), recompute the AUC, repeat n times.
#    The middle 95% of those AUCs is the 95% interval ("0.68-0.73" in the results table).
#    Whole groups are drawn, not single windows, because windows of one group are not independent.
# ---------------------------------------------------------------------------------------------
def repo_bootstrap(scores, y, groups, n=1000, seed=0):
    """95% intervals for ROC-AUC and PR-AUC, resampling whole repositories with replacement."""
    rng = np.random.default_rng(seed)                               # fixed randomness (reproducible)
    repos = np.unique(groups)                                       # list of all groups
    index = {r: np.flatnonzero(groups == r) for r in repos}         # rows belonging to each group
    roc, pr = [], []
    for _ in range(n):                                              # repeat n times
        idx = np.concatenate([index[r] for r in rng.choice(repos, size=len(repos), replace=True)])
        if 0 < y[idx].sum() < len(idx):                             # AUC needs both answers present
            roc.append(roc_auc_score(y[idx], scores[idx]))
            pr.append(average_precision_score(y[idx], scores[idx]))
    ci = lambda v: f"{np.percentile(v, 2.5):.2f}-{np.percentile(v, 97.5):.2f}"  # 2.5% to 97.5%
    return ci(roc), ci(pr)


def score_row(name, feature_set, scores, y, groups):
    """One results row for the pilot main(): AUC, PR-AUC with intervals, recall at 20%."""
    roc_ci, pr_ci = repo_bootstrap(scores, y, groups)
    return {"model": name, "features": feature_set,
            "roc_auc": round(roc_auc_score(y, scores), 3), "roc_auc_95ci": roc_ci,
            "pr_auc": round(average_precision_score(y, scores), 3), "pr_auc_95ci": pr_ci,
            f"recall_at_{int(ALERT_RATE * 100)}pct": round(recall_at(scores, y), 3)}


# ---------------------------------------------------------------------------------------------
# main(): PILOT ONLY (46 original repositories, samples.csv, writes to analysis/).
# The report's RQ3 numbers come from rq3_codage.py instead.
# ---------------------------------------------------------------------------------------------
def main():
    out = Path("analysis")
    out.mkdir(exist_ok=True)
    data = load()
    y, groups = data["y"].to_numpy(), data["repo"].to_numpy()
    base_rate = y.mean()

    rows = [{"model": "baseline_base_rate", "features": "-", "roc_auc": 0.5, "roc_auc_95ci": "-",
             "pr_auc": round(base_rate, 3), "pr_auc_95ci": "-",
             f"recall_at_{int(ALERT_RATE * 100)}pct": ALERT_RATE}]
    recency = data["days_since_last_review"].fillna(data["days_since_last_review"].median()).to_numpy()
    rows.append(score_row("baseline_days_since_last_review", "days_since_last_review", recency, y, groups))

    for set_name, cols in FEATURE_SETS.items():
        X = data[cols].to_numpy(dtype=float)
        for model_name, model in models().items():
            rows.append(score_row(model_name, set_name, loro_scores(model, X, y, groups), y, groups))
    results = pd.DataFrame(rows)
    results.to_csv(out / "rq3_results.csv", index=False)

    rf = models()["random_forest"].fit(data[FEATURES].to_numpy(dtype=float), y)
    importance = (pd.DataFrame({"feature": FEATURES,
                                "importance": rf[-1].feature_importances_.round(3)})
                  .sort_values("importance", ascending=False))
    importance.to_csv(out / "rq3_importance.csv", index=False)

    lines = [
        "# RQ3: predicting that the reviewer stops (rolling windows, leave-one-repository-out)",
        "",
        f"Windows: {len(data)} from {data['repo'].nunique()} repositories; "
        f"positive (stop in the next 90 days): {y.sum()} ({base_rate:.1%}) "
        f"= {int((data['label'] == 'Discontinued').sum())} Discontinued + "
        f"{int((data['label'] == 'Transitional').sum())} Transitional, "
        f"from {data.loc[data['y'] == 1, 'repo'].nunique()} repositories.",
        "",
        results.to_markdown(index=False),
        "",
        "Random-forest feature importance (all features, fitted on all windows):",
        "",
        importance.to_markdown(index=False),
        "",
        "Caveats:",
        "- Few positives from few repositories: the scores would move noticeably with a handful of different repositories.",
        "- Windows of one repository overlap and are not independent; leave-one-repository-out keeps them",
        "  out of training, but the pooled scores still weight repositories with many windows more.",
        "- PR-AUC should be compared with the base rate, not with 1.0.",
    ]
    (out / "rq3_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":   # runs main() only when started with "python rq3.py", not on import
    main()
