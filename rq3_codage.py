"""
rq3_codage.py - COIS-3060H: RQ3 on the 780 CodAGE pairs (samples_codage_pairs.csv from merge_codage.py)

THIS is the run behind the RQ3 numbers in the report. Read main() from top to bottom:
    Step 1  load the windows, make the answer column y
    Step 2  baseline: always predict "continues"
    Step 3  the two models x three feature sets, with 10-fold cross-validation grouped by pair
    Step 4  baseline: rank windows by days since the last review
    Step 5  leakage check: the same Random Forest with a RANDOM split
    Step 6  feature importance of the Random Forest
    Step 7  write the summary file
It uses the building blocks in rq3.py (load, models, loro_scores, repo_bootstrap).

Same task, features, models and metrics as rq3.py, with two differences:
- Groups are CodAGE pairs: both repositories of a pair (and all their windows) are always in the same
  fold, as merge_codage.py asks, so a test pair is never seen in training.
- 10-fold grouped cross-validation (GroupKFold) instead of leave-one-out: with ~730 pairs, holding out
  one at a time would mean ~730 model fits per setting; 10 folds keep the same rule (no overlap
  between training and test groups) at a fraction of the cost.
Precision, recall and F1 use the default decision threshold of 0.5 on the predicted probability (the
models use class_weight="balanced"); the days-since-last-review baseline flags the same number of windows
as the random forest, so its precision and recall are comparable.

Writes analysis_codage/rq3_results.csv, rq3_importance.csv, rq3_summary.md.
Usage:  python rq3_codage.py      (takes a few minutes)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

import rq3   # the building blocks: load, models, loro_scores, repo_bootstrap, FEATURES, FEATURE_SETS

N_FOLDS = 10   # the pairs are split into 10 parts; each part is the test set once


def threshold_metrics(pred, y):
    """Precision, recall, F1 for 0/1 predictions (pred) against the answers (y)."""
    return {"precision": round(precision_score(y, pred, zero_division=0), 3),  # of the alarms, share correct
            "recall": round(recall_score(y, pred), 3),                         # of the real stops, share caught
            "f1": round(f1_score(y, pred, zero_division=0), 3),                # combines the two
            "flagged": int(pred.sum())}                                        # how many alarms were raised


def row(name, features, scores, y, groups, pred):
    """One row of the results table: AUC and PR-AUC with 95% intervals, then precision/recall/F1."""
    roc_ci, pr_ci = rq3.repo_bootstrap(scores, y, groups, n=500)   # 500 redraws of the pairs
    r = {"model": name, "features": features,
         "roc_auc": round(roc_auc_score(y, scores), 3), "roc_auc_95ci": roc_ci,
         "pr_auc": round(average_precision_score(y, scores), 3), "pr_auc_95ci": pr_ci}
    r.update(threshold_metrics(pred, y))
    return r


def main():
    out = Path("analysis_codage")
    out.mkdir(exist_ok=True)

    # Step 1: windows of the complete CodAGE pairs; y = 1 for Discontinued/Transitional, 0 for Continued
    data = rq3.load("samples_codage_pairs.csv")
    # groups = the PAIR id, so both repositories of a pair always end up on the same side
    y, groups = data["y"].to_numpy(), data["pair"].astype(str).to_numpy()
    base = y.mean()   # share of "stops" windows (4.8%)

    # Step 2: baseline 1, always predict "continues": AUC 0.5, catches nothing (recall 0)
    rows = [{"model": "baseline_always_continues", "features": "-", "roc_auc": 0.5, "roc_auc_95ci": "-",
             "pr_auc": round(base, 3), "pr_auc_95ci": "-", "precision": 0.0, "recall": 0.0, "f1": 0.0,
             "flagged": 0}]

    # Step 3: every combination of feature set (all / no_recency / size_only) and model (LR / RF)
    rf_flagged = None
    for set_name, cols in rq3.FEATURE_SETS.items():
        X = data[cols].to_numpy(dtype=float)                      # the feature table for this set
        for model_name, model in rq3.models().items():
            # probability of stopping for every window, each from a model that never saw its pair
            scores = rq3.loro_scores(model, X, y, groups, n_folds=N_FOLDS)
            pred = (scores >= 0.5).astype(int)                    # alarm when probability >= 0.5
            if set_name == "all" and model_name == "random_forest":
                rf_flagged = pred.sum()                           # remember how many alarms RF raised
            rows.append(row(model_name, set_name, scores, y, groups, pred))

    # Step 4: baseline 2, "longer silence = more likely to stop". The score is simply the number of days
    # since the last review (missing values filled with the median). To compare fairly, it raises
    # exactly as many alarms as the Random Forest: the windows with the longest silence.
    recency = data["days_since_last_review"].fillna(data["days_since_last_review"].median()).to_numpy()
    top = np.zeros(len(y), dtype=int)
    top[np.argsort(-recency, kind="stable")[:rf_flagged]] = 1
    rows.insert(1, row("baseline_days_since_last_review", "days_since_last_review", recency, y, groups, top))
    results = pd.DataFrame(rows)
    results.to_csv(out / "rq3_results.csv", index=False)

    # Step 5: leakage check. Same Random Forest, but a RANDOM split that ignores pairs (StratifiedKFold
    # only keeps the share of "stops" equal in each part). Overlapping windows of one repository can then
    # be in training and testing at the same time, so this AUC is expected to be too high.
    X = data[rq3.FEATURES].to_numpy(dtype=float)
    rand = np.full(len(y), np.nan)
    for train, test in StratifiedKFold(N_FOLDS, shuffle=True, random_state=0).split(X, y):
        m = rq3.models()["random_forest"].fit(X[train], y[train])
        rand[test] = m.predict_proba(X[test])[:, 1]
    random_auc = round(roc_auc_score(y, rand), 3)

    # Step 6: which features the Random Forest relies on most (fitted once on all windows).
    # Importance = how much a feature helps the trees separate "stops" from "continues", summed over trees.
    rf = rq3.models()["random_forest"].fit(X, y)
    importance = (pd.DataFrame({"feature": rq3.FEATURES, "importance": rf[-1].feature_importances_.round(3)})
                  .sort_values("importance", ascending=False))
    importance.to_csv(out / "rq3_importance.csv", index=False)

    # Step 7: write everything into analysis_codage/rq3_summary.md (and print it)
    grouped_auc = results.query("model == 'random_forest' and features == 'all'")["roc_auc"].iloc[0]
    lines = [
        "# RQ3 on the CodAGE pairs (10-fold cross-validation grouped by pair)",
        "",
        f"Windows: {len(data)} from {data['repo'].nunique()} repositories in {data['pair'].nunique()} pairs; "
        f"stops in the next 90 days: {y.sum()} ({base:.1%}) = "
        f"{int((data['label'] == 'Discontinued').sum())} Discontinued + "
        f"{int((data['label'] == 'Transitional').sum())} Transitional; always-continues accuracy {1 - base:.1%}.",
        "",
        results.to_markdown(index=False),
        "",
        f"Leakage check, random forest with all features: random split ROC-AUC {random_auc} "
        f"vs grouped split {grouped_auc}.",
        "",
        "Random-forest feature importance (all features, fitted on all windows):",
        "",
        importance.to_markdown(index=False),
    ]
    (out / "rq3_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
