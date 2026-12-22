"""Checks for rq3.py on small made-up data (python -m pytest test_rq3.py, or python test_rq3.py).

Three checks:
    1. load() turns Discontinued/Transitional into y = 1, Continued into y = 0, and drops the rest.
    2. loro_scores() never trains on the repository it is testing (no data leakage).
    3. recall_at() counts the caught stops correctly.
"""

import numpy as np
import pandas as pd

import rq3


def test_load_maps_labels_and_drops_unlabelled(tmp_path):
    rows = [{"repo": "a", "label": "Continued"}, {"repo": "a", "label": "Discontinued"},
            {"repo": "b", "label": "Transitional"}, {"repo": "b", "label": "Excluded"},
            {"repo": "c", "label": "Not included"}]
    path = tmp_path / "s.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    data = rq3.load(path)
    assert list(data["label"]) == ["Continued", "Discontinued", "Transitional"]
    assert list(data["y"]) == [0, 1, 1]


class Recorder:
    """Stand-in model that records which repositories it was trained on."""
    def __init__(self, groups):
        self.groups, self.seen = groups, []

    def fit(self, X, y):
        self.seen.append(set(self.groups[X[:, 0].astype(int)]))
        return self

    def predict_proba(self, X):
        return np.column_stack([np.zeros(len(X)), np.full(len(X), 0.5)])


# Check 2 works like this: the fake model writes down which repositories it was trained on in each
# round. With 3 repositories (a, b, c) there are 3 rounds, and in each round the repository being
# tested must NOT be in the list of repositories used for training.
def test_test_repository_never_in_training():
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    y = np.array([0, 1, 0, 1, 0, 1])
    X = np.arange(len(y), dtype=float).reshape(-1, 1)  # column 0 = row index
    model = Recorder(groups)
    rq3.loro_scores(model, X, y, groups)
    assert len(model.seen) == 3
    for trained_on, held_out in zip(model.seen, ["a", "b", "c"]):
        assert held_out not in trained_on


def test_recall_at_top_share():
    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.05, 0.4, 0.6, 0.7, 0.01])
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    assert rq3.recall_at(scores, y, rate=0.2) == 0.5  # top 2 windows catch 1 of 2 stops


if __name__ == "__main__":
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        test_load_maps_labels_and_drops_unlabelled(pathlib.Path(d))
    test_test_repository_never_in_training()
    test_recall_at_top_share()
    print("all rq3 checks pass")
