"""SMOTE helper for the DermaDarah model (same idea as our Excel SMOTE file).

SMOTE (Synthetic Minority Over-sampling TEchnique) makes NEW rows for the smaller class
("No" = never donated) until both classes are equal:
    new row = A + gap x (B - A)
A = a real "No" row, B = one of A's k nearest "No" rows, gap = random number between 0 and 1.

SMOTEClassifier wraps any scikit-learn model so that SMOTE runs INSIDE .fit() only.
That means: in cross-validation and GridSearchCV, SMOTE is applied to the training folds only,
and the test fold / test set always stays 100% real data (no data leakage).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.neighbors import NearestNeighbors


def smote(X, y, k=5, random_state=42):
    """Return X, y with synthetic minority rows added so both classes are the same size."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2 or counts[0] == counts[1]:
        return X, y
    minority = classes[np.argmin(counts)]
    need = counts.max() - counts.min()
    Xm = X[y == minority]
    k = min(k, len(Xm) - 1)
    if k < 1:
        return X, y
    rng = np.random.default_rng(random_state)
    # the k nearest minority neighbours of every minority row (first neighbour is itself, so k + 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xm)
    neigh = nn.kneighbors(Xm, return_distance=False)[:, 1:]
    a = rng.integers(0, len(Xm), size=need)                 # pick A
    b = neigh[a, rng.integers(0, k, size=need)]             # pick B among A's neighbours
    gap = rng.random((need, 1))                             # 0..1
    X_new = Xm[a] + gap * (Xm[b] - Xm[a])                   # new = A + gap x (B - A)
    return np.vstack([X, X_new]), np.concatenate([y, np.full(need, minority)])


class SMOTEClassifier(BaseEstimator, ClassifierMixin):
    """A model that balances its training data with SMOTE before learning."""

    def __init__(self, estimator=None, k=5, random_state=42):
        self.estimator = estimator
        self.k = k
        self.random_state = random_state

    def fit(self, X, y):
        Xb, yb = smote(X, y, k=self.k, random_state=self.random_state)
        self.estimator_ = clone(self.estimator).fit(Xb, yb)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)
