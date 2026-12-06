"""K-means from scratch (NumPy) and a per-class k-means at-risk screen.

Two things live in this file:

1. ``kmeans``: plain k-means (Lloyd's algorithm). Used on its own to group
   students by their habits (unsupervised).

2. ``PerClassKMeansScreen``: a classifier built on ``kmeans``. K-means is run
   separately inside each class, so even a small class gets its own centroids.
   A student is then flagged as "at risk" when they are closer to an at-risk
   centroid than to a safe one:

       risk_score(x) = d_safe(x) - min(d_at_risk_class(x))
       flag x        if risk_score(x) > tau

   where ``d_c(x)`` is the distance from x to the nearest centroid of class c.
   With ``tau = 0`` this is plain nearest-centroid classification. A negative
   ``tau`` flags more students (fewer missed at-risk students, more false alarms).

The screen is a nearest-prototype classifier (close to LVQ, but with prototypes
placed by per-class k-means). ``risk_score`` is a distance margin in the units of
the scaled inputs, not a calibrated probability, so there is no ``predict_proba``.

The screen expects already preprocessed (imputed and scaled) numeric inputs, so it
is normally wrapped together with a preprocessor, e.g. in ``BaseModel``.
"""

from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def squared_distances(X, centroids):
    """Squared Euclidean distance from every row of X to every centroid.

    Returns an array of shape (n_rows, n_centroids).
    """
    diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    return (diff ** 2).sum(axis=2)


def kmeans(X, k, n_iter=100, n_init=10, random_state=None):
    """Run k-means on X and keep the best of ``n_init`` random starts.

    Each start picks k distinct rows of X as the initial centroids, then
    alternates between assigning rows to their nearest centroid and moving each
    centroid to the mean of its rows, until the centroids stop moving.

    Parameters:
        X:            array of shape (n_rows, n_features), no missing values
        k:            number of clusters
        n_iter:       maximum number of iterations per start
        n_init:       number of random starts
        random_state: seed (int) or a NumPy Generator

    Returns:
        centroids: array of shape (k, n_features)
        labels:    cluster index of each row, shape (n_rows,)
        inertia:   sum of squared distances from each row to its centroid
    """
    X = np.asarray(X, dtype=float)
    n_rows = len(X)
    if k < 1 or k > n_rows:
        raise ValueError(f"k must be between 1 and {n_rows}, got {k}.")
    if np.isnan(X).any():
        raise ValueError("X contains NaN values; impute them before clustering.")

    rng = np.random.default_rng(random_state)
    best_centroids, best_labels, best_inertia = None, None, np.inf

    for _ in range(n_init):
        start_rows = rng.choice(n_rows, size=k, replace=False)
        centroids = X[start_rows]

        for _ in range(n_iter):
            labels = squared_distances(X, centroids).argmin(axis=1)

            new_centroids = centroids.copy()
            for c in range(k):
                members = X[labels == c]
                if len(members) > 0:  # an empty cluster keeps its old centroid
                    new_centroids[c] = members.mean(axis=0)

            converged = np.allclose(new_centroids, centroids)
            centroids = new_centroids
            if converged:
                break

        dists = squared_distances(X, centroids)
        labels = dists.argmin(axis=1)
        inertia = dists.min(axis=1).sum()

        if inertia < best_inertia:
            best_centroids, best_labels, best_inertia = centroids, labels, inertia

    return best_centroids, best_labels, float(best_inertia)


class PerClassKMeansScreen(ClassifierMixin, BaseEstimator):
    """At-risk screen: k-means inside each class plus a threshold ``tau``.

    Parameters:
        ks:           dict ``{class_label: k}``, the number of centroids per class.
                      Classes that are missing get one centroid.
        tau:          flag a row as at risk if ``risk_score > tau``.
        safe_class:   the "not at risk" label; every other class counts as at risk.
        n_iter:       maximum k-means iterations
        n_init:       k-means random starts per class
        random_state: seed for the centroid initialisation

    Fitted attributes:
        classes_:         sorted class labels
        centroids_:       all centroids stacked, shape (total_k, n_features)
        centroid_class_:  the class label of each centroid
    """

    def __init__(self, ks=None, tau=0.0, safe_class="Beneficial",
                 n_iter=100, n_init=10, random_state=42):
        self.ks = ks
        self.tau = tau
        self.safe_class = safe_class
        self.n_iter = n_iter
        self.n_init = n_init
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)

        ks = dict(self.ks) if self.ks else {}
        unknown = set(ks) - set(self.classes_)
        if unknown:
            raise ValueError(f"ks has classes that are not in y: {sorted(unknown)}")
        if self.safe_class not in self.classes_:
            raise ValueError(f"safe_class {self.safe_class!r} is not in y.")
        if len(self.classes_) < 2:
            raise ValueError("y needs at least one class besides safe_class.")

        # One shared random generator, used class by class in sorted order
        rng = np.random.default_rng(self.random_state)
        all_centroids, all_labels = [], []
        for label in self.classes_:
            k = ks.get(label, 1)
            X_class = X[y == label]
            if k > len(X_class):
                raise ValueError(f"k={k} for class {label!r} is more than its {len(X_class)} rows.")
            centroids, _, _ = kmeans(X_class, k, n_iter=self.n_iter, n_init=self.n_init, random_state=rng)
            all_centroids.append(centroids)
            all_labels += [label] * k

        self.centroids_ = np.vstack(all_centroids)
        self.centroid_class_ = np.array(all_labels)
        self.n_features_in_ = X.shape[1]
        return self

    def class_distances(self, X):
        """Distance from each row to the nearest centroid of each class.

        Returns an array of shape (n_rows, n_classes), columns in ``classes_`` order.
        """
        X = np.asarray(X, dtype=float)
        dists = np.sqrt(squared_distances(X, self.centroids_))
        out = np.zeros((len(X), len(self.classes_)))
        for i, label in enumerate(self.classes_):
            out[:, i] = dists[:, self.centroid_class_ == label].min(axis=1)
        return out

    def _split_distances(self, X):
        """Distances to the safe class, and to each at-risk class."""
        d = self.class_distances(X)
        is_safe = self.classes_ == self.safe_class
        return d[:, is_safe][:, 0], d[:, ~is_safe], self.classes_[~is_safe]

    def risk_score(self, X):
        """d_safe - min(d_at_risk). Positive means closer to an at-risk centroid."""
        d_safe, d_risk, _ = self._split_distances(X)
        return d_safe - d_risk.min(axis=1)

    def risk_class(self, X):
        """The nearest at-risk class; used as the label when a row is flagged."""
        _, d_risk, risk_labels = self._split_distances(X)
        return risk_labels[d_risk.argmin(axis=1)]

    def predict(self, X):
        flagged = self.risk_score(X) > self.tau
        return np.where(flagged, self.risk_class(X), self.safe_class).astype(object)
