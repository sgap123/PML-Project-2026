"""Per-class k-means classifier, implemented from scratch with NumPy.

K-means is run separately on the rows of each class, and every centroid is
labelled with the class it came from. A sample is predicted with the label of
its nearest centroid. Because each class always owns its own centroids, a small
class (e.g. ``Negative`` at ~4%) can never be swallowed by a big one, which is
what happens with plain cluster-then-majority-vote k-means.

The estimator receives already-preprocessed (imputed, encoded, scaled) matrices
and is meant to be wrapped by ``BaseModel``:

    from notebooks.lib.base import BaseModel
    from notebooks.lib.preprocessing import create_preprocessor

    model = BaseModel(
        estimator=PerClassKMeansClassifier(ks={"Beneficial": 2, "Neutral": 1, "Negative": 1}),
        preprocessor=create_preprocessor(scale_numeric=True),
    )
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin  # get_params/set_params only, for Pipeline + CV

from notebooks.config import RANDOM_SEED


def _sq_distances(points: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances, shape (n_points, n_centroids)."""
    return ((points[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)


def kmeans(points, k, *, iterations=100, n_init=1, rng=None):
    """K-means (Lloyd's algorithm) from scratch.

    Centroids are initialised from ``k`` distinct data points. The algorithm is
    restarted ``n_init`` times and the run with the lowest inertia is kept.

    Returns:
        history: (T, k, n_features) centroids at every step; ``history[-1]`` are final
        labels:  (n_points,) cluster index of each point for the final centroids
        inertia: within-cluster sum of squared distances for the final centroids
    """
    points = np.asarray(points, dtype=float)
    n_points = len(points)
    if not 1 <= k <= n_points:
        raise ValueError(f"k must be between 1 and the number of points ({n_points}); got {k}.")
    if np.isnan(points).any():
        # one NaN makes every distance NaN and argmin silently returns 0
        raise ValueError("points contain NaN; impute before clustering.")
    rng = np.random.default_rng(rng)

    best = None
    for _ in range(n_init):
        history = [points[rng.choice(n_points, k, replace=False)]]
        for _ in range(iterations):
            centroids = history[-1]
            labels = _sq_distances(points, centroids).argmin(axis=1)

            new_centroids = centroids.copy()  # an empty cluster keeps its old centroid
            for cid in range(k):
                members = labels == cid
                if members.any():
                    new_centroids[cid] = points[members].mean(axis=0)
            history.append(new_centroids)

            if np.allclose(new_centroids, centroids):
                break

        history = np.array(history)
        sq = _sq_distances(points, history[-1])
        labels = sq.argmin(axis=1)
        inertia = float(sq[np.arange(n_points), labels].sum())
        if best is None or inertia < best[2]:
            best = (history, labels, inertia)

    return best


class PerClassKMeansClassifier(ClassifierMixin, BaseEstimator):
    """Run k-means inside each class; predict the class of the nearest centroid.

    Parameters:
        ks:           dict ``{class_label: k}``. Missing classes default to k=1, and
                      ``None`` means one centroid per class (a nearest-class-mean classifier).
                      A dict, not a tuple, because classes are sorted alphabetically
                      internally (Beneficial, Negative, Neutral).
        iterations:   maximum k-means iterations per run
        n_init:       k-means restarts per class; the lowest-inertia run is kept
        random_state: seed for centroid initialisation
    """

    def __init__(self, ks=None, iterations=100, n_init=10, random_state=RANDOM_SEED):
        self.ks = ks
        self.iterations = iterations
        self.n_init = n_init
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)

        ks = dict(self.ks or {})
        unknown = set(ks) - set(self.classes_)
        if unknown:
            raise ValueError(f"ks has classes not present in y: {sorted(unknown)}")

        rng = np.random.default_rng(self.random_state)
        self.ks_, self.history_, self.labels_, self.inertia_ = {}, {}, {}, {}
        centers, center_class = [], []
        for class_idx, label in enumerate(self.classes_):
            k = int(ks.get(label, 1))
            points = X[y == label]
            if k > len(points):
                raise ValueError(f"k={k} for class {label!r} exceeds its {len(points)} training rows.")
            history, labels, inertia = kmeans(
                points, k, iterations=self.iterations, n_init=self.n_init, rng=rng
            )
            self.ks_[label] = k
            self.history_[label] = history
            self.labels_[label] = labels
            self.inertia_[label] = inertia
            centers.append(history[-1])
            center_class.append(np.full(k, class_idx))

        self.cluster_centers_ = np.vstack(centers)
        self.cluster_class_idx_ = np.concatenate(center_class)
        self.cluster_labels_ = self.classes_[self.cluster_class_idx_]
        self.n_features_in_ = X.shape[1]
        return self

    def class_distances(self, X):
        """Distance from each sample to the nearest centroid of every class, shape (n, n_classes)."""
        X = np.asarray(X, dtype=float)
        dists = np.sqrt(_sq_distances(X, self.cluster_centers_))
        out = np.full((len(X), len(self.classes_)), np.inf)
        for class_idx in range(len(self.classes_)):
            out[:, class_idx] = dists[:, self.cluster_class_idx_ == class_idx].min(axis=1)
        return out

    def predict(self, X):
        return self.classes_[self.class_distances(X).argmin(axis=1)]

    def predict_proba(self, X):
        """Softmax over negative nearest-centroid distances (columns follow ``classes_``).

        These are relative-closeness scores, not calibrated probabilities. Their argmax
        always equals ``predict``.
        """
        scores = -self.class_distances(X)
        scores -= scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return exp / exp.sum(axis=1, keepdims=True)
