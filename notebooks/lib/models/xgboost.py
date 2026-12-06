import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin


class HistTreeBuilder:
    """Grows single regression trees from gradients g and hessians h (XGBoost's "hist" method).

    Used by both XGBoostRegressor and XGBoostClassifier, which only differ in the loss
    (and therefore in g and h).
    - leaf weight:  w = -G / (H + reg_lambda)
    - split gain:   0.5 * [GL²/(HL+λ) + GR²/(HR+λ) - G²/(H+λ)] - gamma

    Usage: call fit_bins(X) once, then build(...) once per boosting round.
    """

    def __init__(self, max_depth, reg_lambda, gamma, min_child_weight, max_bins):
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.max_bins = max_bins

    def fit_bins(self, X):
        """Cut every feature into quantile bins and return the binned data."""
        quantiles = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        self.bin_edges_ = [np.unique(np.quantile(X[:, j], quantiles)) for j in range(X.shape[1])]
        # features with few distinct values have fewer edges, so fewer valid split positions
        n_edges = np.array([len(e) for e in self.bin_edges_])
        self.valid_split_ = np.arange(self.max_bins - 1) < n_edges[:, None]
        self.gain_importance_ = np.zeros(X.shape[1])  # summed over all trees built
        # bin k holds values x <= edges[k]; the last bin holds everything larger
        return np.column_stack([
            np.searchsorted(edges, X[:, j], side="left") for j, edges in enumerate(self.bin_edges_)
        ])

    def build(self, X_binned, g, h, rows):
        """Grow one tree on the samples `rows` and return it as a dict of arrays."""
        n_features = X_binned.shape[1]
        n_bins = self.max_bins
        offsets = np.arange(n_features) * n_bins
        lam = self.reg_lambda
        tree = {"feature": [], "threshold": [], "left": [], "right": [], "value": []}

        def new_node():
            for key in tree:
                tree[key].append(-1 if key in ("feature", "left", "right") else 0.0)
            return len(tree["value"]) - 1

        def grow(node, idx, depth):
            G, H = g[idx].sum(), h[idx].sum()
            tree["value"][node] = -G / (H + lam)
            if depth >= self.max_depth or len(idx) < 2:
                return

            # gradient and hessian sums per (feature, bin) with one bincount
            flat = (X_binned[idx] + offsets).ravel()
            G_bins = np.bincount(flat, weights=np.repeat(g[idx], n_features), minlength=n_features * n_bins).reshape(n_features, n_bins)
            H_bins = np.bincount(flat, weights=np.repeat(h[idx], n_features), minlength=n_features * n_bins).reshape(n_features, n_bins)
            GL, HL = np.cumsum(G_bins, axis=1)[:, :-1], np.cumsum(H_bins, axis=1)[:, :-1]
            GR, HR = G - GL, H - HL

            gain = 0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam) - G**2 / (H + lam)) - self.gamma
            valid = (HL >= self.min_child_weight) & (HR >= self.min_child_weight) & self.valid_split_
            gain = np.where(valid, gain, -np.inf)

            j, k = np.unravel_index(np.argmax(gain), gain.shape)
            if gain[j, k] <= 0:
                return  # no split improves the regularised objective: keep as leaf

            self.gain_importance_[j] += gain[j, k]
            go_left = X_binned[idx, j] <= k
            left, right = new_node(), new_node()
            tree["feature"][node], tree["threshold"][node] = j, self.bin_edges_[j][k]
            tree["left"][node], tree["right"][node] = left, right
            grow(left, idx[go_left], depth + 1)
            grow(right, idx[~go_left], depth + 1)

        grow(new_node(), rows, 0)
        return {key: np.array(v) for key, v in tree.items()}

    @staticmethod
    def predict(tree, X):
        """Leaf weight of every row of X in one tree."""
        node = np.zeros(len(X), dtype=int)
        while True:
            is_split = tree["feature"][node] >= 0
            if not is_split.any():
                return tree["value"][node]
            rows = np.flatnonzero(is_split)
            n = node[rows]
            go_left = X[rows, tree["feature"][n]] <= tree["threshold"][n]
            node[rows] = np.where(go_left, tree["left"][n], tree["right"][n])



class XGBoostRegressor(RegressorMixin, BaseEstimator):
    """Gradient boosted regression trees in the style of XGBoost, using squared error loss.

    Each round fits a tree (see HistTreeBuilder) to the gradient g and hessian h of the
    loss. For squared error, g = prediction - y and h = 1.
    """

    def __init__(
        self,
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        reg_lambda=1.0,
        gamma=0.0,
        min_child_weight=1.0,
        subsample=1.0,
        max_bins=64,
        random_state=42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.max_bins = max_bins
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        builder = HistTreeBuilder(
            self.max_depth, self.reg_lambda, self.gamma, self.min_child_weight, self.max_bins
        )
        X_binned = builder.fit_bins(X)

        self.base_score_ = y.mean()
        pred = np.full(len(y), self.base_score_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            g = pred - y          # gradient of 0.5 * (pred - y)^2
            h = np.ones_like(y)   # hessian
            rows = np.arange(len(y))
            if self.subsample < 1.0:
                rows = rng.choice(len(y), size=int(self.subsample * len(y)), replace=False)
            tree = builder.build(X_binned, g, h, rows)
            pred += self.learning_rate * HistTreeBuilder.predict(tree, X)
            self.trees_.append(tree)

        self.gain_importance_ = builder.gain_importance_
        total = self.gain_importance_.sum()
        self.feature_importances_ = self.gain_importance_ / total if total > 0 else self.gain_importance_
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        pred = np.full(len(X), self.base_score_)
        for tree in self.trees_:
            pred += self.learning_rate * HistTreeBuilder.predict(tree, X)
        return pred


class XGBoostClassifier(ClassifierMixin, BaseEstimator):
    """Multiclass gradient boosted trees (softmax loss), one tree per class per round.

    Same boosting as XGBoostRegressor, with the softmax loss:
    - gradient:  g_k = p_k - y_k
    - hessian:   h_k = 2 * p_k * (1 - p_k)
    """

    def __init__(
        self,
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        reg_lambda=1.0,
        gamma=0.0,
        min_child_weight=1.0,
        subsample=1.0,
        max_bins=64,
        class_weight=None,
        random_state=42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.max_bins = max_bins
        self.class_weight = class_weight
        self.random_state = random_state

    @staticmethod
    def _softmax(scores):
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def _raw_scores(self, X):
        scores = np.tile(self.base_score_, (len(X), 1))
        for round_trees in self.trees_:
            for k, tree in enumerate(round_trees):
                scores[:, k] += self.learning_rate * HistTreeBuilder.predict(tree, X)
        return scores

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        n, K = len(y_idx), len(self.classes_)
        Y = np.eye(K)[y_idx]
        counts = np.bincount(y_idx)
        weight = (n / (K * counts))[y_idx] if self.class_weight == "balanced" else np.ones(n)
        rng = np.random.default_rng(self.random_state)
        builder = HistTreeBuilder(
            self.max_depth, self.reg_lambda, self.gamma, self.min_child_weight, self.max_bins
        )
        X_binned = builder.fit_bins(X)

        self.base_score_ = np.log(counts / n)  # start from the class priors
        scores = np.tile(self.base_score_, (n, 1))
        self.trees_ = []
        for _ in range(self.n_estimators):
            p = self._softmax(scores)
            rows = np.arange(n)
            if self.subsample < 1.0:
                rows = rng.choice(n, size=int(self.subsample * n), replace=False)
            round_trees = []
            for k in range(K):
                g = weight * (p[:, k] - Y[:, k])
                h = weight * np.maximum(2 * p[:, k] * (1 - p[:, k]), 1e-6)
                tree = builder.build(X_binned, g, h, rows)
                scores[:, k] += self.learning_rate * HistTreeBuilder.predict(tree, X)
                round_trees.append(tree)
            self.trees_.append(round_trees)

        self.gain_importance_ = builder.gain_importance_
        total = self.gain_importance_.sum()
        self.feature_importances_ = self.gain_importance_ / total if total > 0 else self.gain_importance_
        return self

    def predict_proba(self, X):
        return self._softmax(self._raw_scores(np.asarray(X, dtype=float)))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]