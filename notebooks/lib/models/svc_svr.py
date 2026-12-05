import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator
from sklearn.utils import check_array

class SVR(BaseEstimator):
    def __init__(self, kernel="rbf", C=1.0, epsilon=0.1, gamma="scale"):
        self.kernel = kernel
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma

    def _kernel(self, A, B):
        if self.kernel == "linear":
            K = A @ B.T
        elif self.kernel == "rbf":
            sq = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
            K = np.exp(-self.gamma_ * np.maximum(sq, 0))
        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")
        return K + 1  # +1 absorbs the bias term

    def fit(self, X, y):
        X = check_array(X)
        y = np.asarray(y, dtype=float)
        n, d = X.shape

        if self.gamma == "scale":
            self.gamma_ = 1.0 / (d * X.var()) if X.var() > 0 else 1.0
        elif self.gamma == "auto":
            self.gamma_ = 1.0 / d
        else:
            self.gamma_ = float(self.gamma)

        K = self._kernel(X, X)

        def objective(z):
            beta = z[:n] - z[n:]
            Kb = K @ beta
            value = 0.5 * beta @ Kb - y @ beta + self.epsilon * z.sum()
            grad_beta = Kb - y
            return value, np.concatenate([grad_beta + self.epsilon, -grad_beta + self.epsilon])

        res = minimize(objective, np.zeros(2 * n), jac=True, method="L-BFGS-B",
                       bounds=[(0, self.C)] * (2 * n))
        self.beta_ = res.x[:n] - res.x[n:]
        self.X_fit_ = X
        return self

    def predict(self, X):
        X = check_array(X)
        return self._kernel(X, self.X_fit_) @ self.beta_



class SVC(BaseEstimator):
    def __init__(self, kernel="rbf", C=1.0, gamma="scale"):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma

    def _kernel(self, A, B):
        if self.kernel == "linear":
            K = A @ B.T
        elif self.kernel == "rbf":
            sq = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
            K = np.exp(-self.gamma_ * np.maximum(sq, 0))
        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")
        return K + 1  # +1 absorbs the bias term

    def _fit_binary(self, K, t):
        n = len(t)
        Q = K * np.outer(t, t)

        def objective(a):
            Qa = Q @ a
            return 0.5 * a @ Qa - a.sum(), Qa - 1

        res = minimize(objective, np.zeros(n), jac=True, method="L-BFGS-B", bounds=[(0, self.C)] * n)
        return res.x * t  # a_i * t_i

    def fit(self, X, y):
        X = check_array(X)
        y = np.asarray(y)
        n, d = X.shape
        self.classes_ = np.unique(y)

        if self.gamma == "scale":
            self.gamma_ = 1.0 / (d * X.var()) if X.var() > 0 else 1.0
        elif self.gamma == "auto":
            self.gamma_ = 1.0 / d
        else:
            self.gamma_ = float(self.gamma)

        K = self._kernel(X, X)
        if len(self.classes_) == 2:
            t = np.where(y == self.classes_[1], 1.0, -1.0)
            self.coef_ = self._fit_binary(K, t)[:, None]
        else:  # one-vs-rest
            self.coef_ = np.column_stack(
                [self._fit_binary(K, np.where(y == c, 1.0, -1.0)) for c in self.classes_]
            )
        self.X_fit_ = X
        return self

    def decision_function(self, X):
        scores = self._kernel(check_array(X), self.X_fit_) @ self.coef_
        return scores.ravel() if scores.shape[1] == 1 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            return self.classes_[(scores > 0).astype(int)]
        return self.classes_[scores.argmax(1)]