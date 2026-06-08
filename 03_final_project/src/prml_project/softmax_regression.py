from __future__ import annotations

import numpy as np
import scipy.optimize as opt
from sklearn.preprocessing import StandardScaler


class SoftmaxRegression:
    """Multiclass Softmax Regression with L2 regularization."""

    def __init__(self, c: float = 1.0, max_iter: int = 200):
        self.c = c
        self.max_iter = max_iter
        self.scaler = StandardScaler()
        self.classes_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SoftmaxRegression":
        x_scaled = self.scaler.fit_transform(x)
        self.classes_ = np.unique(y)
        n_samples, n_features = x_scaled.shape
        n_classes = len(self.classes_)

        class_to_idx = {label: idx for idx, label in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[label] for label in y])
        y_onehot = np.zeros((n_samples, n_classes))
        y_onehot[np.arange(n_samples), y_idx] = 1

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            weights = theta[: n_features * n_classes].reshape(n_features, n_classes)
            bias = theta[n_features * n_classes:]
            scores = x_scaled @ weights + bias
            scores -= scores.max(axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=1, keepdims=True)

            log_probs = np.log(probs[np.arange(n_samples), y_idx] + 1e-15)
            data_loss = -log_probs.mean()
            reg_loss = 0.5 / self.c * np.sum(weights ** 2)
            loss = data_loss + reg_loss

            dscores = (probs - y_onehot) / n_samples
            dweights = x_scaled.T @ dscores + (1.0 / self.c) * weights
            dbias = dscores.sum(axis=0)
            grad = np.concatenate([dweights.ravel(), dbias])
            return loss, grad

        initial = np.zeros(n_features * n_classes + n_classes)
        result = opt.minimize(
            fun=lambda theta: objective(theta)[0],
            x0=initial,
            jac=lambda theta: objective(theta)[1],
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )

        self.weights_ = result.x[: n_features * n_classes].reshape(n_features, n_classes)
        self.bias_ = result.x[n_features * n_classes:]
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.weights_ is None or self.bias_ is None:
            raise RuntimeError("Model must be fitted before prediction.")
        x_scaled = self.scaler.transform(x)
        scores = x_scaled @ self.weights_ + self.bias_
        scores -= scores.max(axis=1, keepdims=True)
        probs = np.exp(scores)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model must be fitted before prediction.")
        pred_idx = np.argmax(self.predict_proba(x), axis=1)
        return self.classes_[pred_idx]

    def score(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(x) == y))

