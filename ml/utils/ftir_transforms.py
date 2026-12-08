"""Spectral preprocessing transformers used by the saved FTIR pipelines."""

import numpy as np
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin


class SNVTransformer(BaseEstimator, TransformerMixin):
    """Apply Standard Normal Variate normalization to each spectrum."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "SNVTransformer":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        mean = np.mean(X, axis=1, keepdims=True)
        std = np.std(X, axis=1, keepdims=True)
        std[std == 0] = 1.0
        return (X - mean) / std


class SavgolSNVTransformer(BaseEstimator, TransformerMixin):
    """Apply the trained Savitzky-Golay first derivative, then SNV."""

    def __init__(
        self,
        window_length: int = 15,
        polyorder: int = 2,
        deriv: int = 1,
    ) -> None:
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "SavgolSNVTransformer":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        derivative = savgol_filter(
            X,
            window_length=self.window_length,
            polyorder=self.polyorder,
            deriv=self.deriv,
            axis=1,
        )
        mean = np.mean(derivative, axis=1, keepdims=True)
        std = np.std(derivative, axis=1, keepdims=True)
        std[std == 0] = 1.0
        return (derivative - mean) / std
