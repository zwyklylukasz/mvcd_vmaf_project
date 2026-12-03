import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class CustomRidgeRegressor(BaseEstimator, RegressorMixin):
    """
    Samodzielna implementacja Regresji Grzbietowej (Ridge Regression) w NumPy,
    zgodna z API scikit-learn (BaseEstimator, RegressorMixin).
    """

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if self.fit_intercept:
            # Dodanie kolumny jedynek dla wyrazu wolnego (biasu)
            X_design = np.c_[np.ones((X.shape[0], 1)), X]
            reg_matrix = np.eye(X_design.shape[1]) * self.alpha
            reg_matrix[0, 0] = 0.0  # Nie nakładamy kary L2 na wyraz wolny
        else:
            X_design = X
            reg_matrix = np.eye(X_design.shape[1]) * self.alpha

        A = X_design.T @ X_design + reg_matrix
        b = X_design.T @ y

        try:
            weights = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            weights = np.linalg.pinv(A) @ b

        if self.fit_intercept:
            self.intercept_ = float(weights[0])
            self.coef_ = weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = weights

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X @ self.coef_ + self.intercept_