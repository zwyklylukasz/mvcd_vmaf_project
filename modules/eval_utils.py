import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from modules.data_loader import build_preprocessor


def evaluate_model_cv(
    estimator,
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    meta: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    n_splits: int = 5,
    results_dir: str | Path = "results",
):
    """Przeprowadza 5-krotną walidację GroupKFold, zapisuje CSV i wykresy."""
    out_dir = Path(results_dir)
    out_dir.mkdir(exist_ok=True)

    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(y), dtype=float)
    fold_rows = []
    pred_times_ms = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        pipe = Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols)),
            ("model", clone(estimator)),
        ])

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        pred_ms = ((time.perf_counter() - t1) / len(X_test)) * 1000.0
        pred_times_ms.append(pred_ms)

        oof_preds[test_idx] = y_pred
        fold_rows.append({
            "model": model_name,
            "fold": fold,
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "MAE": mean_absolute_error(y_test, y_pred),
            "R2": r2_score(y_test, y_pred),
            "fit_s": fit_s,
            "pred_ms": pred_ms,
        })

    df_folds = pd.DataFrame(fold_rows)
    abs_err = np.abs(y.values - oof_preds)
    cov_2 = np.mean(abs_err <= 2.0) * 100.0
    cov_4 = np.mean(abs_err <= 4.0) * 100.0

    print(f"\n=== WYNIKI: {model_name} (5-Fold GroupKFold) ===")
    print(f"RMSE:  {df_folds['RMSE'].mean():.3f} ± {df_folds['RMSE'].std():.3f} pkt VMAF")
    print(f"MAE:   {df_folds['MAE'].mean():.3f} ± {df_folds['MAE'].std():.3f} pkt VMAF")
    print(f"R^2:   {df_folds['R2'].mean():.4f} ± {df_folds['R2'].std():.4f}")
    print(f"Błąd <= 2 pkt VMAF: {cov_2:.1f}% | Błąd <= 4 pkt VMAF: {cov_4:.1f}%")
    print(f"Średni czas treningu/fold: {df_folds['fit_s'].mean():.2f} s | Predykcja: {np.mean(pred_times_ms):.4f} ms/próbkę")

    # Zapis metryk foldów i porównania 1:1
    df_folds.to_csv(out_dir / f"{model_name}_foldy.csv", index=False)

    comp = meta.copy()
    comp["VMAF_pelnoreferencyjny"] = np.round(y.values, 2)
    comp[f"VMAF_{model_name}"] = np.round(oof_preds, 2)
    comp["roznica_pkt"] = np.round(oof_preds - y.values, 2)
    comp["blad_bezwzgledny"] = np.round(abs_err, 2)
    comp.to_csv(out_dir / f"{model_name}_porownanie.csv", index=False)

    # Wykres 1: Rzeczywisty VMAF vs Predykcja ML
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(y, oof_preds, alpha=0.12, s=8, color="#1a3e72", edgecolors="none")
    plt.plot([0, 100], [0, 100], "r--", lw=1.5, label="Idealna zgodność (y = x)")
    plt.xlabel("VMAF – metoda pełnoreferencyjna (rzeczywisty)")
    plt.ylabel(f"VMAF – predykcja ({model_name})")
    plt.title(f"{model_name}: RMSE={df_folds['RMSE'].mean():.2f}, MAE={df_folds['MAE'].mean():.2f}, R²={df_folds['R2'].mean():.3f}")
    plt.xlim(0, 102)
    plt.ylim(0, 102)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{model_name}_scatter.png", dpi=300)
    plt.close()

    # Wykres 2: Histogram błędów
    plt.figure(figsize=(6.5, 4.5))
    plt.hist(abs_err, bins=50, range=(0, 15), color="#2c5282", edgecolor="white", alpha=0.85)
    plt.axvline(2.0, color="green", linestyle="--", label=f"≤ 2 pkt ({cov_2:.1f}%)")
    plt.axvline(4.0, color="orange", linestyle="--", label=f"≤ 4 pkt ({cov_4:.1f}%)")
    plt.xlabel("Błąd bezwzględny |VMAF_ML - VMAF_referencyjny| [pkt]")
    plt.ylabel("Liczba przypadków")
    plt.title(f"Rozkład błędu predykcji – {model_name}")
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{model_name}_errors.png", dpi=300)
    plt.close()

    return df_folds, oof_preds