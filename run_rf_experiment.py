import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from modules.data_loader import build_preprocessor, load_mvcd_data

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42

# Do pierwszego szybkiego testu możesz ustawić np. SAMPLE_N = 15000.
# Do finalnych wyników na całej bazie ustaw None.
SAMPLE_N = None


def run_cv_rf(X, y, groups, num_cols, cat_cols, n_estimators=100, max_depth=15, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(y))
    fold_metrics = []
    pred_times = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        pipe = Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols)),
            ("rf", RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ])

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        pred_ms = ((time.perf_counter() - t1) / len(X_test)) * 1000.0
        pred_times.append(pred_ms)

        oof_preds[test_idx] = y_pred
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        fold_metrics.append({"fold": fold, "RMSE": rmse, "MAE": mae, "R2": r2, "fit_s": fit_s})

    return oof_preds, pd.DataFrame(fold_metrics), np.mean(pred_times)


def main():
    print("1. Wczytywanie danych z MVCD...")
    X, y, groups, meta, num_cols, cat_cols = load_mvcd_data(
        mvcd_dir="MVCD",
        use_siti=True,
        sample_n=SAMPLE_N,
    )
    print(f"   Załadowano {len(X)} rekordów | Unikalnych filmów: {groups.nunique()}")
    print(f"   Cechy: {num_cols + cat_cols}\n")

    print("2. Trenowanie Random Forest (5-Fold GroupKFold)...")
    y_pred_ml, df_folds, avg_pred_ms = run_cv_rf(X, y, groups, num_cols, cat_cols)

    # --- PORÓWNANIE: METODA PEŁNOREFERENCYJNA vs MODEL ML ---
    abs_err = np.abs(y.values - y_pred_ml)
    cov_2 = np.mean(abs_err <= 2.0) * 100
    cov_4 = np.mean(abs_err <= 4.0) * 100

    print("\n=== WYNIKI ZBIORCZE (Pełnoreferencyjny VMAF vs Random Forest) ===")
    print(f"RMSE:  {df_folds['RMSE'].mean():.2f} ± {df_folds['RMSE'].std():.2f} pkt VMAF")
    print(f"MAE:   {df_folds['MAE'].mean():.2f} ± {df_folds['MAE'].std():.2f} pkt VMAF")
    print(f"R^2:   {df_folds['R2'].mean():.4f} ± {df_folds['R2'].std():.4f}")
    print(f"Błąd <= 2 pkt VMAF: {cov_2:.1f}% przypadków")
    print(f"Błąd <= 4 pkt VMAF: {cov_4:.1f}% przypadków")
    print(f"Średni czas predykcji ML: {avg_pred_ms:.4f} ms / próbkę")

    # Tabela porównawcza 1:1 (każdy film z bazy: VMAF pełnoreferencyjny vs ML)
    comparison = meta.copy()
    comparison["VMAF_pelnoreferencyjny"] = np.round(y.values, 2)
    comparison["VMAF_model_RF"] = np.round(y_pred_ml, 2)
    comparison["roznica_pkt"] = np.round(y_pred_ml - y.values, 2)
    comparison["blad_bezwzgledny"] = np.round(abs_err, 2)

    comparison.to_csv(RESULTS_DIR / "porownanie_pelny_vs_ml.csv", index=False)
    df_folds.to_csv(RESULTS_DIR / "rf_wyniki_foldy.csv", index=False)

    print("\n=== PRZYKŁADOWE 15 PRÓBEK (Pełnoreferencyjny vs Random Forest) ===")
    print(comparison.sample(15, random_state=RANDOM_STATE).to_string(index=False))

    # --- WYKRES 1: Rzeczywisty VMAF (pełnoreferencyjny) vs Predykcja ML ---
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(y, y_pred_ml, alpha=0.15, s=8, color="#1a3e72", edgecolors="none")
    plt.plot([0, 100], [0, 100], "r--", lw=1.5, label="Idealna zgodność (y = x)")
    plt.xlabel("VMAF – metoda pełnoreferencyjna (rzeczywisty)")
    plt.ylabel("VMAF – predykcja Random Forest (ML)")
    plt.title(f"Pełnoreferencyjny VMAF vs Random Forest (MAE = {df_folds['MAE'].mean():.2f})")
    plt.xlim(0, 102)
    plt.ylim(0, 102)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "pelny_vs_ml_scatter.png", dpi=300)
    plt.close()

    # --- WYKRES 2: Rozkład błędów (ile procent filmów mieści się w danym błędzie) ---
    plt.figure(figsize=(6.5, 4.5))
    plt.hist(abs_err, bins=50, range=(0, 15), color="#2c5282", edgecolor="white", alpha=0.85)
    plt.axvline(2.0, color="green", linestyle="--", label=f"≤ 2 pkt ({cov_2:.1f}%)")
    plt.axvline(4.0, color="orange", linestyle="--", label=f"≤ 4 pkt ({cov_4:.1f}%)")
    plt.xlabel("Błąd bezwzględny |VMAF_ML - VMAF_referencyjny| [pkt]")
    plt.ylabel("Liczba przypadków")
    plt.title("Rozkład błędu predykcji Random Forest")
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "rozklad_bledow_rf.png", dpi=300)
    plt.close()

    print(f"\nGotowe! Pliki i wykresy zapisano w: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()